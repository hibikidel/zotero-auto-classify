"""Zotero 自動分類: 和題・1行要約・3行要約・タグ・コレクション振り分けを毎日自動で付ける。

必要な環境変数(GitHub の Secrets に登録):
  ZOTERO_USER_ID, ZOTERO_API_KEY, GEMINI_API_KEY
  DISCORD_WEBHOOK_URL (任意。新しいタグ候補やエラーを通知)
任意:
  DRY_RUN=1   … Zotero に書き込まず、結果をログに出すだけ
  LIMIT=3     … 今回処理する最大件数(config より優先)
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
import yaml

ZOTERO_API = "https://api.zotero.org"
GEMINI_API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MARKER = "和題:"           # Extra 欄の先頭にこれがあれば処理済み
NO_ABSTRACT_TAG = "要旨なし"
SKIP_TYPES = {"attachment", "note", "annotation"}


class QuotaExhausted(Exception):
    """Gemini の無料枠を使い切った(今日はここまで)"""


class GeminiUnavailable(Exception):
    """混雑やタイムアウトで、どのモデルからも返事がなかった(今日はここまで)"""


class ModelUnavailable(Exception):
    """このモデルからは返事がなかった(次のモデルを試す)"""


# ---------------------------------------------------------------- Zotero
class Zotero:
    def __init__(self, user_id: str, api_key: str, dry_run: bool = False):
        self.base = f"{ZOTERO_API}/users/{user_id}"
        self.s = requests.Session()
        self.s.headers.update({"Zotero-API-Key": api_key, "Zotero-API-Version": "3"})
        self.dry_run = dry_run

    def _req(self, method, path, **kw):
        for attempt in range(5):
            r = self.s.request(method, self.base + path, timeout=60, **kw)
            if r.status_code in (429, 503):
                wait = int(r.headers.get("Retry-After", "10"))
                time.sleep(wait)
                continue
            if "Backoff" in r.headers:
                time.sleep(int(r.headers["Backoff"]))
            return r
        r.raise_for_status()
        return r

    def get_all(self, path, params=None):
        params = dict(params or {}, limit=100, start=0)
        out = []
        while True:
            r = self._req("GET", path, params=params)
            r.raise_for_status()
            batch = r.json()
            out.extend(batch)
            total = int(r.headers.get("Total-Results", len(out)))
            params["start"] += 100
            if params["start"] >= total or not batch:
                return out

    def top_items(self):
        return self.get_all("/items/top", {"format": "json"})

    def collections(self):
        return self.get_all("/collections", {"format": "json"})

    def tags(self):
        return self.get_all("/tags")

    def create_collection(self, name, parent=None):
        body = [{"name": name, "parentCollection": parent or False}]
        if self.dry_run:
            print(f"  [DRY] コレクション作成: {name}")
            return f"DRY-{name}"
        r = self._req("POST", "/collections", json=body)
        r.raise_for_status()
        return r.json()["success"]["0"]

    def patch_item(self, key, version, data):
        if self.dry_run:
            return
        r = self._req("PATCH", f"/items/{key}", json=data,
                      headers={"If-Unmodified-Since-Version": str(version)})
        if r.status_code == 412:
            print(f"  ! {key}: 実行中に Zotero 側で編集されたのでスキップ(次回再処理)")
            return
        r.raise_for_status()

    def add_child_note(self, parent_key, note_html):
        if self.dry_run:
            return
        body = [{"itemType": "note", "parentItem": parent_key, "note": note_html, "tags": []}]
        r = self._req("POST", "/items", json=body)
        r.raise_for_status()


# ---------------------------------------------------------------- 要旨の補完
def reconstruct_openalex(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def strip_jats(text: str) -> str:
    text = re.sub(r"<jats:title>.*?</jats:title>", " ", text or "", flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def fetch_abstract(doi: str, email: str = "") -> str:
    doi = doi.strip().removeprefix("https://doi.org/")
    if not doi:
        return ""
    try:
        params = {"mailto": email} if email else {}
        r = requests.get(f"https://api.openalex.org/works/doi:{doi}", params=params, timeout=30)
        if r.ok:
            ab = reconstruct_openalex(r.json().get("abstract_inverted_index"))
            if ab:
                return ab
        headers = {"User-Agent": f"zotero-auto-classify (mailto:{email})"} if email else {}
        r = requests.get(f"https://api.crossref.org/works/{doi}", headers=headers, timeout=30)
        if r.ok:
            return strip_jats(r.json()["message"].get("abstract", ""))
    except requests.RequestException as e:
        print(f"  要旨の取得に失敗({doi}): {e}")
    return ""


# ---------------------------------------------------------------- 判定
def norm(s: str) -> str:
    return re.sub(r"[\s\-‐.]", "", (s or "").lower())


def is_teacher_paper(creators: list, teachers: list) -> list[str]:
    hits = []
    for t in teachers:
        fam, giv = norm(t["family"]), norm(t["given"])
        kfam, kgiv = t.get("kanji", ["", ""])
        for c in creators:
            last, first = c.get("lastName", ""), c.get("firstName", "")
            name = c.get("name", "")
            if last or first:
                if norm(last) == fam and (norm(first) == giv or norm(first)[:1] == giv[:1]):
                    hits.append(t["family"]); break
                if last == kfam and (first == kgiv or not first):
                    hits.append(t["family"]); break
            elif name:
                n = norm(name)
                if (fam in n and giv in n) or (kfam and kfam in name and kgiv in name):
                    hits.append(t["family"]); break
    return hits


def has_weevil_keyword(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(k.lower() in low for k in keywords)


# ---------------------------------------------------------------- Gemini
def build_schema(fields: list[str]) -> dict:
    return {
        "type": "OBJECT",
        "properties": {
            "ja_title": {"type": "STRING", "description": "英語タイトルの自然な日本語訳"},
            "one_line": {"type": "STRING", "description": "何をした研究か。30〜50字の日本語1文"},
            "purpose": {"type": "STRING", "description": "目的(日本語1文)"},
            "method": {"type": "STRING", "description": "方法(日本語1文)"},
            "result": {"type": "STRING", "description": "主な結果(日本語1文)"},
            "tags": {"type": "ARRAY", "items": {"type": "STRING"},
                     "description": "承認済みタグから当てはまるものを1〜5個"},
            "new_tags": {"type": "ARRAY", "items": {"type": "STRING"},
                         "description": "承認済みタグで表せない重要テーマがあれば短い日本語名で0〜2個。基本は空"},
            "fields": {"type": "ARRAY", "items": {"type": "STRING", "enum": fields},
                       "description": "当てはまる分野(1〜2個)"},
            "weevil": {"type": "BOOLEAN", "description": "ゾウムシ類(キクイムシ等を含む)が主題か"},
        },
        "required": ["ja_title", "one_line", "purpose", "method", "result",
                     "tags", "new_tags", "fields", "weevil"],
    }


def build_prompt(item: dict, abstract: str, approved: list[str], candidates: list[str]) -> str:
    return f"""あなたは環境科学を学ぶ大学生の文献整理アシスタントです。
次の論文について、指定のJSON形式で日本語の情報を作ってください。

# 論文
タイトル: {item.get('title', '')}
掲載誌: {item.get('publicationTitle') or item.get('websiteTitle') or ''}
年: {item.get('date', '')}
要旨: {abstract or '(要旨なし。タイトルと掲載誌だけから推測し、推測であることが分かる控えめな表現にする)'}

# ルール
- 要旨に書かれていないことは書かない。専門用語は一般的な日本語訳を使う。
- tags は必ず次の承認済みタグからだけ選ぶ: {', '.join(approved)}
- new_tags は承認済みタグで表せない重要なテーマがあるときだけ。既存の候補 {', '.join(candidates) or '(なし)'} に合うものがあればその名前を使う。
- fields は「生物・生態」「地学」「物質循環」から。生物と物質の両方を扱う(例: 昆虫が土壌の炭素循環に与える影響)なら両方入れてよい。
"""


def ask_gemini(api_key: str, model: str, prompt: str, schema: dict) -> dict:
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json",
                             "responseSchema": schema, "temperature": 0.2},
    }
    url = GEMINI_API.format(model=model)
    rate_retries, busy_retries, timeouts = 0, 0, 0
    while True:
        try:
            r = requests.post(url, json=body, headers={"x-goog-api-key": api_key}, timeout=90)
        except (requests.Timeout, requests.ConnectionError) as e:
            timeouts += 1
            if timeouts >= 2:
                raise ModelUnavailable(f"{model} から返事がありません") from e
            print(f"  {model} の応答なし。20秒待って再試行…")
            time.sleep(20)
            continue
        if r.status_code == 429:
            if rate_retries == 0:
                rate_retries += 1
                print("  Gemini の回数制限。60秒待って再試行…")
                time.sleep(60)
                continue
            raise QuotaExhausted(r.text[:300])
        if r.status_code == 404:
            raise ModelUnavailable(f"{model} というモデルは見つかりません(提供終了かも)")
        if r.status_code in (500, 502, 503, 504) and busy_retries >= 3:
            raise ModelUnavailable(f"{model} が混雑しています({r.status_code})")
        if r.status_code in (500, 502, 503, 504):
            busy_retries += 1
            wait = 20 * busy_retries
            print(f"  Gemini が混雑中({r.status_code})。{wait}秒待って再試行({busy_retries}/3)…")
            time.sleep(wait)
            continue
        if not r.ok:
            raise RuntimeError(f"Gemini エラー {r.status_code}: {r.text[:500]}")
        data = r.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(text)
    raise QuotaExhausted("retry exhausted")


def ask_any(api_key: str, models: list[str], prompt: str, schema: dict) -> dict:
    """先頭のモデルから順に試し、返事がない・上限のときは次の予備モデルへ。"""
    reasons = []
    for m in models:
        try:
            return ask_gemini(api_key, m, prompt, schema)
        except ModelUnavailable as e:
            reasons.append(str(e))
            print(f"  {e}。予備のモデルを試します")
        except QuotaExhausted:
            reasons.append(f"{m} は上限")
            print(f"  {m} は無料枠の上限。予備のモデルを試します")
    if reasons and all("上限" in x for x in reasons):
        raise QuotaExhausted(" / ".join(reasons))
    raise GeminiUnavailable(" / ".join(reasons))


# ---------------------------------------------------------------- 書き込み内容
def build_note(res: dict, has_abstract: bool) -> str:
    e = html.escape
    caution = "要旨をもとにAIが自動生成。正確な内容は原文で確認。" if has_abstract \
        else "要旨が見つからず、タイトルからAIが推測。必ず原文で確認。"
    return (f"<h2>AI要約</h2><p><b>和題:</b> {e(res['ja_title'])}</p>"
            f"<p><b>目的:</b> {e(res['purpose'])}</p>"
            f"<p><b>方法:</b> {e(res['method'])}</p>"
            f"<p><b>結果:</b> {e(res['result'])}</p>"
            f"<p><i>{caution}</i></p>")


def build_extra(res: dict, old_extra: str) -> str:
    line = f"{MARKER} {res['ja_title']} ／ 要約: {res['one_line']}"
    return line + ("\n" + old_extra if old_extra else "")


# ---------------------------------------------------------------- 通知
def notify(webhook: str, text: str):
    if not webhook:
        return
    try:
        requests.post(webhook, json={"content": text[:1900]}, timeout=30)
    except requests.RequestException as e:
        print(f"Discord 通知失敗: {e}")


# ---------------------------------------------------------------- メイン
def ensure_collections(zot: Zotero, cfg: dict) -> dict:
    cols = zot.collections()
    def find(name, parent=None):
        for c in cols:
            d = c["data"]
            if d["name"] == name and (d.get("parentCollection") or None) == parent:
                return c["key"]
        return None
    def get_or_make(name, parent=None):
        key = find(name, parent)
        if not key:
            key = zot.create_collection(name, parent)
            cols.append({"key": key, "data": {"name": name, "parentCollection": parent}})
            print(f"コレクションを作成: {name}")
        return key
    c = cfg["collections"]
    keys = {"weevil": get_or_make(c["weevil"]), "teachers": get_or_make(c["teachers"])}
    parent = get_or_make(c["fields_parent"])
    keys["fields"] = {f: get_or_make(f, parent) for f in c["fields"]}
    return keys


def main():
    cfg = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
    dry = os.environ.get("DRY_RUN", "") in ("1", "true", "True")
    limit = int(os.environ.get("LIMIT") or cfg["max_items_per_run"])
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "")
    gemini_key = os.environ["GEMINI_API_KEY"]
    zot = Zotero(os.environ["ZOTERO_USER_ID"], os.environ["ZOTERO_API_KEY"], dry_run=dry)
    prefix = cfg["candidate_prefix"]

    # タグ: 承認済み = 設定のタグ + Zotero 上の手動タグ(候補・システム用を除く)
    all_tags = zot.tags()
    manual = [t["tag"] for t in all_tags if t.get("meta", {}).get("type", 0) == 0]
    candidates_before = {t[len(prefix):] for t in manual if t.startswith(prefix)}
    approved = list(dict.fromkeys(
        cfg["tags"] + [t for t in manual if not t.startswith(prefix) and t != NO_ABSTRACT_TAG]))

    col_keys = ensure_collections(zot, cfg)
    schema = build_schema(cfg["collections"]["fields"])

    items = [it for it in zot.top_items()
             if it["data"]["itemType"] not in SKIP_TYPES
             and not (it["data"].get("extra") or "").startswith(MARKER)
             and (it["data"].get("title") or "").strip()]
    print(f"未処理: {len(items)} 件(今回の上限 {limit} 件){' [DRY RUN]' if dry else ''}")

    done, new_candidates, errors = 0, set(), []
    for it in items[:limit]:
        d = it["data"]
        title = d["title"]
        print(f"- {title[:80]}")
        abstract = (d.get("abstractNote") or "").strip()
        if not abstract and d.get("DOI"):
            abstract = fetch_abstract(d["DOI"], cfg.get("contact_email", ""))
        try:
            res = ask_any(gemini_key, [cfg["model"]] + list(cfg.get("fallback_models") or []),
                             build_prompt(d, abstract, approved, sorted(candidates_before | new_candidates)),
                             schema)
        except QuotaExhausted:
            print("無料枠の上限に達したので、今日はここまで。残りは次回に続きから処理します。")
            break
        except GeminiUnavailable as e:
            errors.append(f"Geminiから返事がないため中断(残りは次回): {e}")
            print(f"Geminiから返事がないので、今日はここまで。残りは次回に続きから処理します。({e})")
            break
        except Exception as e:  # 1件の失敗で全体を止めない
            errors.append(f"{title[:60]}: {e}")
            print(f"  ! エラー: {e}")
            continue

        tags = [t for t in res["tags"] if t in approved]
        for nt in res["new_tags"][: cfg["max_new_tags_per_item"]]:
            nt = nt.strip()
            if nt and nt not in approved:
                tags.append(prefix + nt)
                if nt not in candidates_before:
                    new_candidates.add(nt)
        if not abstract:
            tags.append(NO_ABSTRACT_TAG)

        cols = set(d.get("collections", []))
        teacher_hits = is_teacher_paper(d.get("creators", []), cfg["teachers"])
        if teacher_hits:
            cols.add(col_keys["teachers"])
        if res["weevil"] or has_weevil_keyword(f"{title} {abstract}", cfg["weevil_keywords"]):
            cols.add(col_keys["weevil"])
        for f in res["fields"]:
            if f in col_keys["fields"]:
                cols.add(col_keys["fields"][f])

        old_tags = d.get("tags", [])
        existing = {t["tag"] for t in old_tags}
        merged_tags = old_tags + [{"tag": t} for t in dict.fromkeys(tags) if t not in existing]

        print(f"  和題: {res['ja_title']}")
        print(f"  要約: {res['one_line']}")
        print(f"  タグ: {', '.join(tags)} / 分野: {', '.join(res['fields'])}"
              f"{' / 先生: ' + ','.join(teacher_hits) if teacher_hits else ''}"
              f"{' / ゾウムシ' if col_keys['weevil'] in cols else ''}")

        zot.patch_item(it["key"], it["version"], {
            "extra": build_extra(res, d.get("extra", "")),
            "tags": merged_tags,
            "collections": sorted(cols),
        })
        zot.add_child_note(it["key"], build_note(res, bool(abstract)))
        done += 1
        time.sleep(cfg["seconds_between_requests"])

    remaining = len(items) - done
    print(f"\n完了: {done} 件 / 残り {remaining} 件 / エラー {len(errors)} 件")

    msgs = []
    if new_candidates:
        msgs.append("🏷️ **新しいタグ候補**: " + "、".join(sorted(new_candidates))
                    + f"\nZotero で `{prefix}` を消せば承認、タグごと削除すれば却下。")
    if errors:
        msgs.append("⚠️ **エラー**\n" + "\n".join(errors[:10]))
    if msgs and not dry:
        notify(webhook, f"📚 Zotero自動分類: {done}件処理(残り{remaining}件)\n\n" + "\n\n".join(msgs))


if __name__ == "__main__":
    sys.exit(main())
