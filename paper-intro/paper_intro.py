"""論文紹介: OpenAlexから論文を1本選び、Geminiで日本語の紹介文を作ってDiscordに送る。

- 人ごとの設定は profiles/<名前>.yaml(どれを使うかは環境変数 PROFILE、既定は hibiki)
- 紹介枠は設定の rotation の順に回る(枠の中身は slots に書く)
- 過去に紹介した論文は state/<名前>.json に記録し、二度は出さない
- 紹介済みの論文から復習問題を出す(3日後・14日後・45日後)
- 紹介した論文はZoteroの専用コレクションに入れる(翌朝の自動分類で要約・タグが付く)

環境変数: PROFILE / OPENALEX_API_KEY / GEMINI_API_KEY / ZOTERO_USER_ID / ZOTERO_API_KEY
         と、設定の webhook_env に書いた名前のDiscord Webhook URL
DRY_RUN=1 なら送信・Zotero登録・履歴保存をせず、内容を表示するだけ。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import requests
import yaml

HERE = Path(__file__).resolve().parent
PROFILE = os.environ.get("PROFILE") or "hibiki"
if not re.fullmatch(r"[a-z0-9_-]+", PROFILE):
    sys.exit(f"PROFILE の名前が不正です: {PROFILE}")
CFG = yaml.safe_load((HERE / "profiles" / f"{PROFILE}.yaml").read_text(encoding="utf-8"))
STATE_PATH = HERE / "state" / f"{PROFILE}.json"
JST = dt.timezone(dt.timedelta(hours=9))
DRY_RUN = os.environ.get("DRY_RUN", "") not in ("", "0", "false")

OA = "https://api.openalex.org"


class QuotaError(Exception):
    pass


class GeminiUnavailable(Exception):
    """混雑やタイムアウトで、再試行してもGeminiから返事がなかった。"""


# ---------------------------------------------------------------- state

def load_state() -> dict:
    if STATE_PATH.exists():
        s = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    else:
        s = {}
    s.setdefault("post_count", 0)
    s.setdefault("sent", [])
    s.setdefault("authors", {})
    return s


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def now() -> dt.datetime:
    return dt.datetime.now(JST)


# ---------------------------------------------------------------- OpenAlex

def oa_get(path: str, params: dict | None = None) -> dict:
    params = dict(params or {})
    key = os.environ.get("OPENALEX_API_KEY", "")
    if key:
        params["api_key"] = key
    last = None
    for i in range(5):
        r = requests.get(OA + path, params=params, timeout=40)
        if r.status_code in (429, 500, 502, 503, 504):
            last = r
            time.sleep(2 ** i)
            continue
        r.raise_for_status()
        return r.json()
    last.raise_for_status()
    return {}


def short_id(url_or_id: str) -> str:
    return url_or_id.rstrip("/").rsplit("/", 1)[-1]


def abstract_of(w: dict) -> str:
    inv = w.get("abstract_inverted_index") or {}
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def normalize(w: dict) -> dict:
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    doi_url = w.get("doi") or ""
    return {
        "id": short_id(w["id"]),
        "doi": doi_url.replace("https://doi.org/", "") if doi_url else "",
        "url": doi_url or w["id"],
        "title": re.sub(r"<[^>]+>", "", w.get("title") or w.get("display_name") or "(no title)"),
        "year": w.get("publication_year"),
        "date": w.get("publication_date") or "",
        "venue": src.get("display_name") or "",
        "authors": [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author")],
        "abstract": abstract_of(w),
        "cited_by": w.get("cited_by_count", 0),
    }


def seen_ids(state: dict) -> set[str]:
    s = set()
    for p in state["sent"]:
        s.add(p["id"])
        if p.get("doi"):
            s.add(p["doi"].lower())
    return s


def fresh(works: list[dict], seen: set[str]) -> list[dict]:
    out = []
    for w in works:
        n = normalize(w)
        if n["id"] in seen or (n["doi"] and n["doi"].lower() in seen):
            continue
        if len(n["abstract"]) < 200:  # 要旨がほぼない論文は紹介文が作れないので除く
            continue
        out.append(n)
    return out


def institution_id(state: dict) -> str | None:
    if state.get("institution_id"):
        return state["institution_id"]
    res = oa_get("/institutions", {"search": CFG["institution"], "per_page": 1}).get("results", [])
    if not res:
        return None
    state["institution_id"] = short_id(res[0]["id"])
    return state["institution_id"]


def resolve_teachers(state: dict, notices: list[str]) -> list[dict]:
    """先生ごとにOpenAlexの著者IDを決める。新しく照合できた人はDiscordで確認できるよう通知に積む。"""
    if not CFG.get("teachers"):
        return []
    inst = institution_id(state)
    out = []
    for t in CFG.get("teachers") or []:
        en = t["en"]
        if t.get("openalex_id"):
            out.append({**t, "aid": t["openalex_id"]})
            continue
        if en in state["authors"]:
            out.append({**t, "aid": state["authors"][en]})
            continue
        found = None
        for flt in ("affiliations.institution.id", "last_known_institutions.id"):
            if not inst:
                break
            try:
                res = oa_get("/authors", {"search": en, "filter": f"{flt}:{inst}", "per_page": 5}).get("results", [])
            except requests.HTTPError:
                continue
            if res:
                found = max(res, key=lambda a: a.get("works_count", 0))
                break
        if not found:
            notices.append(f"⚠️ {t['ja']}({en})がOpenAlexで見つかりませんでした。綴りを確認するか openalex_id を設定してください。")
            continue
        aid = short_id(found["id"])
        state["authors"][en] = aid
        notices.append(
            f"🔎 {t['ja']} → {found['display_name']}(論文{found.get('works_count', '?')}件) "
            f"<https://openalex.org/{aid}> 違ったら profiles/{PROFILE}.yaml の openalex_id で直してください。"
        )
        out.append({**t, "aid": aid})
    return out


def teacher_works(teacher: dict) -> list[dict]:
    return oa_get("/works", {
        "filter": f"author.id:{teacher['aid']},has_abstract:true",
        "per_page": 100,
        "sort": "publication_year:desc",
    }).get("results", [])


def slot(cat: str) -> dict:
    return (CFG.get("slots") or {}).get(cat, {})


def pick_teacher(state, teachers, seen, sl):
    for t in random.sample(teachers, len(teachers)):
        c = fresh(teacher_works(t), seen)
        if c:
            p = random.choice(c)
            p["note"] = f"{t['ja']}先生の論文"
            return p
    return None


def pick_related(state, teachers, seen, sl):
    if sl.get("source") == "history":
        return related_from_history(state, seen)
    for t in random.sample(teachers, len(teachers)):
        base = teacher_works(t)
        random.shuffle(base)
        for b in base[:5]:
            rel = list(b.get("related_works") or [])
            random.shuffle(rel)
            for wid in rel[:8]:
                try:
                    w = oa_get(f"/works/{short_id(wid)}")  # 1件取得は無料枠を消費しない
                except requests.HTTPError:
                    continue
                c = fresh([w], seen)
                if c:
                    p = c[0]
                    p["note"] = f"{t['ja']}先生の「{normalize(b)['title'][:60]}」の関連論文"
                    return p
    return None


def related_from_history(state, seen):
    """これまでに紹介した論文から、OpenAlexの「関連論文」をたどって1本選ぶ。"""
    base = list(state["sent"])
    random.shuffle(base)
    for b in base[:5]:
        try:
            w = oa_get(f"/works/{b['id']}")
        except requests.HTTPError:
            continue
        rel = list(w.get("related_works") or [])
        random.shuffle(rel)
        for wid in rel[:8]:
            try:
                r = oa_get(f"/works/{short_id(wid)}")
            except requests.HTTPError:
                continue
            c = fresh([r], seen)
            if c:
                p = c[0]
                p["note"] = f"#{b['no']}「{b.get('title_ja', b['title'])[:40]}」の関連論文"
                return p
    return None


def search_sample(query: str, min_cit: int, from_year: int, seen) -> list[dict]:
    res = oa_get("/works", {
        "filter": ",".join([
            f"title_and_abstract.search:{query}",
            "has_abstract:true",
            "type:article",
            f"cited_by_count:>{min_cit}",
            f"from_publication_date:{from_year}-01-01",
        ]),
        "sample": 25,
        "seed": random.randint(1, 10 ** 6),
        "per_page": 25,
    }).get("results", [])
    return fresh(res, seen)


def keywords_of(sl: dict) -> dict:
    """枠のキーワード。keywords_file があればそのファイルから読む(Discordのコマンドで書き換わる)。"""
    if sl.get("keywords_file"):
        f = HERE / sl["keywords_file"]
        return (yaml.safe_load(f.read_text(encoding="utf-8")) or {}) if f.exists() else {}
    return sl.get("keywords") or {}


def pick_field(state, teachers, seen, sl):
    pairs = [(area, kw) for area, kws in keywords_of(sl).items() for kw in (kws or [])]
    random.shuffle(pairs)
    for area, kw in pairs[:4]:
        c = search_sample(kw, sl.get("min_citations", 50), sl.get("from_year", 2005), seen)
        if c:
            p = max(random.sample(c, min(5, len(c))), key=lambda x: x["cited_by"])
            p["note"] = f"{area}の論文(キーワード: {kw}、被引用{p['cited_by']}回)"
            return p
    return None


def pick_query(state, teachers, seen, sl):
    c = search_sample(sl["query"], sl.get("min_citations", 20), sl.get("from_year", 1990), seen)
    if not c:
        return None
    p = random.choice(c)
    p["note"] = f"{sl.get('note', sl.get('label', ''))}(被引用{p['cited_by']}回)"
    return p


PICKERS = {"authors": pick_teacher, "related": pick_related, "keywords": pick_field, "query": pick_query}


# ---------------------------------------------------------------- Gemini

PROMPT = """あなたは{reader}日本の大学生向けに論文を紹介するアシスタントです。
次の論文を、タイトルと要旨だけを根拠に日本語で紹介してください。要旨に書かれていないことは書かないでください。

出力は次のキーを持つJSONオブジェクトのみ:
- title_ja: 自然な日本語タイトル(60字以内)
- catch: 内容をひとことで表すキャッチコピー(30字以内、かぎかっこ不要)
- keywords: 内容を表す日本語キーワード3つの配列(各10字以内)
- purpose: 目的。読みやすい区切りで1〜2行に分けた文字列の配列(各行25字程度)
- method: 方法。同じく1〜3行の配列
- result: 結果。同じく1〜3行の配列
- why_interesting: この論文のどこが面白いか、学部生が興味を持てる切り口で。同じく1〜3行の配列
- quiz_q: 数日後に内容を思い出すための復習問題(主な結果や仕組みを問う。1問、50字以内)
- quiz_a: その答え(40字以内)

タイトル: {title}
雑誌: {venue} ({year})
要旨: {abstract}
"""


def gemini(paper: dict) -> dict:
    return gemini_json(PROMPT.format(**{**paper, "abstract": paper["abstract"][:6000], "reader": CFG.get("reader", "")}))


def gemini_json(prompt: str) -> dict:
    """設定のモデルから順に試す。返事がない・上限のときは予備のモデル(gemini_fallback_models)へ。"""
    models = [CFG.get("gemini_model", "gemini-3.7-flash")] + list(CFG.get("gemini_fallback_models") or [])
    reasons = []
    for model in models:
        try:
            return gemini_one(model, prompt)
        except (GeminiUnavailable, QuotaError) as e:
            reasons.append(f"{model}: {e}")
            print(f"{model} が使えませんでした({e})。予備のモデルを試します", file=sys.stderr)
    if reasons and all("上限" in x for x in reasons):
        raise QuotaError(" / ".join(reasons))
    raise GeminiUnavailable(" / ".join(reasons))


def gemini_one(model: str, prompt: str) -> dict:
    key = os.environ["GEMINI_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
    }
    for i in range(3):
        try:
            r = requests.post(url, params={"key": key}, json=body, timeout=90)
        except (requests.Timeout, requests.ConnectionError) as e:
            print(f"{model} の応答なし({i + 1}回目): {e}", file=sys.stderr)
            if i < 2:
                time.sleep(20 * (i + 1))
                continue
            raise GeminiUnavailable("応答がありませんでした") from e
        if r.status_code == 429:
            raise QuotaError("無料枠の上限")
        if r.status_code == 404:
            raise GeminiUnavailable("このモデル名は見つかりません(提供終了かも)")
        if r.status_code in (500, 502, 503, 504):
            if i < 2:
                time.sleep(20 * (i + 1))
                continue
            raise GeminiUnavailable(f"混雑しています({r.status_code})")
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        text = re.sub(r"^```(?:json)?|```$", "", text.strip()).strip()
        data = json.loads(text)
        if isinstance(data, list):
            data = data[0]
        return data
    raise GeminiUnavailable("応答がありませんでした")


# ---------------------------------------------------------------- 復習

def due_review(state: dict) -> dict | None:
    intervals = CFG["review_intervals_days"]
    t = now()
    due = []
    for p in state["sent"]:
        stage = len(p.get("reviews", []))
        if stage >= len(intervals) or not p.get("quiz_q"):
            continue
        when = dt.datetime.fromisoformat(p["sent_at"]) + dt.timedelta(days=intervals[stage]) - dt.timedelta(hours=6)
        if t >= when:
            due.append((when, p))
    due.sort(key=lambda x: x[0])
    return due[0][1] if due else None


# ---------------------------------------------------------------- Discord

def authors_short(a: list[str]) -> str:
    if not a:
        return ""
    return ", ".join(a[:3]) + (" ほか" if len(a) > 3 else "")


def lines(v) -> str:
    """Geminiが配列で返しても文字列で返しても、1行ずつ改行した文字列にする。"""
    if isinstance(v, list):
        return "\n".join(str(x).strip() for x in v if str(x).strip())
    return str(v or "").strip()


def build_message(no: int, cat: str, p: dict, g: dict, reviews: list[dict]) -> dict:
    style = slot(cat)
    emoji = style.get("emoji", "📄")
    color = int(str(style.get("color", "3B7A57")).lstrip("#"), 16)
    meta = []
    if p["authors"]:
        meta.append(f"👤 {authors_short(p['authors'])}")
    if p["venue"] or p["year"]:
        meta.append(f"📖 {p['venue']} ({p['year']})" if p["venue"] else f"📖 {p['year']}")
    parts = [f"*{p['title']}*", "  ".join(meta), ""]
    if g.get("catch"):
        parts += ["💬 **ひとことで**", f"「{lines(g['catch'])}」", ""]
    for head, key in [("目的", "purpose"), ("方法", "method"), ("結果", "result"), ("ここが面白い", "why_interesting")]:
        if g.get(key):
            parts += [f"**＜{head}＞**", lines(g[key]), ""]
    kws = g.get("keywords") or []
    if isinstance(kws, str):
        kws = re.split(r"[、,\s]+", kws)
    if kws:
        parts.append("🏷 " + " ".join("#" + re.sub(r"\s+", "", k) for k in kws[:3] if k))
    parts.append(f"🔗 DOI: {p['doi']}" if p["doi"] else f"🔗 {p['url']}")
    embeds = [{
        "title": f"{emoji} {g['title_ja']}"[:256],
        "url": p["url"],
        "description": "\n".join(parts)[:4000],
        "color": color,
        "footer": {"text": f"#{no} {slot(cat).get('label', cat)}|{p.get('note', '')}"[:2000]},
    }]
    for r in reviews:
        days = (now() - dt.datetime.fromisoformat(r["sent_at"])).days
        embeds.append({
            "title": f"🔁 復習({days}日前の #{r['no']})",
            "url": r["url"],
            "description": f"{r['title_ja']}\n\n**Q.** {r['quiz_q']}\n**A.** ||{r['quiz_a']}||",
            "color": 0xC9A227,
        })
    return {"content": f"📚 論文紹介 #{no}|{slot(cat).get('label', cat)} {emoji}", "embeds": embeds}


def discord_post(payload: dict) -> None:
    if DRY_RUN:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    r = requests.post(os.environ[CFG.get("webhook_env", "DISCORD_WEBHOOK_URL")], json=payload, timeout=30)
    r.raise_for_status()


# ---------------------------------------------------------------- Zotero

def zot(method: str, path: str, **kw) -> requests.Response:
    uid = os.environ["ZOTERO_USER_ID"]
    headers = {"Zotero-API-Key": os.environ["ZOTERO_API_KEY"], "Zotero-API-Version": "3"}
    headers.update(kw.pop("headers", {}))
    r = requests.request(method, f"https://api.zotero.org/users/{uid}{path}", headers=headers, timeout=40, **kw)
    r.raise_for_status()
    return r


def zotero_collection_key(name: str) -> str:
    start = 0
    while True:
        cols = zot("GET", "/collections", params={"limit": 100, "start": start}).json()
        for c in cols:
            if c["data"]["name"] == name:
                return c["key"]
        if len(cols) < 100:
            break
        start += 100
    res = zot("POST", "/collections", json=[{"name": name}]).json()
    return res["successful"]["0"]["key"]


def split_name(full: str) -> dict:
    parts = full.split()
    if len(parts) < 2:
        return {"creatorType": "author", "name": full}
    return {"creatorType": "author", "firstName": " ".join(parts[:-1]), "lastName": parts[-1]}


def add_to_zotero(p: dict) -> str:
    key = zotero_collection_key(CFG["zotero_collection"])
    if p["doi"]:
        hits = zot("GET", "/items", params={"q": p["doi"], "qmode": "everything", "limit": 10}).json()
        for h in hits:
            if (h["data"].get("DOI") or "").lower() == p["doi"].lower():
                cols = h["data"].get("collections", [])
                if key not in cols:
                    zot("PATCH", f"/items/{h['key']}", json={"collections": cols + [key]},
                        headers={"If-Unmodified-Since-Version": str(h["version"])})
                return "既存の論文をコレクションに追加"
    item = {
        "itemType": "journalArticle",
        "title": p["title"],
        "creators": [split_name(a) for a in p["authors"][:30]],
        "abstractNote": p["abstract"],
        "publicationTitle": p["venue"],
        "date": p["date"],
        "DOI": p["doi"],
        "url": p["url"],
        "collections": [key],
    }
    res = zot("POST", "/items", json=[item]).json()
    if res.get("failed"):
        raise RuntimeError(f"Zotero登録失敗: {res['failed']}")
    return "Zoteroに登録"


# ---------------------------------------------------------------- Discordのコマンド

HELP = (
    "📝 キーワードのコマンド(反映と返事は次の配信のとき)\n"
    "`!キーワード一覧` 今のキーワードを見る\n"
    "`!キーワード追加 汗センサー` 追加する(「、」で区切れば複数まとめて)\n"
    "`!キーワード削除 ガスセンサ` 削除する(一覧の日本語名か英語で指定)"
)

TRANSLATE_PROMPT = """次の研究キーワードを、論文データベース(OpenAlex)で英語論文を検索するための英語の検索語に直してください。
2〜4語程度の、論文のタイトルや要旨によく出る言い方にしてください。略語は一般的なら残してかまいません。
出力は {{"en": "..."}} の形のJSONのみ。

キーワード: {word}
"""


def bot_get(path: str, params: dict | None = None):
    r = requests.get("https://discord.com/api/v10" + path, params=params, timeout=30,
                     headers={"Authorization": f"Bot {os.environ['DISCORD_BOT_TOKEN']}"})
    r.raise_for_status()
    return r.json()


def command_slot() -> dict | None:
    name = (CFG.get("commands") or {}).get("keywords_slot")
    sl = slot(name) if name else {}
    return sl if sl.get("keywords_file") else None


def save_keywords(sl: dict, kw: dict) -> None:
    if DRY_RUN:
        return
    f = HERE / sl["keywords_file"]
    f.parent.mkdir(exist_ok=True)
    head = "# Discordの !キーワード追加 / !キーワード削除 で書き換わるファイル。手で直してもよい。\n# 日本語名: [英語の検索語]\n"
    f.write_text(head + yaml.safe_dump(kw, allow_unicode=True, sort_keys=False, default_flow_style=None), encoding="utf-8")


def to_search_term(word: str) -> str:
    if word.isascii():
        return word
    data = gemini_json(TRANSLATE_PROMPT.format(word=word))
    en = str(data.get("en", "")).strip()
    if not en:
        raise RuntimeError("英語に直せませんでした")
    return en


def handle_command(text: str, sl: dict) -> str | None:
    if text in ("!ヘルプ", "!help", "!キーワード"):
        return HELP
    m = re.match(r"^!キーワード(一覧|追加|削除)\s*(.*)$", text, re.S)
    if not m:
        return HELP if text.startswith("!キーワード") else None
    op, arg = m.group(1), m.group(2).strip()
    kw = keywords_of(sl)
    if op == "一覧":
        rows = [f"・{k}({', '.join(v or [])})" for k, v in kw.items()]
        return "📋 今のキーワード\n" + ("\n".join(rows) if rows else "(なし)")
    words = [w.strip() for w in re.split(r"[、,，/／\n]+", arg) if w.strip()]
    if not words:
        return f"⚠️ `!キーワード{op} ○○` のように、キーワードも書いてください。"
    out = []
    for w in words:
        if op == "追加":
            if w in kw:
                out.append(f"・{w} はもう入っています")
                continue
            en = to_search_term(w)
            kw[w] = [en]
            out.append(f"✅ 追加:{w}({en})")
        else:
            hit = next((k for k, v in kw.items() if k == w or w.lower() in [x.lower() for x in (v or [])]), None)
            if not hit:
                out.append(f"・{w} は見つかりませんでした(`!キーワード一覧` で確認できます)")
            elif len(kw) <= 1:
                out.append(f"・{w} は最後の1つなので消せません。先に別のキーワードを追加してください")
            else:
                del kw[hit]
                out.append(f"🗑 削除:{hit}")
    save_keywords(sl, kw)
    return "\n".join(out)


def process_commands(state: dict) -> None:
    """チャンネルの新しい書き込みから !キーワード〜 を読み、キーワードのファイルに反映して返事する。"""
    sl = command_slot()
    if not sl or not os.environ.get("DISCORD_BOT_TOKEN"):
        return
    try:
        hook = requests.get(os.environ[CFG.get("webhook_env", "DISCORD_WEBHOOK_URL")], timeout=30)
        hook.raise_for_status()
        params = {"limit": 100}
        if state.get("last_command_id"):
            params["after"] = state["last_command_id"]
        msgs = bot_get(f"/channels/{hook.json()['channel_id']}/messages", params)
    except requests.HTTPError as e:
        print(f"コマンドを読めませんでした: {e}", file=sys.stderr)
        return
    replies = []
    for m in sorted(msgs, key=lambda x: int(x["id"])):
        text = (m.get("content") or "").strip()
        if not m.get("author", {}).get("bot") and not m.get("webhook_id") and text.startswith("!"):
            try:
                r = handle_command(text, sl)
            except (QuotaError, GeminiUnavailable):
                replies.append("⏸ 英語に直すためのGeminiが使えなかったので、この続きは次の配信のときに処理します。")
                break
            except Exception as e:  # 1つの失敗で全体を止めない
                r = f"⚠️ 「{text[:40]}」を処理できませんでした({e})"
            if r:
                replies.append(r)
        state["last_command_id"] = m["id"]
    if replies:
        discord_post({"content": "\n\n".join(replies)[:1900]})
    if not DRY_RUN:
        save_state(state)


# ---------------------------------------------------------------- main

def main() -> int:
    state = load_state()
    process_commands(state)
    seen = seen_ids(state)
    notices: list[str] = []
    teachers = resolve_teachers(state, notices)

    rotation = CFG["rotation"]
    start = state["post_count"] % len(rotation)
    paper, cat = None, None
    for k in range(len(rotation)):
        c = rotation[(start + k) % len(rotation)]
        sl = slot(c)
        needs_teachers = sl.get("type") == "authors" or (sl.get("type") == "related" and sl.get("source") != "history")
        if needs_teachers and not teachers:
            continue
        try:
            paper = PICKERS[sl["type"]](state, teachers, seen, sl)
        except requests.HTTPError as e:
            print(f"[{c}] OpenAlexエラー: {e}", file=sys.stderr)
            paper = None
        if paper:
            cat = c
            break
        print(f"[{c}] 候補なし。次の枠を試します", file=sys.stderr)
    if not paper:
        discord_post({"content": "⚠️ 論文紹介: 紹介できる論文が見つかりませんでした。設定を確認してください。"})
        return 1

    try:
        g = gemini(paper)
    except QuotaError:
        print("Gemini無料枠の上限に達したため、今回はスキップします", file=sys.stderr)
        discord_post({"content": (
            "⏸ 論文紹介: Geminiの無料枠の上限に達したため、今回はお休みします。\n"
            "上限は毎日17時ごろ(日本時間)にリセットされます。"
            + ("すぐ読みたいときは、それ以降にActionsの「論文紹介」を手動で実行してください。" if PROFILE == "hibiki" else "")
            + "記録は進めていないので、次の回は今回と同じ枠から始まります。"
        )})
        return 0
    except GeminiUnavailable as e:
        print(f"Geminiが使えなかったため、今回はスキップします: {e}", file=sys.stderr)
        discord_post({"content": (
            "⏸ 論文紹介: Geminiが混雑していて返事がなかったため、今回はお休みします。"
            "記録は進めていないので、次の回は今回と同じ枠から始まります。"
        )})
        return 0

    no = state["post_count"] + 1
    reviews = []
    for _ in range(CFG.get("reviews_per_post", 1)):
        r = due_review(state)
        if r and r not in reviews:
            reviews.append(r)
            r.setdefault("reviews", []).append(now().isoformat())  # 次の候補選びに反映させる

    if notices:
        discord_post({"content": "\n".join(notices)[:1900]})
    discord_post(build_message(no, cat, paper, g, reviews))

    record = {
        "no": no, "id": paper["id"], "doi": paper["doi"], "url": paper["url"], "category": cat,
        "title": paper["title"], "title_ja": g["title_ja"], "quiz_q": g.get("quiz_q", ""),
        "quiz_a": g.get("quiz_a", ""), "sent_at": now().isoformat(), "reviews": [],
    }
    if CFG.get("add_to_zotero") and not DRY_RUN:
        try:
            record["zotero"] = add_to_zotero(paper)
        except Exception as e:  # Zoteroに入らなくても紹介自体は成功扱い
            print(f"Zotero登録に失敗: {e}", file=sys.stderr)
            record["zotero"] = f"失敗: {e}"

    if DRY_RUN:
        print("DRY_RUN: 履歴は保存しません")
        return 0
    state["sent"].append(record)
    state["post_count"] = no
    save_state(state)
    print(f"#{no} {cat}: {paper['title']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
