"""Gemini backend for DSG answering (AI-generated, Claude, 2026-12-01). Same prompt/images/score as answer.py.
python gemini.py <questions.json> <arms,comma> <variant> <out.jsonl> --model gemini-3.1-flash-lite [--ids ids.txt] [--seed 0] [--root DIR]
Spend: separate ledger results/gemini_spend_ledger.jsonl, hard cap GEMINI_CAP_USD (default 3.0, Ivan has $5 credit)."""
import json, os, sys, time, random, argparse, base64, io, urllib.request, threading
from concurrent.futures import ThreadPoolExecutor
import answer as A  # reuse HEAD, images(), score() unchanged
KEY = os.environ["GEMINI_API_KEY"]
PRICE = {"gemini-3.1-flash-lite": (0.25, 1.50)}  # 2.5-flash(-lite) closed to new users (404)  # $/1M in,out (ai.google.dev pricing, 2026-12-01)
HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = "/mnt/project-files/brickgpt-project/dsg/results/gemini_spend_ledger.jsonl"
CAP = float(os.environ.get("GEMINI_CAP_USD", "3.0"))
BASE = sum(json.loads(l)["usd"] for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0
U = {"in": 0, "out": 0, "think": 0, "calls": 0, "usd": 0.0}; LOCK = threading.Lock()
def b64(im):
    b = io.BytesIO(); im.save(b, format="PNG"); return base64.b64encode(b.getvalue()).decode()
def call(model, text, ims):
    if BASE + U["usd"] > CAP: return "ERROR budget_cap", {}
    gc = {"temperature": 0, "maxOutputTokens": 300, "responseMimeType": "application/json"}
    if os.environ.get("GEMINI_MEDIA_RES"): gc["mediaResolution"] = "MEDIA_RESOLUTION_" + os.environ["GEMINI_MEDIA_RES"].upper()
    gc["thinkingConfig"] = {"thinkingLevel": "minimal"} if model.startswith("gemini-3") else {"thinkingBudget": 0}
    body = {"contents": [{"role": "user", "parts": [{"text": text}] + [{"inline_data": {"mime_type": "image/png", "data": b64(i)}} for i in ims]}],
            "generationConfig": gc}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": KEY})
    err = ""
    for a in range(5):
        try:
            x = json.load(urllib.request.urlopen(req, timeout=120)); m = x.get("usageMetadata", {})
            ti, to, tt = m.get("promptTokenCount", 0), m.get("candidatesTokenCount", 0), m.get("thoughtsTokenCount", 0)
            pi, po = PRICE[model]
            with LOCK:
                U["in"] += ti; U["out"] += to; U["think"] += tt; U["calls"] += 1; U["usd"] += (ti * pi + (to + tt) * po) / 1e6
            txt = "".join(p.get("text", "") for p in x["candidates"][0]["content"]["parts"]).strip()
            return txt, dict(prompt_tokens=ti, completion_tokens=to + tt)
        except urllib.error.HTTPError as e:
            err = f"{e.code} {e.read()[:200]!r}"; time.sleep(5 * (a + 1) if e.code == 429 else 2)
        except Exception as e:
            err = str(e)[:200]; time.sleep(3 * (a + 1))
    return "ERROR " + err, {}
def one(job):
    x, arm, variant, seed, model = job; rng = random.Random(f"{seed}-{arm}-{x['object_id']}")
    ims, how = A.images(arm, x["object_id"], variant, rng)
    qs = x["questions"][:]; order = qs[:]; rng.shuffle(order) if seed else None
    text = A.HEAD.format(s="s" if len(ims) > 1 else "", v="" if len(ims) > 1 else "s", how=how) + "\n".join(f'{q["id"]}: {q["q"]}' for q in order)
    raw, u = call(model, text, ims)
    try: ans = A.parse_json(raw); ans = {k: str(v) for k, v in ans.items()}
    except Exception: ans = {}
    s, passed = A.score(qs, ans)
    return dict(object_id=x["object_id"], arm=arm, variant=variant, seed=seed, model=model, raw=raw, ans=ans, passed=passed, score=s,
                parse_ok=bool(ans), n_q=len(qs), tok_in=u.get("prompt_tokens"), tok_out=u.get("completion_tokens"))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("questions"); ap.add_argument("arms"); ap.add_argument("variant"); ap.add_argument("out")
    ap.add_argument("--model", default="gemini-3.1-flash-lite"); ap.add_argument("--ids"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root"); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    if a.root: A.ROOT = a.root
    Q = json.load(open(a.questions))
    if a.ids: keep = set(open(a.ids).read().split()); Q = [x for x in Q if x["object_id"] in keep]
    done = set()
    if os.path.exists(a.out): done = {(r["object_id"], r["arm"]) for r in map(json.loads, open(a.out)) if r["parse_ok"]}
    jobs = [(x, arm, a.variant, a.seed, a.model) for arm in a.arms.split(",") for x in Q if (x["object_id"], arm) not in done]
    with ThreadPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        for r in ex.map(one, jobs): f.write(json.dumps(r) + "\n"); f.flush()
    with open(LEDGER, "a") as f: f.write(json.dumps(dict(tag=f"{a.model} res={os.environ.get('GEMINI_MEDIA_RES','default')} {a.variant} {a.arms} seed{a.seed}", **U)) + "\n")
    print(json.dumps(dict(n=len(jobs), usage=U, total_usd=round(BASE + U["usd"], 4))))
