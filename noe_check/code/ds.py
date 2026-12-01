import json, os, time, urllib.request, base64, io
KEY = os.environ["DEEPSEEK_API_KEY"]
USAGE = {"in": 0, "out": 0, "calls": 0}
CAP_USD = float(os.environ.get("DSG_CAP_USD", "1.4"))  # ~CNY 10 at peak price
LEDGER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spend_ledger.jsonl")
BASE = sum(json.loads(l)["usd"] for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0
def run_usd(): return USAGE["in"] * 0.3e-6 + USAGE["out"] * 1.2e-6
def usd(): return BASE + run_usd()
def save_ledger(tag):
    with open(LEDGER, "a") as f: f.write(json.dumps(dict(tag=tag, **USAGE, usd=round(run_usd(), 5))) + "\n")
def call(model, content, **kw):
    d = dict(model=model, messages=[dict(role="user", content=content)], **kw)
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=json.dumps(d).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    if usd() > CAP_USD: return "ERROR budget_cap", {}
    err = ""
    for a in range(4):
        try:
            x = json.load(urllib.request.urlopen(req, timeout=180))
            u = x.get("usage", {}); USAGE["in"] += u.get("prompt_tokens", 0); USAGE["out"] += u.get("completion_tokens", 0); USAGE["calls"] += 1
            return (x["choices"][0]["message"].get("content") or "").strip(), u
        except Exception as e:
            err = str(e)[:200]; time.sleep(3 * (a + 1))
    return "ERROR " + err, {}
def img_part(im, fmt="PNG"):
    b = io.BytesIO(); im.save(b, format=fmt)
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}
def parse_json(s):
    s = s.strip()
    if s.startswith("```"): s = s.split("\n", 1)[1].rsplit("```", 1)[0]
    i, j = min([k for k in (s.find("["), s.find("{")) if k >= 0] or [0]), max(s.rfind("]"), s.rfind("}"))
    return json.loads(s[i:j + 1])
