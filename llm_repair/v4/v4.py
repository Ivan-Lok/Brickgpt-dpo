"""Repair v4 run (AI-generated, Claude 2026-11-30; declare in AI_USE_LOG). Runs ON WEST (CPU only, needs brickgpt+Gurobi venv).
Prompt = prompt_v4.py (explicit SYSTEM + 3 in-context Claude repairs + GT|MODEL side-by-side grids). Prefix is LOCKED in code.
Loop per plan (NPLAN parallel, <= ROUNDS rounds): plan (deepseek-chat) -> tile/holefill above prefix -> connectivity
-> Gurobi (default StabilityConfig, max score < 1) -> vision (deepseek-flash: blind multiple choice + GT-vs-repair part check).
Every message, raw answer, plan, metric, Gurobi result and vision answer is logged (harvest-once rule).
usage: python v4.py <cases.json> <outdir> [n] [seed]     cases.json = list of {uid,caption,cat,gt_txt,orig_txt,prefix_len}
"""
import os, sys, io, re, json, time, random, base64, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, D); sys.path.insert(0, os.path.join(D, '..'))
import numpy as np
import pipeline as pl
from pipeline import P, TXT, W, KEEP, fl_count
from brickrl.connectivity_guard import components
from prompt_v4 import build_messages, SYSTEM, FB_FLOAT, FB_UNSTABLE, FB_VISION, cells
import inspect
exec(inspect.getsource(pl.tile_layer).replace('range(60)', 'range(20)'), pl.__dict__)

KEY = (os.environ.get('DEEPSEEK_API_KEY') or open(os.path.expanduser('~/.deepseek_key')).read()).strip()
NPLAN = int(os.environ.get('NPLAN', 4)); ROUNDS = int(os.environ.get('ROUNDS', 3))
PLAN_MODEL = os.environ.get('PLAN_MODEL', 'deepseek-chat'); VIS_MODEL = 'deepseek-flash'
USAGE = {'in': 0, 'out': 0, 'calls': 0, 'fail': 0}; LK = threading.Lock(); GRB = None; PP = None
CAT = {'03001627': 'chair', '04379243': 'table'}


def llm(messages, model, max_tokens, json_mode=False, temp=None, extra=None):
    d = dict(model=model, messages=messages, max_tokens=max_tokens, **(extra or {}))
    if json_mode: d['response_format'] = {'type': 'json_object'}
    if temp is not None: d['temperature'] = temp
    req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=json.dumps(d).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    err = None
    for a in range(3):
        try:
            x = json.load(urllib.request.urlopen(req, timeout=600)); u = x.get('usage', {}); m = x['choices'][0]['message']
            with LK: USAGE['in'] += u.get('prompt_tokens', 0); USAGE['out'] += u.get('completion_tokens', 0); USAGE['calls'] += 1
            return dict(content=m.get('content') or '', reasoning=m.get('reasoning_content') or '', usage=u,
                        finish=x['choices'][0].get('finish_reason'))
        except Exception as e:  # noqa: BLE001
            err = e; time.sleep(3 * (a + 1))
    with LK: USAGE['fail'] += 1
    return dict(content='', reasoning='', usage={}, finish='error: ' + str(err)[:200])


def jparse(s):
    m = re.search(r'\{.*\}', s or '', re.S)
    try: return json.loads(m.group(0)) if m else None
    except Exception: return None  # noqa: E722


def cellset(bs): return {(x + i, y + j, z) for h, w, x, y, z in bs for i in range(h) for j in range(w)}


def gt_iou(bs, gt):
    """3D IoU vs GT after the best xy shift (GT may be placed elsewhere on the grid)."""
    A = cellset(bs); G = cellset(gt); best = 0.0
    ax = np.mean([c[0] for c in A]); ay = np.mean([c[1] for c in A]); gx = np.mean([c[0] for c in G]); gy = np.mean([c[1] for c in G])
    for dx in range(int(round(ax - gx)) - 3, int(round(ax - gx)) + 4):
        for dy in range(int(round(ay - gy)) - 3, int(round(ay - gy)) + 4):
            S = {(x + dx, y + dy, z) for x, y, z in G}; best = max(best, len(A & S) / len(A | S))
    return round(best, 3)


def top_holes(bs):
    Z = max(b[4] for b in bs) + 1; g = np.zeros((W, W, Z), bool)
    for h, w, x, y, z in bs: g[x:x + h, y:y + w, z] = True
    zs = int(np.argmax(g.sum((0, 1)))); m = g[:, :, zs]; xs, ys = np.where(m)
    return round(float((~m[xs.min():xs.max() + 1, ys.min():ys.max() + 1]).mean()), 3), zs


def metrics(rep, model, prefix, gt):
    A, B, PC = cellset(rep), cellset(model), cellset(prefix)
    Bp = B - PC; Ap = A - PC
    hz, zs = top_holes(rep)
    cont = rep[len(prefix):]
    return dict(n=len(rep), n_new=len(cont), height=max(b[4] for b in rep) + 1, gt_height=max(b[4] for b in gt) + 1,
                model_height=max(b[4] for b in model) + 1, edit=round(len(Ap ^ Bp) / max(1, len(Bp)), 3),
                kept_model_cells=round(len(Ap & Bp) / max(1, len(Bp)), 3), added=len(Ap - Bp), removed=len(Bp - Ap),
                gt_iou=gt_iou(rep, gt), model_gt_iou=gt_iou(model, gt), top_holes=hz, top_z=zs,
                small_share=round(sum(h * w <= 2 for h, w, *_ in cont) / max(1, len(cont)), 3),
                model_small_share=round(sum(h * w <= 2 for h, w, *_ in model[len(prefix):]) / max(1, len(model) - len(prefix)), 3))


def realize(plan, prefix, model, cap, hcap, rng):
    """prefix is locked: plan only adds cells at z >= z_start that are not prefix cells."""
    zs = prefix[-1][4] if prefix else 0; rest = model[len(prefix):]; new = []; notes = []
    for L in sorted(plan.get('layers', []), key=lambda L: int(L.get('z', -1))):
        z = int(L.get('z', -1))
        if z < zs or z >= min(W, hcap): notes.append(f'skip z={z}'); continue
        if L.get('keep'): new += [b for b in rest if b[4] == z]; continue
        cs = set()
        for rc in L.get('rects', []):
            x0, x1, y0, y1 = [max(0, min(W - 1, int(v))) for v in rc]
            cs |= {(x, y) for x in range(min(x0, x1), max(x0, x1) + 1) for y in range(min(y0, y1), max(y0, y1) + 1)}
        cs -= cells(prefix + new, z)
        if cs: new += pl.tile_layer(cs, z, prefix + new, rng)
    full = prefix + new
    if not KEEP.search(cap):
        filled = pl.holefill(full, cap, rng)
        full = full + [b for b in filled[len(full):] if b[4] >= zs]
    cont = sorted(full[len(prefix):], key=lambda b: (b[4], -b[2], -b[3]))
    return prefix + cont, notes


def _stab(txt):
    from brickgpt.data import BrickStructure
    b = BrickStructure.from_txt(txt); sc = np.asarray(b.stability_scores(), dtype=float); bs = P(txt)
    per = sc.reshape(len(bs), -1).max(1) if sc.size and sc.size % len(bs) == 0 else None
    bad = sorted({bs[i][4] for i in range(len(bs)) if per is not None and per[i] >= 1})
    return dict(stable=bool(sc.max() < 1), max_score=round(float(sc.max()), 4), bad_layers=bad)


def stab(txt):
    try: return GRB.submit(_stab, txt).result(timeout=600)
    except Exception as e: return dict(stable=None, error=str(e)[:300])  # noqa: BLE001


PAL = ['#bfc5cc', '#9aa3ad', '#d4d8dc', '#aab2ba', '#c9ced3']


def render_png(args):
    bs, view, npref = args
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    g = {i for c in components(bs) if c['grounded'] for i in c['idx']}
    Z = max(b[4] for b in bs) + 1; S = max(20, Z); vox = np.zeros((20, 20, S), bool); col = np.empty((20, 20, S), object)
    for k, (h, w, x, y, z) in enumerate(bs):
        vox[x:x + h, y:y + w, z] = True
        col[x:x + h, y:y + w, z] = '#e0453a' if k not in g else (PAL[k % 5] if k < npref else ['#7fa7d9', '#6b95cc', '#93b5e0'][k % 3])
    fig = plt.figure(figsize=(3, 3)); ax = fig.add_subplot(projection='3d'); ax.set_axis_off()
    ax.voxels(vox, facecolors=col, edgecolor='#444', linewidth=0.12); ax.set_box_aspect((1, 1, S / 20)); ax.view_init(22, view)
    b = io.BytesIO(); fig.savefig(b, dpi=80, format='png'); plt.close(fig); return base64.b64encode(b.getvalue()).decode()


def imgs(bs, npref=0): return [PP.submit(render_png, (bs, v, npref)).result() for v in (-55, 35)]


def vis(text, ims, mt=16000, extra=None):
    c = [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + i}} for i in ims]
    return llm([{"role": "user", "content": c}], VIS_MODEL, mt, extra=extra)


BLIND_Q = ("This is a LEGO model (2 views of the same build). Which object is it?\n"
           "A) table  B) chair  C) sofa or bench  D) stool  E) shelf or cabinet  F) unrecognizable blob or box\n"
           "Answer with ONE letter only.")
CHECK_Q = """Images 1-2: the REFERENCE LEGO model (human-made) of: "{cap}".
Images 3-4: a CANDIDATE LEGO model that should be the same kind of object with the same part layout (exact bricks may differ; grey = old part, blue = new part).
Answer each question with one letter, then list concrete problems. JSON only:
{{"q1_same_object": "A same object type | B different",
 "q2_legs": "A same number and placement of legs/base | B different | C no legs in either",
 "q3_top": "A seat/top at similar height and size | B different",
 "q4_back": "A backrest similar | B different | C neither has one",
 "q5_artifacts": "A clean | B has floating/odd towers, blobs or solid boxes",
 "q6_keywords": "A every shape/count word in the caption (e.g. round, hexagonal, three legs, curved, tall back) is visible in the CANDIDATE | B at least one is missing",
 "issues": ["..."]}}
Example answer: {{"q1_same_object":"A","q2_legs":"B","q3_top":"A","q4_back":"C","q5_artifacts":"A","q6_keywords":"B","issues":["candidate has 2 legs, reference has 4","caption says round top, candidate top is square"]}}"""


def letter(s):
    m = re.findall(r'\b([A-F])\b', (s or '').upper()); return m[-1] if m else '?'


def judge(case, rep, npref, gt_ims):
    ims = imgs(rep, npref)
    with ThreadPoolExecutor(2) as ex:
        fb = ex.submit(vis, BLIND_Q, ims, 200, {'thinking': {'type': 'disabled'}}); fc = ex.submit(vis, CHECK_Q.format(cap=case['caption']), gt_ims + ims, 16000, {'reasoning_effort': 'low'})
        rb, rc = fb.result(), fc.result()
    want = {'chair': 'BCD', 'table': 'A'}[CAT[case['cat']]]
    b = letter(rb['content']); chk = jparse(rc['content']) or {}
    q = {k: (str(chk.get(k, '?')).strip()[:1].upper()) for k in ('q1_same_object', 'q2_legs', 'q3_top', 'q4_back', 'q5_artifacts', 'q6_keywords')}
    ok_parts = q['q1_same_object'] == 'A' and q['q2_legs'] in 'AC' and q['q3_top'] == 'A' and q['q4_back'] in 'AC' and q['q5_artifacts'] == 'A' and q['q6_keywords'] == 'A'
    return dict(blind=b, blind_ok=b in want, parts=q, parts_ok=ok_parts, issues=[str(i) for i in chk.get('issues', [])][:6],
                blind_raw=rb, check_raw=rc, ok=(b in want) and ok_parts, imgs=ims)


def loop(case, si, gt_ims, done=None):
    rng = random.Random(si * 7 + 11); gt, model, npref = case['gt'], case['model'], case['npref']; prefix = model[:npref]
    hcap = max(max(b[4] for b in gt), max(b[4] for b in model)) + 3
    msgs = build_messages(case['caption'], gt, model, npref); rounds = []; temp = [0.3, 0.5, 0.7, 0.9, 1.0, 1.1][si % 6]
    for rd in range(ROUNDS):
        if done is not None and done.is_set() and rd > 0: break
        r = llm(msgs, PLAN_MODEL, 8000, True, temp); plan = jparse(r['content'])
        rec = dict(round=rd + 1, temp=temp, user_msg=msgs[-1]['content'], raw=r, plan=plan); fb = None
        try:
            rep, notes = realize(plan, prefix, model, case['caption'], hcap, rng) if plan else ([], ['no json'])
        except Exception as e:  # noqa: BLE001
            rep, notes = [], [f'realize error {e}']
        rec['notes'] = notes
        if not plan or len(rep) <= npref:
            fb = "Your answer was not a valid plan (or added nothing). Return the full JSON as specified."
        else:
            rec['txt'] = TXT(rep); rec['m'] = metrics(rep, model, prefix, gt)
            fl = [i for c in components(rep) if not c['grounded'] for i in c['idx']]; rec['floating'] = len(fl)
            rec['gt_ignored'] = bool(plan.get('gt_ignored')); rec['gt_reason'] = plan.get('gt_reason', ''); rec['why'] = plan.get('why', '')
            if fl:
                fb = FB_FLOAT.format(n=len(fl), zs=sorted({rep[i][4] for i in fl}))
            else:
                g = stab(rec['txt']); rec['gurobi'] = g
                if g.get('stable') is False:
                    fb = FB_UNSTABLE.format(zs=g['bad_layers'] or '?')
                else:
                    j = judge(case, rep, npref, gt_ims); rec['vision'] = {k: v for k, v in j.items() if k != 'imgs'}
                    if j['ok'] and g.get('stable'):
                        rounds.append(rec)
                        if done is not None: done.set()
                        return dict(ok=True, rounds=rounds, best=rec)
                    fb = FB_VISION.format(blind={'A': 'table', 'B': 'chair', 'C': 'sofa/bench', 'D': 'stool', 'E': 'shelf/cabinet', 'F': 'unrecognizable blob/box'}.get(j['blind'], '?'),
                                          issues='; '.join(j['issues']) or json.dumps(j['parts']))
        rec['feedback'] = fb; rounds.append(rec)
        msgs = msgs + [{"role": "assistant", "content": r['content'] or '{}'}, {"role": "user", "content": fb}]
    good = [x for x in rounds if x.get('txt') and x.get('floating') == 0 and (x.get('gurobi') or {}).get('stable')]
    return dict(ok=False, rounds=rounds, best=good[-1] if good else None)


def run_case(case):
    t = time.time(); gt_ims = imgs(case['gt'], 10 ** 6)
    done = threading.Event() if os.environ.get('EARLY_STOP', '1') == '1' else None
    with ThreadPoolExecutor(NPLAN) as ex: L = list(ex.map(lambda si: loop(case, si, gt_ims, done), range(NPLAN)))
    cands = [l['best'] for l in L if l['ok']]
    pick = max(cands, key=lambda r: r['m']['gt_iou'] - 0.3 * r['m']['edit'], default=None)
    return dict(uid=case['uid'], caption=case['caption'], cat=case['cat'], npref=case['npref'], gt_txt=TXT(case['gt']),
                model_txt=TXT(case['model']), model_m=dict(gt_iou=gt_iou(case['model'], case['gt'])), loops=L,
                pick=None if pick is None else dict(txt=pick['txt'], m=pick['m'], gurobi=pick['gurobi'], vision=pick['vision'],
                                                    gt_ignored=pick['gt_ignored'], why=pick['why']),
                secs=round(time.time() - t, 1))


if __name__ == '__main__':
    cf, od = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 10; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    os.makedirs(od, exist_ok=True); U = json.load(open(cf)); sel = random.Random(seed).sample(U, n) if n < len(U) else U
    cases = [dict(uid=r['uid'], caption=r['caption'], cat=r['cat'], gt=P(r['gt_txt']), model=P(r['orig_txt']), npref=int(r['prefix_len'])) for r in sel]
    json.dump(dict(system=SYSTEM, example_messages=build_messages(cases[0]['caption'], cases[0]['gt'], cases[0]['model'], cases[0]['npref'])),
              open(od + '/prompt_used.json', 'w'), indent=1)
    PP = ProcessPoolExecutor(1); GRB = ProcessPoolExecutor(int(os.environ.get('NGRB', 2))); T = time.time()
    with ThreadPoolExecutor(min(len(cases), int(os.environ.get('NCASE_PAR', 10)))) as ex:
        res = []
        for r in ex.map(run_case, cases):
            res.append(r); json.dump(r, open(f"{od}/case_{r['uid'][:8]}.json", 'w'), indent=1)
            print(r['uid'][:8], r['secs'], [(l['ok'], len(l['rounds'])) for l in r['loops']], r['pick'] and r['pick']['m'], flush=True)
    wall = round(time.time() - T, 1)
    json.dump(dict(results=res, usage=USAGE, wall=wall, plan_model=PLAN_MODEL, nplan=NPLAN, rounds=ROUNDS), open(od + '/res.json', 'w'), indent=1)
    print('wall', wall, 'usage', USAGE, 'picked', sum(r['pick'] is not None for r in res), '/', len(res))
