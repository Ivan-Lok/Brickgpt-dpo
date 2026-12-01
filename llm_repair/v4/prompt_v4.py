"""Repair v4 prompt builder (explicit prompt, Ivan 2026-11-30 17:53 ET). AI-generated, declare in AI_USE_LOG.
Planner = deepseek-chat (text). Few-shot = 3 Claude pilot repairs (train_prefix idx 129,144,166; Gurobi-stable).
Usage: from prompt_v4 import build_messages, find_prefix_len
  msgs = build_messages(caption, gt_bricks, model_bricks, prefix_len)
Bricks = (h,w,x,y,z) tuples (pipeline.P parses txt)."""
import os,sys,json
D=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,os.path.join(D,'..'))
from pipeline import P,W
from brickrl.connectivity_guard import components

SYSTEM = """You repair LEGO models built by a small model ("BrickGPT"). You plan ONE layer at a time as rectangles; our code tiles the rectangles with real bricks, checks connectivity, then runs a physics solver (Gurobi). Answer JSON only.

WORLD
- Grid 20x20, x = row 0..19 (top to bottom in the grids), y = column 0..19 (left to right), z = layer, 0 = ground. Max 20 layers.
- Caption words about SHAPE or COUNT are hard requirements: round/circular/hexagonal/oval tops must have that outline (use several rects, stepped like GT's rect list), "three legs" means exactly 3 legs, "five supports" means 5, etc. A plain rectangle for a round top is WRONG.
- Do NOT put the same big rectangle on every layer (that makes a solid box, which is wrong). Each layer must follow the GT layer at the same height: e.g. a chair is legs (several small pieces), then a seat (one wide layer), then a thin backrest (1-2 cells deep) along one edge.
- Bricks: 1x1 1x2 1x4 1x6 1x8 2x2 2x4 2x6 (and rotations). You do NOT pick bricks; you give rectangles, code tiles them with the largest bricks and staggers seams between layers.
- A cell is supported only if the cell directly below (z-1) is filled, or its brick also overlaps a supported cell. Everything must connect down to z=0. Nothing can be supported from the side.
- The model builds bottom-up, so its mistake is always ABOVE a correct "locked prefix". You never touch the prefix.

WHAT YOU GET
1. Caption (what the object must be).
2. GT = the real human-made LEGO model for this caption. It is the TRUTH for the object's parts, proportions and part layout (where legs are, how thick the top is, how tall the back is). Copy its STRUCTURE, not its exact bricks. GT may be shifted relative to the model build: keep the model's position (anchored by the locked prefix) and transfer GT's shape relative to it. Only if GT clearly contradicts the caption may you deviate; then set "gt_ignored": true with a concrete reason.
3. MODEL BUILD, side by side with GT, per layer. Symbols in the MODEL column: '#' locked prefix (keep), 'o' model's own cells above the prefix (you may keep or change), '.' empty. GT column: '#' filled.

YOUR GOAL (in this order)
1. Physically stable and connected (hard).
2. Matches the caption AND GT's part layout: same number/placement of legs, same seat/top height (+-1 layer), same backrest height (+-2), similar footprint.
3. Smooth surfaces: tabletop / seat = one solid rectangle (no holes) unless the caption says slatted/open; backrest layers consistent with each other.
4. Small edit: keep the model's cells above the prefix when they already fit GT; change only what is wrong.

PRACTICAL RULES (from repairs that passed Gurobi)
- Legs: at least 2x2 per leg, straight columns, same footprint every layer.
- A top/seat rectangle must cover every leg top below it; overhang at most 2 cells beyond the outermost support.
- A backrest must sit ON the seat (overlap the seat by >= 2 cells in depth), not beside it.
- If the prefix's top layer is incomplete, you may ADD cells on that layer (they must be supported by z-1).

OUTPUT (JSON only)
{"gt_layout": "GT's parts per layer range above z_start, e.g. 'z8: seat x2-9 y4-13 | z9-15: backrest x2-3 y4-13'",
 "why": "<= 3 sentences: what is wrong vs caption/GT and what you change",
 "gt_ignored": false, "gt_reason": "",
 "layers": [{"z": k, "rects": [[x0,x1,y0,y1], ...]}, ...]}
- List every layer from z_start (given) to the top. rects are inclusive and give the FULL set of non-prefix cells of that layer (prefix cells are added by code automatically).
- {"z": k, "keep": true} = keep the model's 'o' cells of that layer unchanged.
- Layers you do not list above the top = empty."""

def cells(bs,z): return {(x+i,y+j) for h,w,x,y,zz in bs if zz==z for i in range(h) for j in range(w)}

def side_by_side(gt,model,npref):
    pre,rest=model[:npref],model[npref:]
    Z=max([b[4] for b in gt]+[b[4] for b in model])+1
    out=["layer grids: left = GT, right = MODEL ('#' locked prefix, 'o' model above prefix)"]
    for z in range(Z):
        G,Pc,R=cells(gt,z),cells(pre,z),cells(rest,z)
        if not (G or Pc or R): continue
        out.append(f"z={z}   GT{' '*19}MODEL")
        for x in range(W):
            g=''.join('#' if (x,y) in G else '.' for y in range(W))
            m=''.join('#' if (x,y) in Pc else 'o' if (x,y) in R else '.' for y in range(W))
            if '#' in g or '#' in m or 'o' in m: out.append(f"x{x:02d} {g}   {m}")
    return '\n'.join(out)

def rects_of(cs):
    """greedy maximal rectangles covering a cell set (for writing few-shot answers)."""
    cs=set(cs);out=[]
    while cs:
        x,y=min(cs);x1=x
        y1=y
        while (x,y1+1) in cs: y1+=1
        while all((x1+1,yy) in cs for yy in range(y,y1+1)): x1+=1
        out.append([x,x1,y,y1]);cs-={(a,b) for a in range(x,x1+1) for b in range(y,y1+1)}
    return out

def stats(bs):
    Z=max(b[4] for b in bs)+1;xs=[x+i for h,w,x,y,z in bs for i in range(h)];ys=[y+j for h,w,x,y,z in bs for j in range(w)]
    return f"{len(bs)} bricks, height {Z}, bbox x{min(xs)}-{max(xs)} y{min(ys)}-{max(ys)}"

def gt_shift(gt,model,npref):
    """best xy shift of GT onto the model (prefix if >=10 bricks, else whole model), by 3D cell IoU."""
    ref=model[:npref] if npref>=10 else model
    A={(x+i,y+j,z) for h,w,x,y,z in ref for i in range(h) for j in range(w)}
    G=[(x+i,y+j,z) for h,w,x,y,z in gt for i in range(h) for j in range(w)]
    xs=[c[0] for c in G];ys=[c[1] for c in G]
    if npref>=10: G=[c for c in G if c[2]<=max(b[4] for b in ref)]
    best=(-1,0,0)
    for dx in range(-19,20):
        for dy in range(-19,20):
            if min(xs)+dx<0 or max(xs)+dx>=W or min(ys)+dy<0 or max(ys)+dy>=W: continue
            S={(x+dx,y+dy,z) for x,y,z in G}
            v=len(A&S)/max(1,len(A|S))
            if v>best[0]: best=(v,dx,dy)
    return best[1],best[2]

def shift(bs,dx,dy): return [(h,w,x+dx,y+dy,z) for h,w,x,y,z in bs]

def layer_summary(bs,z0=0):
    out=[]
    for z in range(z0,max(b[4] for b in bs)+1):
        cs=cells(bs,z)
        if not cs: continue
        comp=0;seen=set()
        for c in cs:
            if c in seen: continue
            comp+=1;st=[c]
            while st:
                a=st.pop()
                if a in seen: continue
                seen.add(a);st+=[(a[0]+dx,a[1]+dy) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)) if (a[0]+dx,a[1]+dy) in cs]
        xs=[c[0] for c in cs];ys=[c[1] for c in cs]
        out.append(f"z={z}: {len(cs)} cells, {comp} separate piece(s), bbox x{min(xs)}-{max(xs)} y{min(ys)}-{max(ys)}")
    return '\n'.join(out)

def gt_rects(gt,zs):
    return '\n'.join(f"z={z}: {json.dumps(rects_of(cells(gt,z)))}" for z in range(zs,max(b[4] for b in gt)+1) if cells(gt,z))

def user_block(caption,gt,model,npref):
    zs=model[npref-1][4] if npref else 0
    dx,dy=gt_shift(gt,model,npref);gt=shift(gt,dx,dy)
    return (f"Caption: {caption}\nGT: {stats(gt)}\nMODEL BUILD: {stats(model)}; locked prefix = first {npref} bricks (layers 0..{zs}).\n"
            f"GT has been SHIFTED by (dx={dx}, dy={dy}) so it lines up with the model build: GT cells are now in the model's coordinates. Above the prefix you can copy GT's layer shapes directly.\n"
            f"z_start = {zs}\n\nGT layer summary (pieces = separate blobs, e.g. 4 pieces = 4 legs):\n{layer_summary(gt)}\n\n"
            f"GT layers from z_start up as rect lists (shifted; you may copy these exactly, they keep round/angled outlines):\n{gt_rects(gt,zs)}\n\n{side_by_side(gt,model,npref)}")

def find_prefix_len(model):
    """Fallback when the log has no prefix_len: cut before the first brick that is ungrounded right after placement."""
    for i in range(1,len(model)+1):
        if any(not c['grounded'] for c in components(model[:i])): return i-1
    return len(model)

FEWSHOT_IDX=(129,144,166)
def _fewshot():
    L=[json.loads(l) for l in open(os.path.join(D,'..','train_prefix.jsonl'))]
    G=json.load(open(os.path.join(D,'..','gt_by_uid.json')))
    pil=json.load(open(os.path.join(D,'..','..','diag_1130','llm_repair_pilot.json')))
    msgs=[]
    for i in FEWSHOT_IDX:
        r=L[i];pre=P(r['prefix_txt']);model=pre+P(r['rejected_txt']);gt=P(G[r['uid']]);rep=P(pil[str(i)]['repair_txt'])
        zs=pre[-1][4];Z=max(b[4] for b in rep)+1
        layers=[{"z":z,"rects":rects_of(cells(rep,z)-cells(pre,z))} for z in range(zs,Z)]
        layers=[l for l in layers if l['rects'] or l['z']>zs]
        dx,dy=gt_shift(gt,model,len(pre))
        gtl=layer_summary(shift(gt,dx,dy),zs).split('\n')
        ans={"gt_layout":" | ".join(gtl[:12]),"why":"Above the prefix the model's bricks float and do not follow GT. For each layer from z_start up I take GT's layer shape (already shifted) as the target, keep model cells that agree with it, and make sure every rect sits on the layer below.","gt_ignored":False,"gt_reason":"","layers":layers}
        msgs+=[{"role":"user","content":"EXAMPLE\n"+user_block(r['caption'],gt,model,len(pre))},{"role":"assistant","content":json.dumps(ans)}]
    return msgs

def build_messages(caption,gt,model,prefix_len=None):
    npref=prefix_len if prefix_len is not None else find_prefix_len(model)
    return [{"role":"system","content":SYSTEM}]+_fewshot()+[{"role":"user","content":"NOW YOUR CASE\n"+user_block(caption,gt,model,npref)}]

# Feedback messages for later rounds (send as the next user turn, exact text):
FB_FLOAT="Code check: {n} cells are not supported (layers {zs}). Each rect must overlap filled cells of the layer below. Return the full corrected JSON."
FB_UNSTABLE="Gurobi: the build is connected but physically unstable; overloaded bricks at layers {zs}. Add or widen supports under those layers; do not change the look. Return the full corrected JSON."
FB_VISION="A viewer who saw only the image (no caption) called it: \"{blind}\". A checker comparing it to the caption and GT listed: {issues}. Fix these, keep what is already right, follow GT's layout. Return the full corrected JSON."
