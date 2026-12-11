"""DSG-style question generation for object captions, category-neutral v2 2026-12-11 (AI-generated, Claude, 2026-12-01)."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from ds import call, parse_json, USAGE
PROMPT = '''You turn a caption of an object into a Davidsonian-style checklist of atomic yes/no questions.
The object will be judged from rendered images of a COARSE LEGO brick model (blocky, no colour cues, no textures).

Rules:
- One fact per question. Every question must be answerable "yes" for a model that matches the caption.
- Only ask about things VISIBLE in a blocky shape: object identity, parts (seat, backrest, armrests, legs, tabletop,
  pedestal, base, shelf, stretchers), counts that the caption states, overall shape (round, square, rectangular,
  L-shaped, elliptical), relative size/height (high back, low, wide), placement/relations (legs at corners, top offset,
  base connected, open space underneath, layered top).
- Skip non-visual or subjective words: sturdy, stable, modern, elegant, minimalist, comfortable, balanced, materials, colours.
- Q1 is always the object identity (parent null). Part questions depend on Q1; attribute/count questions about a part
  depend on that part's existence question.
- 3 to 7 questions. Do not invent details absent from the caption.
- type is one of: object, part, count, shape, size, relation.

Output strict JSON only: [{"id":"Q1","type":"object","parent":null,"q":"..."}, ...]

Example 1
Caption: Square chair with a high backrest, squared armrests, and four sturdy legs.
[{"id":"Q1","type":"object","parent":null,"q":"Is this a chair?"},
 {"id":"Q2","type":"part","parent":"Q1","q":"Does the chair have a backrest?"},
 {"id":"Q3","type":"size","parent":"Q2","q":"Is the backrest clearly taller than the seat is high above the ground?"},
 {"id":"Q4","type":"part","parent":"Q1","q":"Does the chair have armrests?"},
 {"id":"Q5","type":"part","parent":"Q1","q":"Does the chair stand on separate legs (not a solid block)?"},
 {"id":"Q6","type":"count","parent":"Q5","q":"Does the chair have four legs?"},
 {"id":"Q7","type":"shape","parent":"Q1","q":"Is the seat square in outline?"}]

Example 2
Caption: Rectangular tabletop on a layered, offset pedestal structure.
[{"id":"Q1","type":"object","parent":null,"q":"Is this a table?"},
 {"id":"Q2","type":"shape","parent":"Q1","q":"Is the tabletop rectangular?"},
 {"id":"Q3","type":"part","parent":"Q1","q":"Is the top supported by a central pedestal rather than separate corner legs?"},
 {"id":"Q4","type":"relation","parent":"Q3","q":"Is the pedestal made of stacked layers of different sizes?"},
 {"id":"Q5","type":"relation","parent":"Q3","q":"Is the pedestal offset from the centre of the tabletop?"}]

Example 3
Caption: A modern, elegant round table with three legs and a minimalist look.
[{"id":"Q1","type":"object","parent":null,"q":"Is this a table?"},
 {"id":"Q2","type":"shape","parent":"Q1","q":"Is the tabletop round?"},
 {"id":"Q3","type":"part","parent":"Q1","q":"Does the table stand on separate legs?"},
 {"id":"Q4","type":"count","parent":"Q3","q":"Does the table have three legs?"}]

Caption: {CAP}
'''
def one(x):
    raw, _ = call("deepseek-chat", [{"type": "text", "text": PROMPT.replace("{CAP}", x["caption"])}], max_tokens=800, temperature=0)
    try:
        qs = parse_json(raw); ok = True
    except Exception:
        qs, ok = [], False
    return dict(x, questions=qs, ok=ok, raw=raw)
if __name__ == "__main__":
    ev = json.load(open(sys.argv[1]))
    with ThreadPoolExecutor(16) as ex:
        out = list(ex.map(one, ev))
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("ok", sum(o["ok"] for o in out), "/", len(out), "usage", USAGE)
