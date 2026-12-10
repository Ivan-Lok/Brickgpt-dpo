import json, ast
e = json.load(open("runs/final/data/eval_tablechair.json")); out = []
for x in e:
    m = x["messages"]; m = ast.literal_eval(m) if isinstance(m, str) else m
    out.append(dict(uid=x["object_id"], caption=x["caption"], category=x["category_id"], gt_bricks=m[-1]["content"], prefix_txt="", prefix_len=0, prefix_id="rq5_" + x["object_id"][:8], src="dev131_EVAL_ONLY"))
open("data/rq5_dev131_EVAL_ONLY.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out)); print(len(out))
