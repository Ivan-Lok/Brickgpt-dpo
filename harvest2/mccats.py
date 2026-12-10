import json, collections, sys
C = collections.Counter()
for l in open(sys.argv[1]):
    r = json.loads(l); C[r.get("category_name") or r.get("category") or r.get("meta", {}).get("category") or "?"] += 1
print(dict(C)); print(list(json.loads(open(sys.argv[1]).readline()).keys()))
