"""Make src_strict/ = copy of src/ + guard_mode 'strict' (Ivan's idea 2026-11-30; AI-generated, see AI_USE_LOG.md).
Strict rule: a brick with z > 0 is rejected unless it overlaps a brick of a GROUNDED component at z-1 (or z+1)
when it is placed -> no ungrounded component is ever built (unless the guard gives up after the cap).
src/ is NOT touched. Each edit is asserted; exits 2 if this src/ version doesn't match.
usage (project root on the box):  python3 strict_guard/apply_strict.py src src_strict
"""
import re
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    sys.exit(f"{dst} exists, refusing to overwrite")
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
cg, rg = dst / "brickrl/connectivity_guard.py", dst / "brickrl/run_guarded.py"
s = cg.read_text()

FN = '''def strict_violation(bricks, new_brick) -> bool:
    """guard_mode 'strict': True if new_brick (z > 0) overlaps no brick of a grounded component at z-1 / z+1."""
    old = parse(bricks)
    nb = parse([new_brick])[0]
    if nb[4] == 0:
        return False
    g = {i for c in components(old) if c["grounded"] for i in c["idx"]}
    return not any(i in g and abs(old[i][4] - nb[4]) == 1 and _overlap(old[i], nb) for i in range(len(old)))


def guard_cut('''


def sub(s, pat, rep, what):
    s2, n = re.subn(pat, rep, s, count=1)
    if n != 1:
        sys.exit(f"edit failed: {what}")
    return s2


s = sub(s, r"def guard_cut\(", FN.replace("\\", "\\\\"), "add strict_violation")
s = sub(s, r'assert guard_mode in \(', 'assert guard_mode in ("strict", ', "assert")
if 'if self.guard_mode not in ("reject", "feedback"):' in s:
    s = s.replace('if self.guard_mode not in ("reject", "feedback"):',
                  'if self.guard_mode not in ("reject", "feedback", "strict"):', 1)
else:
    s = sub(s, r'if self\.guard_mode != "reject":\n(\s+)return super\(\)\.generate_brick_with_rejection_sampling',
            r'if self.guard_mode not in ("reject", "strict"):\n\1return super().generate_brick_with_rejection_sampling',
            "rs gate")
if "nd = new_dead(existing, as_tuple(Brick.from_txt(brick))) if result == \"success\" else []" in s:
    s = s.replace("nd = new_dead(existing, as_tuple(Brick.from_txt(brick))) if result == \"success\" else []",
                  "nd = (((self.guard_mode == \"strict\" and strict_violation(existing, as_tuple(Brick.from_txt(brick)))"
                  " and [dict(top=-1)]) or new_dead(existing, as_tuple(Brick.from_txt(brick))))"
                  " if result == \"success\" else [])", 1)
else:
    s = sub(s, r'if result == "success" and would_kill\(existing, as_tuple\(Brick\.from_txt\(brick\)\)\):',
            'if result == "success" and ((self.guard_mode == "strict" and strict_violation(existing, '
            'as_tuple(Brick.from_txt(brick)))) or would_kill(existing, as_tuple(Brick.from_txt(brick)))):',
            "check")
cg.write_text(s)
r = rg.read_text()
r = sub(r, r'"--guard_mode", choices=\["reject", ', '"--guard_mode", choices=["reject", "strict", ', "cli choices")
rg.write_text(r)
print("ok:", dst)
