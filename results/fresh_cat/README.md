# fresh_cat: held-out other-category test (used ONCE, 2026-12-10, Ivan go)
AI-generated (Claude). Set: data/fresh_cat (127 captions, 14 non-chair/table categories, TEST split, sealed since 2026-12-02, sha ff7784be).
Models: SFT = sft_merged (sha 5d07410f), LD-72 = ld72_merged (sha f86333a7, trained on chair/table pairs only).
Run: harvest2/ft_run2.sh with SETS=fresh_cat; rs, rollback off, seed 42, 3 shards, fast sampler; Gurobi tol 0 and 1e-6.
Sampler check after the run: fresh_verify30 fast vs upstream, LD-72 30/30 identical (East); SFT see VERIFY line below.
Scoring: code/score_builds.py (poster metrics, patched for gt_bricks) + code/report.py. Reproduces fresh_test_200 numbers exactly.
Numbers: REPORT.txt. Per build: per_build.csv. Raw: raw/<model>/ (generated_dataset.json, failures.json, meta.json).
VERIFY: SFT fresh_verify30 fast vs upstream 30/30 identical (West, 2026-12-10 ~23:55Z); LD-72 30/30 (East).
