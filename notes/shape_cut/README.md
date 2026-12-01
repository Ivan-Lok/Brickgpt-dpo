# shape_cut Step 0 (2026-12-01, 0 GPU)
Code: shape_cut.py (run: python3 -I shape_cut.py <samples jsonl files>). Outputs: priors.json, report.json, report_cuttable.json, per_sample.jsonl.
Data: S3 xfer ep2s_{east,west}_0722.tgz + earlier samples files (194 unique samples, 63 table captions, leak list dropped = 0 hits). Re-run when newer syncs land.
Priors (6740 train GT tables, minus leak/eval/fresh): leg_frac P10/25/75/90 = .22/.60/.79/.85; aspect = .42/.50/.84/1.12.
Caveats: leg_frac low tail (P10 .22) + 8 samples with top_z=1 -> detector sometimes fires on foot layer (1x1->2x2); 36/123 samples have no detectable top (excluded from cuts).

## FVB extension (fvb_cuts.py)
- pilot_cuts.jsonl: 50 cuts / 40 distinct captions = 20 shape (10 table captions x leg-top+mid-leg) + 30 phys (15 chair, 15 table; Gurobi first_flagged_idx_strict, prefix=bricks[:idx]). Leak list removed.
- joint_pass_partial.json: pass rate WITHOUT DSG yet (stable tol0 + EOS + table P25-P75; chairs exempt). Re-run `python3 -I fvb_cuts.py <samples>` once dsg/results/h2/*.jsonl exists (expects sample_id + pass|dsg fields; check the format).
- Caveat: first_flagged is from the full-build analysis; not yet checked vs incremental prefix scan (upstream rollback).
- DSG joint (dsg_h2_deepseek.jsonl, 151 eos): see report in joint_pass_partial.json keys JOINT_*

## FVB full pool v1 (auto)
fvb_full_cuts.py -> fvb_full_pool_v1.jsonl + fvb_full_report_v1.{json,md}. Rerun for refresh (needs boto3 + AWS env). phys cuts all carry needs_gurobi_prefix_check=true.

## How to rerun / what each output is (final, 2026-12-01)
- Rerun: `cd /tmp/sc && python3 -I fvb_full_cuts.py` (needs boto3 + AWS env; reads {east,west}/fs/.../harvest2/h2ep2/samples_*.jsonl from S3, dedupes by sample_id). Writes only cuts not in earlier batches/pilots. `--scan` adds scan candidates (off), `--include_shape` keeps shape cuts (off).
- fvb_full_bNN_{chairs,tables}.jsonl = sampler-format phys cuts (cut_method=flagged, walked-back grounded prefix, leak list + pilot captions excluded); fvb_full_bNN_report.json = counts, cut positions, funnel_non_pilot. b01-b06 exist; Controller's *_clean / *_prefix_check / fvb_scan_* files are its own.
- fvb_pilot_pool.jsonl, fvb_pilot2_*.jsonl = pilots 1/2; fvb_full_pool_v1/v2 = early single-file versions; priors.json, shape_cut.py, per_sample.jsonl, report*.json = Step 0 shape analysis.
