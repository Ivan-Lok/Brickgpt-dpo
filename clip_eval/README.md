# CLIP / DINOv2 check on rendered builds (AI-generated, 2026-11-30; run on East the same day)

Question: are builds much longer than GT still faithful to their caption? Official BrickGPT rendering and metric
definitions (AvaLovelace1/BrickGPT-experiments@7c3cce4; that repo has no licence, so this is our own code).

On a GPU box that has `~/brickgpt-project` (training env) with these scripts in `clip_eval/`:

    bash clip_eval/setup_render_env.sh && source ~/render_deps/render_env.sh   # downloads listed in the script
    python clip_eval/render_all.py --only gt --limit 3                         # smoke test; shows GPU and s/image
    python clip_eval/render_all.py --device CUDA --samples 64 --denoiser OPENIMAGEDENOISE   # the settings used
    CUDA_VISIBLE_DEVICES= python clip_eval/metrics.py                          # CPU; -> runs/clip_eval/results/

Environment notes (found while setting East up): bpy 4.4.0 (5.0.1 lacks a node ImportLDraw uses); install with
`uv --no-config` (the project's numpy override would force numpy 2); openai-clip's `pkg_resources` import is patched;
`background.exr` is missing at the pinned ImportLDraw commit and is fetched from AvaLovelace1/ImportLDraw commit
6f9d51e (sha256 83f78d60…06ed86, checked by the setup script). The OptiX denoiser fails to start on the A10G box.

## Render settings used (same for every model)

Cycles CUDA, **64 samples** + OpenImageDenoise (official: 512 samples), 512x512, fov 45. Time per image on the A10G,
sharing the GPU with training: 15.5 s at 512 samples, 7.2 s at 64. Check on 9 GT builds, 64 vs 512 samples
(`compare_settings.py`): CLIPScore mean 0.3367 vs 0.3389 (mean difference -0.0022, largest 0.0065; the 9 official
scores span 0.113). Image similarity of the same build rendered both ways: CLIP 0.9992 (min 0.9984) and DINOv2
0.9897 (min 0.9879), against 0.966 / 0.852 on average between different builds. The settings of every render run are
logged in runs/clip_eval/renders/render_meta.json.

Metrics run on the **CPU (fp32)** for every model (the official code uses fp16 on CUDA), so all models are scored
the same way while the GPU runs evals.

## Outputs

`per_caption.csv`, `summary.md` / `summary.json` (mean per model with bootstrap 95% CI and paired difference vs
prefix(ep2), also on the captions where that model's build is >1.5x / >2x GT), and `per_build.jsonl`: one line per
build with `object_id`, `model` ("GT" = the ground-truth build scored against its own caption), `clip_text` (CLIPScore
vs the caption), `clip_img_vs_gt`, `dino_vs_gt`, `stable@0` (tol 0, from the run's failures.json; null for GT),
`n_bricks`, `gt_bricks`, `excluded` (reason when a build has no scores). On the Mac the combined file is
`project/runs/clip_eval/per_build.jsonl` (rows are only ever appended); each run's folder is kept next to it.

## Notes

- Sources (box paths): GT, runs/final/{sft,local_m5,prefix}, runs/guard_harvest/eval/{prefix_ep3,sftsup_then_dpo}
  (armA). Add later runs with `--add prefix_ep4=runs/guard_harvest/eval/prefix_ep4` (same for other arms).
  Runs produced on West have to be copied to East via the Mac first.
- CLIPScore uses the eval row's `caption` (what run_baseline passed to the models). The prompt inside `messages` is a
  different caption for all 131 rows.
- Subsets ">1.5x GT" / ">2x GT" use each model's own build length, so they are descriptive, not controlled.
  >2x GT counts: sft 7, local_m5 4, prefix 5, prefix_ep3 13, prefix_ep4 14, armA 4 (of 131).
- East automation (2026-11-30): `render_dispatch.sh` renders the models of `render_queue.txt` one at a time with
  `render_guarded_v2.sh` (only while an eval runs, with a GPU memory guard, or on an idle box). A 2-process test
  during an arm's pair_logp step ran the GPU out of memory (the render failed, the arm did not), so use 1 process
  while jobs run.

Tests (CPU, no downloads, run on the Mac in the 10423-brick env):
`python clip_eval/test_clip_eval.py --source prefix_ep3=<mac path> --source armA=<mac path>`
Passed on 2026-11-30 (table logic, to_ldr on all 786 builds, mock end-to-end, per_build.jsonl). On East the real
renderer and the CLIP / DINOv2 models ran on all 393 builds of the first batch (GT, prefix, prefix_ep4).
