Midway split (due Fri Nov 20, 11:59pm)

Megha: baseline runs (critical path)
- Llama access, GPU, Gurobi WLS license (same steps as Ivan's SETUP.md)
- Fix the 'lego'/'bricks' crash in the generation script; share the fixed script with Ivan ASAP
- 20-prompt timing test, then:
  - RS only, 250 prompts (Stable@1, the key number)
  - Full RS + RB on a subset (20–50 prompts), if time allows
- Outputs in runs/{setting}_{prompts}_s{seed}/ so Elwin's pipeline picks them up
- Log GPU type + hours, send to Elwin for Section 7
- Section 5 baseline paragraph: what ran, timing, gaps from the paper and why

Ivan: methods, training pipeline, framing, backup baseline
- Section 4 (Approach): BrickGPT baseline, DPO-seq, BrickDPO-style DPO-prefix, DPO-local as main method; pair format, EOS handling, IoU filter, hyperparameters
- DPO pipeline check: three pair formats through the trainer on synthetic pairs, loss goes down (pipeline check only, not a result)
- Section 7 (Compute): actual use from Megha's + Ivan's logs, plus extra $450 (rubric) and $1,000 (handout) plans
- Section 5 prose referencing skeleton Tables 2–4 / Figures 2–4
- Section 6 (Plan): timeline with owners/dates; pilot DPO-local moved to Nov 25 and why
- Backup baseline: No RS/no RB, 250 prompts on free Kaggle/Colab T4 (no Gurobi needed at generation), with Megha's fixed script and same output format; report whatever n finishes
- Send all sections to Elwin by 9:30pm

Elwin: evaluation, Sections 1–3, tables, merge
- Eval pipeline: validity, stability, shape stats, CIs, tested on ground-truth builds (also labels stability for Ivan's No RS/no RB outputs)
- Section 2 (Dataset/Task/Metrics), nearly final
- Table 1 filled from Megha's + Ivan's runs
- Skeleton Tables 2–4 and Figures 2–4
- Section 1 (Intro) and Section 3 (Related Work, mostly from the proposal)
- Merge all sections into the course template, check formatting and the 3–4 page limit (no appendix) by 10pm

All
- Section 6 AI-use disclosure: each person writes their own part (what AI did, which tool, how verified, future use)
- Everyone proofreads by 10:30pm; submit on Phigrade (group submission) by 11:30pm
