# Best-of-N re-rank DPO from ep2 (plan, 2026-11-30 18:20 ET; AI-generated, Claude)
Ivan chose: sample with prefix DPO ep2 (runs/final/models/prefix), DPO from ep2 (ref = ep2). Pilot first: 20 prefixes.
1. Sample: 542 SFT rollback prefixes from rollbacks_tc (245 train captions, no eval prompts; filtered prefix_len<=1.2xGT,
   height<=GT+3); order = first-GG prefix per caption first. N=6 per prefix, eval setting rs (temp 0.6, RS on, RB off).
   Log every candidate brick + logprob, seed, Gurobi tol0/1e-6 labels, per-brick stress. Cap max_bricks = prefix+2xGT+20.
2. Render every sample + each caption's GT (Cycles 64spp OIDN, as the 131 CLIP eval); CLIPScore, DINO-vs-GT, CLIP-img-vs-GT, voxel IoU.
3. Pairs (bon_pairs.py): chosen = stable tol0 + EOS + <=1.5xGT + height<=GT+3 + CLIP >= own GT CLIP - .01, best by CLIP+0.25Q.
   Rejected types: S unstable (closest small-brick share); C stable low-CLIP (margin >=.015 AND chosen wins >=2 of CLIP/DINO/IoU);
   L over-long (>2xGT or no EOS); Q geometric (off by default). <=2 pairs/prefix, voxel diff >=5%; dataset balance on
   small-brick share and on length (non-L). DPO only, no unlikelihood/penalty.
4. Verify: DeepSeek flash vision (thinking off), pairwise both orders; Claude (in-session, contact sheets) reviews
   disagreements + 30 random. Keep pairs where the judge agrees in both orders.
5. DPO from ep2, ep4 hyperparameters (lr 2e-4, beta .1, 2 epochs), new pairs only (target >=284). Eval 131: Stable@1 tol0,
   GT NLL, CLIP/DINO, fill, template collapse; judge on signals not used in training (DINO change, human spot check).
Files: /mnt/project-files/brickgpt-project/bon/ (bon_sample.py, bon_run.sh, bon_clip.py/.sh, bon_pairs.py, prefix_pool.jsonl).
