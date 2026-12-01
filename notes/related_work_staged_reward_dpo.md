# Related work：staged-reward DPO for 3D / visual generation（2026-12-01）

我哋嘅設定：BrickGPT（Llama-3.2-1B）+ iterative DPO curriculum
L1 Gurobi stability → L2 VLM judge 3-tier prompt fit × stability → BoN pairs → L3 DSG-style part checklist + GPT synthetic prompts + on-policy rounds。

標記：🔴 = 必須 cite / 直接撞題；🟡 = 部分重疊；⚪ = 背景。(abs) = 只讀咗 abstract。

## A. LEGO / brick 直接相關（最緊要）

| | 論文 | 做咩 | 同我哋重疊 |
|---|---|---|---|
| 🔴 | **Rollback-Free Stable Brick Structures Generation** (Xu et al., 2026-05) [arXiv 2605.06947](https://arxiv.org/abs/2605.06947) (abs) | Brick AR model 用 RL 喺 training time 學 physics，reward = collision / connectivity / interlocking / shape conformity，inference 唔使 rollback | 同 L1「distill rollback → training」幾乎同一個 motivation。佢用 RL + rule reward，我哋用 DPO + Gurobi force-balance。**要 cite 並對比** |
| 🔴 | **Sample-Efficient Post-Training for LEGO Spatial-Physics Reasoning** (Yuan et al., 2026) [arXiv 2606.07602](https://arxiv.org/abs/2606.07602) | 5% 數據 SFT（用 **VLM semantic-alignment score** 揀 data）+ PVPO（GRPO-style）RL；reward = validity + voxel Chamfer；用 VLM（MiMo-VL / Gemma / Qwen-VL）評 | 用咗 VLM 揀數據 + physics reward + 同樣 Llama-3.2-1B backbone。但 VLM 只用嚟 filter/eval，**唔係** pairwise preference，亦冇 staged curriculum |
| 🔴 | **BrickAnything** (Ni et al., NeurIPS 2026) [arXiv 2605.26182](https://arxiv.org/abs/2605.26182) (abs) | Point-cloud conditioned brick gen，有 **preference-based alignment post-training**（stability + geometric fidelity）+ rollback | Preference alignment for brick stability，同 L1 重疊；但係 geometry-conditioned，唔係 text |
| 🟡 | **BrickWright** (Pun, …, Zhu; CMU/Stanford, 2026-10) [arXiv 2610.31651](https://arxiv.org/abs/2610.31651) | Inference-time agent 寫 code + validator loop，冇 training | 同一組 BrickGPT 作者。Validity 1.0 → 「stability 已解決」嘅論點會被問：我哋賣點應係 **單一 1B model、冇 test-time loop** |
| 🔴 | **BrickGPT** (Pun et al., ICCV 2025) [arXiv 2505.05469](https://arxiv.org/abs/2505.05469) | SFT + rejection sampling + rollback | Baseline |
| 🔴 | F25 10-423 BrickDPO（課程內舊 project） | rollback prefix → DPO（car only） | 已知，notes 喺 proposal/brickdpo_overlap.md |

## B. Physics / stability reward for 3D gen

| | 論文 | 做咩 | 重疊 |
|---|---|---|---|
| 🔴 | **DSO** (Li, Zheng, Rupprecht, Vedaldi, ICCV 2025) [arXiv 2503.22677](https://arxiv.org/abs/2503.22677) (abs) | 3D generator 用 **DPO / DRO**，label = physics simulator stability score，self-improve on own outputs | 「physics simulator label → DPO」= 我哋 L1 嘅一般化版本（mesh 版）。必 cite |
| 🟡 | **DeepMesh** [arXiv 2503.15265](https://arxiv.org/abs/2503.15265) | AR mesh token model + DPO（human pref + 3D metric） | AR 3D token + DPO |
| 🟡 | **Mesh-RFT** [arXiv 2505.16761](https://arxiv.org/abs/2505.16761) | Mesh gen 用 fine-grained（face-level）RL | 類似我哋 prefix/local-level DPO 嘅「局部 credit」概念 |
| 🟡 | **CAD-Coder** [arXiv 2505.19713](https://arxiv.org/abs/2505.19713) | Text→CAD code，GRPO + geometric reward | LLM 出 3D program + verifiable reward |

## C. VLM / VQA reward for text-to-visual

| | 論文 | 做咩 | 重疊 |
|---|---|---|---|
| 🔴 | **CompGen: Synthetic Curriculum Reinforces Compositional T2I** [arXiv 2511.18378](https://arxiv.org/abs/2511.18378) | Scene graph → **DeepSeek-V3 寫 synthetic prompts**，easy→hard curriculum，reward = MLLM 答 scene-graph binary questions（DSG-style），C-GRPO | **最接近 L3**：synthetic prompt + checklist VQA reward + curriculum。但係 2D image、RL 唔係 DPO、冇 physics |
| 🟡 | **VQAScore** [arXiv 2404.01291](https://arxiv.org/abs/2404.01291) | P("Yes"\|image, question) 做 metric | L2/L3 judge 嘅 scoring 方法 |
| 🟡 | **DSG** [arXiv 2310.18235](https://arxiv.org/abs/2310.18235) | Prompt → dependency question graph 做 eval | L3 checklist 直接源頭 |
| ⚪ | **Generate Any Scene** [arXiv 2412.08221](https://arxiv.org/abs/2412.08221) | Scene graph 合成 prompts 做 T2I training/self-improve | Synthetic prompt loop |
| ⚪ | **VisionReward** [arXiv 2412.21059](https://arxiv.org/abs/2412.21059) | 多維 checklist-style reward（image/video） | 多維分解 reward |
| ⚪ | **SILMM** (CVPR 2025) [paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Qu_SILMM_Self-Improving_Large_Multimodal_Models_for_Compositional_Text-to-Image_Generation_CVPR_2025_paper.pdf) | LMM 自己生成 prompt + 自評 + DPO，iterative | Self-improving loop + DPO |

## D. 3D / diffusion preference alignment（背景）

- **DreamReward** [arXiv 2403.14613](https://arxiv.org/abs/2403.14613)：text-to-3D 用 human-pref reward model
- **DreamDPO** (ICML 2025) [arXiv 2502.04370](https://arxiv.org/abs/2502.04370)：text-to-3D DPO，pairwise 由 reward model / LMM 判
- **DDPO** [arXiv 2305.13301](https://arxiv.org/abs/2305.13301)：diffusion RL，reward 包括 VLM（LLaVA）prompt alignment
- **Diffusion-DPO** [arXiv 2311.12908](https://arxiv.org/abs/2311.12908)
- **Curriculum DPO** (CVPR 2025) [arXiv 2405.13637](https://arxiv.org/abs/2405.13637)：DPO pairs 按難度排 curriculum（單一 reward 內部 easy→hard，唔係分層 reward）

## E. Iterative / self-rewarding DPO（LLM 方法源頭）

- **Self-Rewarding LMs** [arXiv 2401.10020](https://arxiv.org/abs/2401.10020)：model 自己做 judge，iterative DPO rounds

---

## 結論

**已經有人做咗（唔好 claim novel）**
1. Brick gen 用 training-time physics reward 取代 rollback → Rollback-Free (RL)、BrickAnything (preference)
2. Physics simulator label → DPO for 3D → DSO
3. VLM / VQA checklist reward + LLM synthetic prompts + curriculum → CompGen（2D image）
4. Iterative on-policy DPO → Self-Rewarding、SILMM

**睇落仲係新嘅（我哋嘅組合）**
1. **Staged / lexicographic reward**：先 physics、再 VLM tier、再 part checklist，逐層 iterative DPO。搵唔到 3D 有人咁分層做（CompGen 嘅 curriculum 係 prompt 難度，唔係 reward 層次）
2. **VLM tier × hard stability gate 合成 BoN pairs**（physics 做 constraint，semantics 做 preference）用喺 brick/assembly
3. **DSG-style part checklist 用喺 3D assembly**（CompGen 只係 2D）
4. **Prefix/local-level DPO 由 exact solver label**（Gurobi force balance，唔係 simulator rollout / rule），加 dose curve 分析
5. 1B model、冇 test-time rollback / agent loop 嘅 cost 對比（vs BrickGPT rollback、BrickWright agent）

**定位建議（一句）**：「Physics-gated, staged preference curriculum for text-to-assembly generation」— 承認 DSO / Rollback-Free 做咗 L1，CompGen 做咗 2D 版 L3，我哋 contribution = 將三層串成 curriculum + 喺 brick domain 量化每層邊際貢獻。

**未核實**：Rollback-Free、BrickAnything、DSO 只讀 abstract；BrickAnything 用咩 preference 演算法未講明。寫 paper 前要讀全文。

## 更新 2026-12-01：發表地方 + 數字（讀全文）

| 論文 | 發表地方 | Task / model | 關鍵數字 |
|---|---|---|---|
| Rollback-Free (STABLE) 2605.06947 | arXiv only | **Point cloud** → brick，Qwen3.5-2B，SFT→GRPO | BrickGPT 冇 rollback：CollFree 0.10、stab 0.214；BrickGPT+RB：1.00、895 s/樣本；STABLE：0.99、stab 1.000、IoU .907、57.6 s |
| PVPO 2606.07602 | arXiv only（冇寫 venue） | Text → brick（BrickGPT data），Qwen2.5-3B / Llama-3.2-1B，GRPO-style | Stable@1（摘要表，未逐字核實）：Llama-1B 31.3→37.0%；Qwen-3B 77.2→84.3%；VLM score MiMo .68→.84 |
| BrickAnything 2605.26182 | NeurIPS 2026 poster | Point cloud → brick，OPT-350M，DPO | Challenging set：冇 DPO 82.4% → 有 DPO 83.4% stable；rollback .444→.422（DPO 只加 1pp，主要 gain 嚟自 tokenization + validity decoding） |
| DSO 2503.22677 | ICCV 2025 | Image → 3D mesh（TRELLIS），MuJoCo label | Stable 85.1 → DPO 95.1 → DRO 99.0%；難 set 54.5 → 82.6 → 95.5% |
| CompGen 2511.18378 | arXiv only | Text → image（SD-1.5） | 5 bench 平均 54.9 → 66.6%（+11.7） |
| BrickWright 2610.31651 | arXiv（冇寫 venue） | Text → brick，LLM agent 寫 Python，inference-time | Valid 1.000（所有 agent），vanilla 0.09–0.69 |

我哋（131 prompts，Llama-1B，冇 rollback）：SFT 13.7% → prefix DPO ep4 61.8%（+48pp）。CLIP GT .333 / ep4 .324。
注意：metric 定義唔同（CollFree / Valid / Stable@1 / rejection N），唔可以直接放同一張 table；只可以講「relative gain」。
