# Red-team：freeze 前方案 A / C / D / E（2026-12-01 01:00 ET）

只讀、冇郁 GPU。按嚴重程度排。

## 1. 【致命】所有決定都喺同一批 131 test prompts 做
- 揀 epoch（ep4）、揀 bonA vs noE、揀 sampler、之後揀 A/C/D 邊個贏，全部用同一個 131。已經 eval 咗 15+ 個 arm → garden of forking paths。
- 131 個 binary：SE ≈ 4.4pp，95% CI ≈ ±8.6pp。bonA .420 vs ep2 .443、sftsup .542 vs ep4 .618 全部係 noise 範圍。
- 公道講：ep4 +17.5pp（p=.0008）大過 selection bias 解釋得到嘅範圍；真正弱點係 single seed。
- **Fix**：即刻拎一批從未用過嘅 caption（test split 未用部分；冇就用從未入過任何 pair 嘅 train caption，要註明）做 fresh test（≥150）。Thu 只喺呢度 eval「最終 3–4 個 model」一次（SFT / ep2 / ep4 / 最終 arm），之後唔准再揀。

## 2. 【致命】DSG 升 = 自己評自己 + p=.06
- DeepSeek 揀 bonA pairs，又係 DeepSeek 打 DSG 分 → bonA 學嘅可能係「DeepSeek 鍾意嘅樣」，唔係 caption fidelity。
- p=.06 未顯著；CLIP 冇見到分別；同一 arm 換 subset 由 .837 → .826，format 換咗之後 ep2/ep4 數字又郁（.763/.722 → .782/.754）→ judge noise 未量過。
- 反方證據（公道）：noE×2 都係用 DeepSeek-filtered pairs，但 DSG ≈ ep2 → 唔係純粹 self-preference。但 ×2 本身壞咗（66 粒），唔夠做 control。
- **Fix（0 GPU，今日做）**：(a) 第二個唔同家族嘅 VLM（Qwen-VL / Gemini / Claude）評同一批 render；(b) 同一 judge 同一批圖評兩次量 noise；(c) Ivan 盲標 60 對 bonA vs ep2（隨機左右），~30 分鐘。三樣都冇改善 → poster 唔講「fidelity 恢復」。

## 3. 【高】方案答錯問題：poster 主 claim 最弱嗰環冇人補
- 主 claim = prefix DPO 蒸餾 rollback，Stable@1 .137 → .618。Reviewer 第一句會問：「一個 seed？epoch 喺 test 揀？」A/C/D/E 全部係新 method，每個又係 single seed、同一 131 → 製造更多 forking paths，唔係補洞。
- **Fix**：一部機用第二個 seed 重做 ep2→ep4 prefix DPO（同 data、同 steps）+ eval。≈ 2.5 box-h。呢個比任何新 arm 都值錢。

## 4. 【高】ep4 嘅 Stable 可能部分嚟自「砌實心盒」
- ep4 fill .361 > GT .320、solid-box 9.2%、DSG 跌。Reviewer：「stability via degeneracy」。
- tol0 vs tol1e-6 可以差 10pp（sftsup .542 vs .649）→ metric fragile。
- **Fix**：報 Stable@1 排除 degenerate（solid-box / fill > GT+x）版本；兩個 tol 都報；加 floating rate 呢類連續指標；poster 放失敗例子。

## 5. 【高】A（刪 floating）會教「刪嘢 / 砌少啲」
- chosen 係 rejected 嘅 subsequence → chosen 永遠短啲。bonA 已經證明 model 最易學 length / small-brick shortcut（L pairs held acc 1.00；noE×2 跌到 66 粒、Stable .237）。
- 低 edit distance pair 係 DPO 已知 failure：chosen likelihood 一齊跌（Smaug/DPOP，Pal et al. 2024；likelihood displacement，Razin et al. 2024）。
- 被刪嗰幾粒多數係 tabletop / seat 嘅 overhang → chosen = 「穩陣但穿窿嘅檯」→ 教 model 唔好砌 overhang → fidelity 跌，正正同你想救 DSG 相反。
- Token level 唔太 OOD（係 model 自己嘅 subsequence），但 structure level OOD（真實 table 唔會缺角）。
- 正確 repair 係「加支撐」或者「喺第一粒 floating 換另一粒」——後者其實就係現有 prefix DPO pair。A 嘅 novelty 細。
- **Fix**：(a) 加 length-matched control：刪同樣數量嘅隨機 brick（仍然 stable）做 chosen；A 同 control 一樣好 → 係 length shortcut；(b) loss 加 chosen NLL（RPO/DPOP）；(c) 先睇 caption-disjoint held-out pair acc，<70% 就唔好使 1.5h eval；(d) 監察 bricks/build、height、overhang 數。

## 6. 【中】C（ep4 + bonA pairs）≈ ep4 + shortcut
- Diagnosis：bonA pairs 喺 held-out 只教到「細磚少、矮、短」，flagged brick 冇被針對。放落 ep4 → 預期 ep4 更 blocky，Stable 可能升但係假升。
- 唔係「平均兩個 model」，但效果可能相近 → 需要對照。
- **Fix**：加 0-train baseline：task arithmetic merge（ep2 + Δ(ep2→ep4) + Δ(ep2→bonA)），如果係 LoRA 幾乎免費。C ≈ merge → C 冇額外貢獻。再加「ep4 + 同 steps 隨機 label pairs」控制 churn。DSG 要用第二 judge 評。

## 7. 【中】D / E 時間同結構都唔掂
- 成本估算兩個 thread 唔一致（8 h/$20 vs 5.5 h/$13）；from-scratch pair yield 未量過。
- 由空 prefix sample = whole-build pair，chosen/rejected Jaccard ≈ 0 → 正正係 diagnosis 話失敗嘅 credit-dilution 結構。多 context 解決 memorization，唔解決 credit。
- E 依賴 D 成功；Tue 夜 train、Wed eval、Thu 再一 round = 零 slack。Sampler 用 bonA（Stable 冇升）→ round 2 會疊加 shortcut；DeepSeek 揀 pair + 評分 → self-judge loop 放大。
- Budget：$270 total，Controller 估 ~$86 已用；兩部機一路開到 Thu 估 > cap。
- **Fix**：唔做 E。D 最多做 50-caption pilot（1 box-h）量 yield，而且只用嚟出 A-type local pair，唔出 whole-build pair。

## 8. 【中】Held-out pair acc ~60% 冇人當 gate
- 所有 arm 都 ~60%，即係 DPO 冇學到可泛化嘅 preference。新 arm 冇一個直接證明會解決。
- **Fix**：每個新 arm train 完先計 caption-disjoint held-out pair acc（幾分鐘），過 gate 先 eval。

## 9. 【低】Poster audience 會問
- 「點解唔直接 inference 用 rollback？」→ 要有 rollback 次數 / latency 對比，先講得出 rollback-free 嘅價值。
- 同 BrickDPO（F25）、Rollback-Free 2605.06947、BrickAnything 嘅分別 → 要 cite，drop 「first」。

## 如果我得 3 日，會咁做
- **Tue（今日）**
  - 0 GPU：second-judge DSG + judge noise + Ivan 盲標 60 對 → 決定 poster 有冇 fidelity story。
  - East：ep4 seed-2 replicate。
  - West：整 fresh test set（≥150），eval SFT / ep2 / ep4。
- **Wed**
  - 最多一個新 method arm：A + length-matched control + chosen-NLL，先過 held-out pair acc gate。C 只做 merge baseline（eval-only）。
  - 開始寫 poster（唔好等 Fri）。
- **Thu**
  - 中午後唔再 train。只喺 fresh test eval 最終 3–4 個 model 一次，freeze。
- 唔做：D-full、E、B（layer-cut）。全部寫 future work。
