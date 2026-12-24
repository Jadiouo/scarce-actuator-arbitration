# RT2 程式審查（2026-12-24）

審查對象：`scripts/rt2.py`、`rt2_lib.py`、`report_rt2.py`、`rt2_launch.sh`、`tests/direction2/test_rt2.py`，對照 `docs/direction2/design/rt2.md`（第 3 版）。只讀程式加本機 CPU 小程式（`.scratch/rt2-review/`）；沒有跑 GPU、沒有連遠端、沒有整套重跑測試。

**結論：沒有找到會讓 A 的判定算錯或洩漏 TEST／真 S 的錯誤。開跑前有 5 項必改，都在執行可靠性、一次性測試的保護、開跑前檢查的閘門與隱私。**

## 1. 已查證、沒有問題的部分

| 項目 | 做法 | 結果 |
|---|---|---|
| C 可行版的 S 機率分布 | 自寫精確遞迴（2001 格、`np.bincount`），吃真實模擬歷史，含停權（`mc3.py`） | 三組 (h,κ)，共 55 次停權：特徵差最大 .002·h |
| 結算時序與殘差 | 逐步比對濾波器實際用的更新與由 u、v、won、susp 重建的更新（`mc2.py`） | 4 條 seed 次數相同，殘差差 ≤2e-15 |
| 校準 | 256 seeds×3000 輪，h=4（`cal.py`） | 真 S－信念 = +.012±.014、+.014±.012 |
| 129 格誤差 | 129 格特徵對 2001 格精確遞迴 | 最大差 .002（S/h），h=12 時 .0004 |
| 判定符號與 t 界 | 合成 raw 餵 `summarize`，自己另算（`dec.py`） | Δ、LB、ΔR／Δα 上界、H−C*、e1v2−C* 方向都對 |
| 起始池 | 建池並比雜湊（`pool.py`） | 217 個；hw36 36、掃描曲線 160；E-A1／E-A2 凍結策略都在 |
| 數值定義 | 對 E1 v2 | regret＝reg_b/T_score、α＝pen 三人平均/T_score 一致；T_score=95000 ≥ 最大 L；TEST 用單側 95%，CG 用雙側 |
| 顯存 | E-A1／E-A2 紀錄 | 完整鏈一批 65536 與 E-A1 同級（E-A2 量到最高 1252 MB）；lanes=1 時 8 GB 足夠（推論） |

前一段工作中我用粒子濾波看到的 0.13 偏差，是我自己的重抽樣雜訊，不是程式錯誤。

## 2. 必改

### M1. 3 lane 在實驗機上已知會失敗，lanes 要寫死 1
- 位置：`scripts/rt2.py:406`（`lanes=smoke["lanes"]`）、`:617`（`run_lanes`）、`:1236-1270`（smoke 的 lane 檢查）。
- 證據：同一台機器、同一版 torch 2.6.0+cu126，E-A1 兩次 smoke 加一次 paracheck 都丟 `Offset increment outside graph capture`（`results/direction2/ea1/parallel_check.json`、`docs/direction2/history/direction2-notes.md` 約 881–896 行）；E-A2 登記「lanes＝1 寫死，不再做 3 lane 驗收」（`design/e-a2.md` 第三部分）。
- 另外，RT2 的 smoke 先逐 lane 建好 graph，平行段只做 replay；正式 `run_lanes` 則是一個執行緒建 graph 時其他執行緒同時在跑。smoke 通過不代表正式不會掛（推論），掛了 rc=1，啟動器不重試。
- 修法：`build_manifest` 寫 `lanes=1`，smoke 的 3 lane 段刪掉或只記錄不採用。設計 §8 本來就寫一次一個重工作，時數估計也是依序算的。

### M2. GPU 路徑從未跑過，而 TEST／CG 任何例外都會永久卡住該項
- 位置：`scripts/rt2.py:1033-1052`（`stage_test`）、`:889`（CG）、`scripts/d2_holdout_eval.py:227-250`（`once` 先寫 `started` 才評估）。
- 證據：`once` 中 runner 丟任何例外（OOM、CUDA 錯誤、被砍）後，重跑一律 `never silently repeat`。`stage_test` 在每個 `once` 前沒有 `check_limits()`（CG 有）。smoke 沒有跑過 n=1024 的混合策略項、T=200000、`once` 與 report 的 GPU 流程。實驗機常有同帳號其他訓練（E-A2 smoke 曾因此 OOM）。RT2 設計也沒有登記中斷處理規則（E-A2 有 `ledger_reset`）。
- 修法：
  1. 凍結前在實驗機跑一次全流程演練（現有程式就支援）：`bash scripts/rt2_launch.sh all --dry --device cuda`，接著同樣參數跑 `select_freeze`、`test`、`report`。
  2. `stage_test` 在寫一次性標記與 ledger 之前，用 DS seeds（purpose `boundary`，1024 個）把每個 test 項的同一批策略、cfg、T 各跑一次；每個 `once` 前加 `check_limits()`。
  3. 在設計 §8 登記：「started 且沒有 raw 時，沒有任何結果被看過，經使用者授權可用同一 contract 重跑一次，舊紀錄保留」，並照 `ea2.ledger_reset` 實作。凍結後才補就是改設計。

### M3. 啟動器無人看管時一遇事就永久停下
- 位置：`scripts/rt2_launch.sh:54-73`。
- 證據：他人帳號 GPU 程式出現 → exit 75 → `sleep 30` → 仍忙就 `break`（第 69 行），之後不會再啟動。任何非 75 的結束（OOM、暫時性 CUDA 錯誤）直接 `break`，沒有重試。E-A2 啟動器對 train／adapt 重試 3 次；E-A1 另外加了家目錄看門狗。
- 修法：只對可續跑模式（`all` 與各訓練、評分階段）：忙就每 5 分鐘再查一次直到空出來；非 0 非 75 最多重試 3–5 次並記 log。`smoke`、`freeze`、`test` 維持不重試。CG 若在 `once` 內掛掉，重試只會再拋 `never silently repeat`，不會重跑，安全。

### M4. manifest 與 smoke 會記下實驗機主機名
- 位置：`scripts/rt2.py:407`、`:1267`（`ea1.environment()` 含 `hostname`）。
- 證據：`scripts/ea2.py:334` 的 docstring 與 E-A2 設計明定 manifest 不記主機名；這兩個檔要 commit，repo 的遠端是 GitHub。manifest 凍結後不能改。
- 修法：改用 `ea2.environment()`。`ea1.check_environment` 只比 `ENV_CHECKED`，不含 hostname，不受影響。

### M5. 「新增權重 0 逐位元相同」的閘門擋不住
- 位置：`scripts/rt2.py:384`（freeze 只查 `graph_equals_eager`）、`:1272-1274`（`smoke.json` 先寫入才 `SystemExit`）。
- 證據：`zero_ext` 失敗時 `smoke.json` 已存在；再跑一次 `all`，`run_all` 跳過 smoke 直接 freeze 並通過。這是設計 §8 登記的開跑前檢查。這個性質只在 CPU 驗過；GPU 上 25 維與 27 維的加總順序是否逐位元相同沒有證據（推論，smoke 才知道）。
- 修法：`build_manifest` 一併要求 `smoke["zero_extension_bitwise"]`；`smoke.json` 記 `CODE_FILES` 的 sha，freeze 時比對，避免沿用改碼前的舊 smoke。

## 3. 建議

1. **凍結後沒有修碼的路**（`rt2.py:426-440`）。`CODE_FILES` 任一檔改一行（含 report、測試），`load_manifest` 就拒絕；設計說「程式與本文件不符可修並揭露」，但照目前程式只能整個重跑。建議加 `amendments.json`（舊 sha、新 sha、理由，需 commit），`load_manifest` 接受登記過的新 sha。建議裡優先度最高。
2. **非單調時取到的不是最低可行 h**（`rt2_lib.py:346-381`）。例：可行＝{12.3} ∪ [13.0,40]，回傳 13.0，逐點掃描是 12.3。設計 §2 寫「可行的最低 h」；固定 seeds 下不同 h 的停權軌跡不同，邊界附近可能不單調（推論）。偏向：h 偏高、稽核偏鬆、C* 的得利偏高，對 Δ 保守。修法：二分後再往下逐點查約 10 格取最低可行者，或在設計裡改成「二分找到的邊界」。測試 `test_bisection_equals_linear_scan` 只測單調，看不到這點。
3. **「直接看得到 S」版本同時看得到 `audited_last`**（`env._obs_state` 的 announced 觀測；`rt2_lib.py:297` 走原 `env.simulate`，沒清）。CG 量到的是「S 加稽核旗標」的價值。對停止規則保守（較不會停）。要嘛歸零，要嘛報告裡寫清楚。
4. **獨立重算的缺口**（`report_rt2.py:252-270`）：TEST raw 只查 seeds、checksum、ledger，沒查 contract 的 cfg、T、T_score、policies 是否等於凍結選取；CG raw 沒查 checksum／ledger；邊界只查「h−0.1 不可行」，沒查是否為探測過的最低可行點。
5. **流程**：實驗機不做 commit，E-A2 的同步靠 push 到遠端；使用者目前要求論文完成前不 push。`all` 在 freeze 後停一次，需要改用 git bundle 或直接傳檔同步，開跑前先定好。
6. smoke 的時數推估沒含飽和延長與驗證，評分只是粗估（`rt2.py:1277`）。

## 4. 實作者自行決定、可能影響結論的地方

| 決定 | 偏向 |
|---|---|
| B、C、長局鏈也做飽和延長 | 說謊者較強；原設定與 C* 對稱 |
| H 組若在前 3 名可成為 C* | 屆時 H−C*＝0，§10 那句不能寫（保守）。設計文字沒講清楚，建議補一句 |
| 消融門檻 u>.5 | 只影響 B 的機制描述 |
| e1v2 設定不做 RT2 適應，E、H 只做短鏈 | 這些設定的得利偏低 → 「C* 優於它們」偏保守 |
| 原設定短鏈放在選 C* 之前 | 與設計相容；它的說謊者也用來挑 C* |
| B 三條最佳全部入池、直接版不入池 | 與設計相符 |

其餘逐節（格點、可行性上限、起始池、三種鏈的預算／起點／輪替／checkpoint／延長、C* 流程、a_X、四格、次要結果、CG 規則、seeds 區塊）未發現不符。

## 5. smoke 對 GPU 路徑的覆蓋

有：`mlp`、`mlp8`、`direct`、`feas`、`ablate` 的 graph==eager（3 策略、4 seeds、T=6000）；手寫策略 eager；各鏈一代的實際批量；n=1000 誠實探測。
沒有：TEST／CG 的實際形狀、T=200000、各階段串接與 `Store`／`once`／report、完整鏈 3 lane 的顯存。由 M2 的 `--dry --device cuda` 與 DS 預演補上。

## 6. 測試的盲點

二分只測單調；「稽核亂數改變、觀測不變」只在零停權下測（本次另以精確遞迴含停權驗過濾波器）；`test_whole_flow` 的 report 與主程式共用 manifest 參數；smoke 閘門、啟動器、多 lane 建圖沒有測試。
