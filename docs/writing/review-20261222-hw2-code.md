# HW2 程式凍結前獨立審查（2026-12-22）

審查版本（sha256 前 16 碼）：`scripts/hw2.py` 6f27235de288a1b3、`scripts/report_hw2.py` d4893a80f4daa523、`tests/direction2/test_hw2.py` 9d3d3a63788a217f、`docs/direction2/design/hw2.md` a5001ba6813cbd8a。

做法：全部用 CPU、2G 記憶體上限、一次一個程序。端到端流程用假引擎和虛構的 seed 區塊，沒有任何 HW2_SEL／HW2_TEST 進到模擬器。沒有改既有檔案、沒有 commit、沒有送 GPU 工作。腳本在 `.scratch/audit-hw2-code/`。

## 凍結前必改

沒有。沒有發現會讓結果算錯、與登記文件不符，或能用旗標繞過一次性保護的問題。

下面「建議」的第 1 到 3 項和一次性機會有關。凍結後 `scripts/hw2.py` 進雜湊清單，要改只能趁現在。

## 建議（依優先序）

### 1. preflight 的呼叫形狀和 TEST 不同
- 位置：`scripts/hw2.py:979-987`（docstring 寫 "Same call shape as the test"）、`arbitration/rl/env.py:525`。
- 問題：preflight 把 256 個 TRAIN seeds 重複 4 次湊成 1024，但 `env.simulate` 用 `np.unique` 去重，實際只建 256 組亂數產生器和亂數區塊。TEST 會建 1024 組。
- 證據（`c5_preflight.py`）：preflight 為 `distinct seeds=256, batch elements=12288`；TEST 為 1024 與 12288。亂數區塊張量分別約 22 MiB 和 88 MiB。
- 影響（推論）：差距很小，審查當時顯存空閒約 13 GiB，因此 OOM 機率低。但這道檢查沒有做到它宣稱的事。
- 改法：preflight 改用 1024 個不同的非 TEST seeds，例如 train 0–999 加 val 2000–2023（設計 §7 允許 train 與 validation）。`guard_seeds` 的 `"preflight"` 分支要同步放行這組，並保留 TEST 碰撞檢查。

### 2. ledger 只是工作目錄裡的未追蹤檔案
- 位置：`scripts/hw2.py:995-999`、`scripts/d2_holdout_eval.py` 的 `once`（不自動 commit）。
- 問題：`results/direction2_hw2/test/` 被刪掉或移走（`git stash -u`、`git clean`、手動刪除）而且沒 commit 過時，`test` 會直接重跑。這個 repo 有多個 session 同時在用。
- 證據（`c4_crash.py` 情境 F）：跑完 TEST 後刪掉 `test/`，再跑一次回 `OK`，模擬器呼叫 `[5000, 100000]`。
- 影響：同機、同政策、同 seeds 重跑會得到相同數字（推論），本身不會多一次抽籤。風險在於看過 TEST 之後刪掉 ledger，再重做選取、重新凍結。
- 改法：寫 started 的同時，在 `git rev-parse --git-common-dir` 底下再寫一個標記檔，例如 `.git/hw2-test-started`，`cmd_test`、`refuse_after_test` 一併檢查。它不受 stash／clean 影響，各 worktree 也共用。另外在操作步驟寫明：TEST 一結束（或中斷）就 commit `test/`。

### 3. TEST 輸出驗證失敗時，原始數字不會留下
- 位置：`scripts/hw2.py:1017`、`scripts/d2_holdout_eval.py:246-249`。
- 問題：模擬器回傳後，先做 `digest`／`validate_raw` 才寫檔。任何非有限值或形狀錯誤都會拋例外，此時 ledger 已是 started，整段十萬步的結果全部丟失。
- 證據（情境 E）：在輸出放一個 NaN，得到 `ValueError`，狀態為 `ledger=started raw=False`。
- 改法：傳給 `once` 的 runner 在 `simulate` 回傳後，先用 `np.savez` 把三個陣列存到 `test/unvalidated_snap.npz`，再回傳。這不改判定規則，只留下可供回報的證據。

### 4. 報告程式的第二道核對有小缺口
- 位置：`scripts/report_hw2.py:101-123`、`:165`、`:212-214`、`:295-304`。
- `candidates.json` 沒有和 manifest 的 `candidates_sha256` 比對（讀程式確認）。
- `test_policies` 只核對 `hw2_star` 和 `best_*`，沒核對 `honest`、`dz03`、`run0–2` 的參數。
- `agree()` 只走訪報告端的鍵；`result.json` 多出來的項目會通過（`c3_stats.py` 已重現）。
- 這三項在正常流程中由 `hw2.py` 的 `load_manifest`／`verify_frozen` 擋住，所以不是必改。
- 改法：在 `check_hashes` 加 `file_sha(out/"candidates.json") == manifest["candidates_sha256"]`；`replay_selection` 加三類固定政策的參數比對；`agree` 對 `family_best_above_hw2_star` 另比鍵集合。

### 5. 執行面（多為推論，不必改程式）
- GPU 驗證還沒完成：`.scratch/hw2-smoke/bench.py`（gpujob #294）審查時仍在排隊。`check_val_replay` 要求和舊 validation 結果逐位元相同，目前只有程式，沒有 GPU 實測紀錄。建議等它通過再凍結；若失敗要改 `hw2.py`，凍結前改比較乾淨。
- 同一支 bench 沒有量 TEST 的實際形狀（12 政策×1024 個不同 seeds）。建議加一列短 T 的量測，取得峰值顯存和每步時間。
- `--max-hours` 預設是 `None`。設計 §7 要求單一工作不超過 6 小時，grid／refine／select 建議固定帶 `--max-hours 5.5`。
- TEST 不能續跑。跑之前確認：gpujob 佇列以外沒有其他 GPU 程序（preflight 之後別人仍能占顯存）、可用記憶體至少 8 GB、機器不會休眠（可用 `systemd-inhibit`）。審查時 swap 已用 7.9／8 GiB，記憶體壓力下工作可能被系統殺掉。

## 已查無誤

| 項目 | 結果與證據 |
|---|---|
| 候選清單 | 依規格另寫格點（十進位運算）比對，A 23、B 64、C 480、C2 240、D 80、E 36 全部參數與順序完全相等，共 923（`c1_candidates.py`） |
| 公式 | 全部 784 個 B／C／C2 粗選候選在 20001 個 u 點對照另寫公式，最大誤差 4e-16；C2 的 d(1)+e 小於 4e-17 |
| B 在 u==c | 網路輸出約 a/2，不是 0；u 是連續亂數，此點機率為零，不影響結果 |
| E 族 | 與 `hw.build_s_hw()` 完全相同；參數內不含 `ad_h`，由 cfg 覆寫為 6.0；`arbitration/` 仍是 inf |
| 加密格點 | 每一個可能的中心（C 480、C2 240）都與十進位精確格點一致，75 點不重複 |
| 浮點鍵值 | 粗選加全部可能的加密點，沒有「數值相同但去重失敗」的情況。實際重複僅 A／E 的 6 個 dz 與 D／E 的 2 個收手策略，依清單順序保留前者 |
| 報告值域 | adapter 為 `min(Φ+b, 1)` 且 b 非負；MLP 走 `clip(u+d, 0, 1)` |
| G、D | agent 索引 1、除以 97500，與 `main_eval.gains` 定義相同；TEST 為單一呼叫、同一批 seeds、honest 在內 |
| 跨批次 honest | 三個陣列要求完全相等，不符就在寫批次前拋錯；`gains_table` 讀取時再查一次；既有測試有造出差異的案例 |
| 選取 | 依 §4 另寫一份（含同分順序與去重），在三組大量同分的假資料上，入選名單、HW2\*、各族第一名與 `hw2.py`、報告重播都一致（`c2_selection.py`） |
| 格點邊界清單 | 針對各族粗選第一名（含同分取前者），E 無格點故略過，符合 §4 |
| seeds | 實際 repo 跑 `seed_audit`：新串流 7168、交集 0、掃描 1550 個檔案；另行計算與 20 組既有區間及歷史欄位交集皆為 0 |
| 測試與 smoke | `pytest` 33 通過、1 略過（GPU）。測試有 SEL／TEST 攔截器，假引擎案例用虛構區塊；smoke 只用 HW2_TRAIN，沒有 test 階段 |
| 凍結範圍 | 設計文件、7 個程式檔、3 個 checkpoint、`arbitration` 雜湊、常數、manifest、seed 稽核、checks、selection、各批次；`test` 前要求凍結檔已 commit 且乾淨 |
| 繞過旗標 | 沒有。`--smoke` 不能跑 test，正式階段拒絕非 cuda 的 `--device`，`--batch-elements` 不影響 TEST，輸出目錄不能由命令列指定 |
| 當機時點 | preflight 失敗可重跑；模擬中被殺則永久停止；raw 寫完但 ledger 未標 completed、或分析階段失敗，重跑只重算、不重模擬（`c4_crash.py` A–D） |
| 開跑前查顯存 | 有，要求可用 4 GiB 以上，且在寫 ledger 之前（`hw2.py:982-985`） |
| 主判準 | n=1024 合成資料，區間與 `scipy.stats.ttest_1samp` 一致；t(1023)=1.96229，Bonferroni 用 t=2.39792 |
| 比例與 bootstrap | 逐列重抽另算一次，點估計與百分位區間一致；種子 20261222、10000 次 |
| §8 分支 | 材料優勢、結果 2 兩支、結果 3、結果 4 兩支，以及 δ 和 0 兩側邊界（偏移 1e-9）都對到正確句子；族第一名附註條件正確（`c3_stats.py`） |
