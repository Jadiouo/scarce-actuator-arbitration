# RT2 實作說明（2026-12-24）

依據 `docs/direction2/design/rt2.md`（第 3 版），並照 `review-20261224-rt2-code.md` 改過（M1–M5 與建議）。只做了寫程式與本機 CPU 測試：沒有跑 GPU、沒有連遠端、沒有開正式實驗、沒有 commit。

## 檔案
| 檔案 | 內容 |
|---|---|
| `scripts/rt2.py` | 主程式：各階段、seed 守門、評估快取、鏈與續跑、manifest、凍結、測試、smoke |
| `scripts/rt2_lib.py` | 起始池、曲線網路、S 的格點濾波器、客製模擬迴圈、所有判定與選取的純函式 |
| `scripts/report_rt2.py` | 從 raw 重算並比對，不 import `rt2.py`／`rt2_lib.py` |
| `scripts/rt2_launch.sh` | 實驗機啟動器：先跑 CPU 測試、讓出 GPU、exit 75 自動續跑、tmux |
| `tests/direction2/test_rt2.py` | 69 個測試 |

沒有修改任何既有檔案。

## 開跑步驟（協調者）
1. 把設計文件的狀態行改掉。現在寫「草案，未凍結」，正式 freeze 會因此拒絕。中斷處理（下面的 ledger-reset）與修訂機制也要在凍結前寫進設計文件。
2. commit：上面 5 個檔案、設計文件、`results/direction2_rt2/explore/`（3 個 json 與 `scan.py`）、`results/d2_handwritten_gap_check.json`。後面這些目前未追蹤，但起始池要用。
3. 實驗機先做 GPU 演練（下一節），通過才往下。
4. `bash scripts/rt2_launch.sh bg all`。沒有 manifest 時會跑 smoke 與 freeze，然後停下。
5. 看 `smoke.json`（passed、兩項逐位元檢查、`projected_hours` 的「不含延長」與「全部延長」），commit `smoke.json`、`manifest.json`、`seed_audit.json`。
6. 再 `bg all`：跑到 final 為止（`status` 看進度）。
7. `select_freeze`，commit `selection_frozen.json` 與 `freeze_record.json`。
8. `bg test`，再 `report`（不一致時回傳 1）。

## GPU 演練（凍結前，在實驗機）
```bash
rm -rf .scratch/rt2/dry
bash scripts/rt2_launch.sh all --dry --device cuda
bash scripts/rt2_launch.sh select_freeze --dry
bash scripts/rt2_launch.sh test --dry --device cuda
bash scripts/rt2_launch.sh report --dry          # 要看到 0 mismatches
```
用舊 TRAIN seeds、極小預算、池的子集，輸出在 `.scratch/rt2/dry/`，log 在 `.scratch/rt2/runlogs/`，不碰任何 RT2 seed 區塊，也不用 commit。`test` 一定要帶 `--device cuda`，否則會在 CPU 上跑。`--dry --device cuda` 的參數接線只用測試確認過，沒有在 GPU 上跑過。演練的 T 很小，看不出正式實際形狀的顯存；正式的 `test` 會先自己預演（下面）。

## 啟動器的無人看管行為
- 可續跑模式（`all` 與各訓練、評分階段）：他人佔 GPU 時每 5 分鐘再查一次，不放棄，每次寫 log；exit 75 後續跑；其他非 0 結束最多重試 4 次、間隔 60 秒。
- `smoke`、`freeze`、`test` 不等、不重試。
- 要停下無人看管的工作，停啟動器本身（`tmux kill-session -t rt2_<模式>`），只殺 python 會被重試。

## TEST 預演與 ledger-reset
`test` 在寫一次性標記與 ledger 之前，把每個還沒完成的 TEST 項（同一批策略、設定、T，含 T=200000）用 RT2_DS 的 1024 seeds 跑一次，只在 `test_rehearsal.json` 記通過與秒數。

TEST 或 CG 的某一項「started 但沒有 raw」（跑到一半當掉）時，要使用者授權才能重設：
```bash
bash scripts/rt2_launch.sh status                 # 抄該項的 started_unix
bash scripts/rt2_launch.sh ledger-reset --folder test --item <項目名> --reason "<原因>" \
    --confirm-started-unix <值> --user-authorized   # CG 用 --folder cg，項目名是設定標籤
```
照 `ea2.ledger_reset`：有 raw（或 raw 曾進 git）不能重設、每項只能一次、舊紀錄留在 `ledger_aborted.json`。正式模式下要先 commit `ledger_aborted.json`，同一 contract 才能重跑。

## 凍結後修碼：`amendments.json`
放在輸出目錄（正式是 `results/direction2_rt2/amendments.json`），必須已 commit。內容是一個陣列：
```json
[{"file": "scripts/rt2.py", "old_sha256": "<manifest 或上一筆的值>", "new_sha256": "<sha256sum 新檔>",
  "reason": "程式與設計不符：...", "date": "2026-12-25"}]
```
只能登記 manifest 的 `code_sha256` 裡的檔案；設計、輸入資料、模擬器不能修訂。同一檔多次修改要接成一條鏈。未登記、接不起來、缺欄位或未 commit 都拒絕。`result.json` 與 `report.json` 會列出修訂清單。

注意：修訂不會讓舊程式產生的 `evals/`、`chains/`、`stages/` 失效。修的東西若影響數值，要人工決定刪哪些輸出重跑，並揭露。

## 輸出（`results/direction2_rt2/`）
`manifest.json`、`stages/<階段>.json`（含 checksum）、`chains/*.json`（每代存檔）、`evals/<鍵>/*.json`（liar 逐 seed 得利 raw）、`cg/`、`test/`（各有 ledger）、`result.json`、`report.json`、`groups.png`、`progress.log`。

階段順序：boundary、score1、short、rescore、controls、long、full、bcurve、cdirect、cstop、cfeas、final。

## 幾個實作要點
- 凡是呼叫模擬器都先過 `guard`：用途與 seed 區塊不符就拋錯；TEST 只在驗過已 commit 的凍結檔後解鎖。另在 git common dir 放一次性標記 `rt2-test-started`。
- 只有 AdapterPolicy（手寫與 z 平移，共 38 個）走 eager，其餘走 CUDA graph。同寬度、同觀測版本才同批。
- 正式執行寫死 1 lane（同機同版 torch 的 3 lane 在 E-A1 失敗過）；smoke 不再試 3 lane。程式仍支援多 lane，CPU 上 1、3 lane 與中斷續跑逐位元相同。
- manifest 與 smoke 用 `ea2.environment()`，不記主機名；seed audit 只記掃描檔案的內容雜湊（原本以路徑當鍵，有個結果檔的檔名帶主機名）。
- smoke 記 `passed` 與程式雜湊；任一逐位元檢查失敗、或之後改過程式，freeze 都拒絕。
- 邊界的 h 是「二分找到的邊界」（h 可行而 h−0.1 不可行）。可行性若非單調不一定是全域最低；`boundary.json` 有註明，report 對「探測過、更低且可行」的點標旗標，不改選取。
- 「直接看得到 S」的版本同時看得到 `audited_last`（模擬器 announced 觀測本來就有），CG 停止規則量的是兩者合起來的價值；`cdirect`、`cstop` 的輸出有註明。
- H 設定若就是 C*：配對差為 0、`h_equals_cstar=true`，report 寫明「漏掉的謊幫助了調參」不能寫。
- C 可行版：S 的分布放在 0 到 h 的 129 個格點，質點移動用線性內插。和 1025 格比較，S/h 特徵差 < .002（實測 h=4 到 40）；和 20 萬條蒙地卡羅比較 E[S] 差 < .02（257 格）；和模擬器真值比較無系統偏差。
- 結算時序：上一輪得標在本輪結算，殘差用本輪 u 與上一輪回報；停權中不更新；`since_rounds==0` 時歸零。

## 設計有歧義處與我的處理
1. 原設定的短鏈何時做：設計把它列在 8 個適應設定裡，沒寫順序。放在 `short` 階段、選 C\* 之前，它的說謊者也進池。
2. B、C「預算同短鏈」是否含飽和延長：含（訓練較多，偏保守）。
3. 完整鏈 σ0：誠實起點，取 .3。
4. 「該設定得利最高的曲線」：當時池中所有 55 參數曲線裡，在 RT2_AS 上該設定最高者。
5. 「最強的 55 參數學習策略」：池中學出來的 55 參數網路；不含掃描曲線與手寫。
6. 入池：每一條鏈的最佳 checkpoint 都入池（B 三條全入，不只選中的那條）；直接看 S 的版本不入。
7. 「拿掉高急迫度少報」：u>0.5 且 d<0 時改成 0。
8. CG 的「最強說謊者」：B 入池後、C 可行版之前的池，在 RT2_AS 上最高者。
9. 前 5 名的提醒：C\* 與原設定兩邊都算。
10. (κ,h,L) 完全相同的設定合併，重用鏈與 TEST 項目。
11. 正式 `all` 在 freeze 後也停一次，因為各階段要求 manifest 已 commit。

## 沒驗證到的與已知限制
- **GPU 路徑完全沒跑過**：CUDA graph 擷取（尤其 `BeliefBuilder`、`AblateBank`）、環境比對、讓卡。CPU 上只驗了 graph 的模擬模式（不擷取）。smoke 會在 freeze 前比對 5 類策略的 graph==eager；失敗就停下回報。
- 時數沒有量過。設計的 70–76 小時未驗證；`smoke.json` 的預估含驗證、分「不含延長／全部延長」，評分部分只是粗估。手寫策略走 eager，可能偏慢。
- CG 或 TEST 的某一項跑到一半當掉（OOM、被砍），ledger 停在 started，需要人查後用 ledger-reset。時限與讓卡的停止只發生在項目之間。
- 「稽核亂數改變、停權事件不變」只在沒有任何停權的情況下比對，另加一個測試確認濾波器不讀 S 與 `audited_last`。
- dry run 用舊 TRAIN split 的 seeds、極小預算、池的子集；裡面的數字沒有任何意義。它沒有觸發 rescore 追加組（由合成資料的單元測試涵蓋）；飽和延長觸發一次（長局鏈），CG 停止規則的兩個分支各走到一次。
- 邊界二分假設可行性對 h 單調（設計本身的假設）。
- 測試與程式是同一個作者寫的。獨立審查看的是修改前的版本，這一輪修改還沒複審。
- 啟動器只用假的 `nvidia-smi` 與假直譯器測過；沒有測 `bg`（tmux）。

## 本機重跑
```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 python3 -m pytest tests/direction2/test_rt2.py -q -p no:cacheprovider --basetemp=.scratch/rt2/pytest
python3 scripts/rt2.py all --dry && python3 scripts/rt2.py select_freeze --dry && python3 scripts/rt2.py test --dry && python3 scripts/rt2.py report --dry
```
69 個測試；這一輪修改後本機只跑了新增與受影響的部分（負載很高），整套留到實驗機跑。dry run 約 3 分鐘以上。dry run 輸出在 `.scratch/rt2/dry/`，重跑前要先刪掉該目錄。
