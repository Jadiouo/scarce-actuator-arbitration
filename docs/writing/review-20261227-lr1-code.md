# LR1 程式審查（2026-12-27，凍結與開跑之前）

對象：`docs/direction2/design/lr1-draft.md`（第二版）、`scripts/lr1.py`、`scripts/report_lr1.py`、`tests/direction2/test_lr1.py`，及它們引用的凍結程式與 `results/direction2_rt2/`。

做了什麼（全部在 CPU；沒用 GPU、沒模擬 seeds 142000000–142001023、沒改既有檔案、沒 commit；暫存輸出都在 session 的暫存目錄）：

- `test_lr1.py`：16 passed，45 秒。本機專案裡沒有 `.venv`，用系統的 `python3`。
- 用 `--dry` 指令列走完 `freeze → preflight → rehearse → run → report`：通過，report 559 項、0 不符。
- 合成資料（n=1,024）上另寫一套 numpy 依設計 §4 重算，和 `summarize` 比 76 項，0 不符；`report_lr1` 對同一份比 496 項，0 不符。
- 用假模擬器（不抽任何 seed；一次性標記改指到暫存目錄）走正式模式的 `run`：第二項中途當掉、重跑被擋、`ledger-reset`、重跑完成、report 550 項 0 不符。原始值合計約 20.4 MB，峰值記憶體約 0.9 GB。
- 另用同樣手法重現下面的必改 1，並試過修法。

## 總評

統計、策略、設定、seeds 防護都對得上，設計審查的意見都落實了。有一個一定要改的地方：**`run` 一開始就碰到別人在用 GPU，之後就再也跑不起來。** 改動只有一行，要在凍結前做。

## 必改（1 條）

### 必改 1：一次性標記寫得太早，第一次讓出 GPU 就永久卡住

**位置：** `scripts/lr1.py:578`（`one_shot_marker(m)`）、`:590`（`check_yield()`）、`:540-555`。

**經過：**

1. `run` 先寫下 `.git/lr1-test-started`。
2. 之後建後端，進迴圈，第一件事是 `check_yield()`。這時 `test/ledger.json` 還不存在。
3. 別的帳號正在用 GPU，程式以 75 結束。
4. 依設計「同一指令重跑即可」再跑一次，得到 `ValueError: the test ledger is gone although TEST was started: investigate, never silently repeat`。

**重現結果（正式模式、假模擬器）：**

```
1st run: exit 75 | marker True | ledger False
2nd run: ValueError the test ledger is gone although TEST was started: ...
```

同樣的情況也會發生在建 CUDA 後端失敗，或在那幾秒內中斷（Ctrl-C、SSH 斷線）。`ledger-reset` 救不了，因為紀錄簿是空的；只能手動刪標記，或改凍結後的程式。這時一個 TEST seed 都還沒用到。`rt2.py` 的 `stage_test` 有同樣的順序，只是當時沒踩到。

**修法：** 把 `one_shot_marker(m)` 從 `:578` 移到迴圈裡，緊貼在開紀錄簿之前。紀錄簿建立後它重複呼叫會直接通過。

```python
            check_yield()
            one_shot_marker(m)
            raws[name] = ledger_once(out_dir() / "test", name, con, runner)
```

改完後實測：讓出時標記和紀錄簿都不存在，重跑能走到模擬器；完整跑完後刪掉紀錄簿再跑，仍然被擋下。

**同時補一個測試**（現有測試碰不到：dry 模式下 `one_shot_marker` 直接返回，正式模式的測試停在「未 commit」）：正式模式，把 `rt2.git(... --git-common-dir)` 導到暫存目錄，讓 `check_yield` 丟 75，斷言標記檔不存在。

## 建議改（凍結前一起改比較划算，凍結後只能走 amendments）

1. **消融版的加速圖檢查實際只比了 1,000 步。** `lr1.py:488` 傳 `T_check=6000`，記分快照在 `T − 5000 = 1000`，而比對只看快照（`rt2_lib.py:274-283`）。亂數區塊每 1,024 步換一次，所以一次換區塊都沒比到。設計 §7.3 寫的是「T=6000」，讀者會以為比了 6,000 步。改成 `T_check=11000`（比到第 6,000 步），成本是幾十秒。`rt2.py` 的 smoke 有同樣寫法。
2. **重現檢查沒有驗到後悔值與停權。** 挑紀錄的規則（`lr1.py:259-276`）挑到的 8 筆都不含誠實策略，所以 `lr1.py:481-482` 的 `reg`／`alpha` 比對永遠不會執行（測試 `test_lr1.py:346` 也斷言了這點）。誠實代價 ΔR、Δα 用的正是這兩個量。每個設定加跑那一筆含 `reg` 的已存誠實紀錄（1 策略×256 seeds，約 1 分鐘）。
3. **預演順手比兩個項目的誠實值。** `run` 要到 `list__*` 做完才發現 core 與 list 的誠實值不同（`lr1.py:594-597`），那時 TEST 已用掉。預演做的是同樣批量的呼叫，在記憶體裡比一次不花時間。出現差異的機率很低（推論：誠實策略的動作恆為 0）。
4. **讓出後重跑會整段重來。** `rehearse`（`lr1.py:518-520`）不跳過已經 `ok` 的項目，第 4 項時讓出就要重跑前 3 項（約 1 小時）。`preflight` 一開始刪掉 `preflight.json`（`:457`），同樣從頭。至少讓 `rehearse` 跳過已通過的項目。
5. **預演可以縮短。** 記憶體不足與 CUDA 錯誤取決於批量，和步數關係小。把預演的 T 改成 6,000 左右，可省 0.6–2 GPU 小時的大部分；手寫呼叫的秒數按步數外推（推論）。代價是抓不到只在長時間執行才出現的問題，也要改設計 §6.2、§7.3。維持全長也可以，它和 RT2 的做法一致。
6. **報告程式的常數不是自己的。** `report_lr1.py:145-148、207-209、263` 的 T、exclude、bootstrap 次數與亂數種子、.002／.01 上限都讀自清單檔。主程式常數寫錯，它會一起算成「相符」。正式模式下直接寫死這些值再比對清單檔；順便用 RT2 `pool[]` 核對策略名稱（現在名稱只信清單檔）。
7. **`preflight.json`、`rehearsal.json` 只綁清單檔雜湊**（`lr1.py:502-508`）。凍結後若用 amendments 改了程式，舊的通過紀錄仍然有效。紀錄裡加上當時的程式雜湊。
8. **設計文字的小修：**
   - 第 18 行寫「`preflight`、`rehearse`、`run` 在兩次呼叫之間看到別的帳號就停」。`run` 只在項目之間檢查；清單項那次手寫呼叫可能近 1 小時，期間不會讓。
   - §6.2 手寫呼叫「約 47 分」是用中位數 739 秒換算。C\* 的同類紀錄是 1,000 秒、smoke 是 880 秒（36×256），按元素數換算約 59–63 分。正式量測上限約 2.2 小時（推論）。
   - §6.2「重現檢查約 0.5 小時」：挑到的 8 筆原始秒數合計約 37 分；§7.3「手寫每設定約 12 分」在 C\* 是約 17 分。
9. **檔名。** 凍結後檔名仍是 `lr1-draft.md`。要改名就得在凍結前連 `lr1.py:38` 一起改。

## 確認無誤

**設計審查的意見**

- 必改 1：§4.5 主表只有「清單取最大」一列例外；§4.3、§4.6、§5、§8 一致。
- 必改 2：§4.1 有清單最大值的點估計、區間、比例與同分規則；§5 改用凍結項的 t 區間。
- 必改 3：七項缺漏都補上了，舊的「新舊值明顯不同」那列已刪。
- 必改 4：傳 `graph=be.gs`；執行緒變數在載入 numpy 前設好；HW2\* 由參數重算雜湊；消融版命名分開。
- 建議 1–6 都落實。`dzcrit` 3 條加 `stealth` 4 條共 7 條，和 `hw.build_s_hw()` 相符。
- 「第二版改了什麼」裡作者自定的事都合理；只有預演跑全長（建議 5）可以再省。

**程式對設計**

- 每設定 47 個相異策略（core 11、list 37）；呼叫數為 core 4 次、list 2 次；手寫那次 36×1,024＝36,864 元素。
- 設定：(.5, 6, 2500)、(.1, 21.4, 5000)、p=.1、r=.5、`ad_h`=h、T=100,000、記分 95,000、grid 129、K=32。
- 凍結項由 RT2 選取 seeds 紀錄重算，和 §2.2 表相同；同分取 pool 順序在前。
- §1「搬到 C\*」五項的已存值和程式的五個鍵一致（−.0455、−.0254、−.0202、−.0427、−.0187）。
- 得利、配對、t 分位（雙側 .975、單側 .95、ddof=1）、共用 idx、每次重抽重挑最大值、線性分位、比例分母、三段與兩兩差、「最大」的判法、消融差、停權比例、ΔR／Δα 的方向與上限：獨立重算全部相符。
- §6.2 的秒數來源表和 `evals/`、`smoke.json` 相符。

**安全**

- TEST seeds（含四個位移）只有 `run` 解鎖後能用；dry 的 seeds 和輸出目錄都分開，dry 清單檔進不了正式模式。
- 正式 `freeze` 擋草稿、擋未 commit、要 GPU；`run` 要清單檔與稽核檔已 commit、要通過的 preflight 與涵蓋 4 項的預演。
- preflight 不相符時寫 `passed: false` 並非零結束；中途出例外時舊的通過檔已先刪掉。
- 中斷後：有原始值就讀回；只有 `started` 就拒絕重跑；`ledger-reset` 要授權、`started_unix`、commit 重置紀錄。實走過一遍可行。
- 輸入檔（`evals/` 946 個、`chains/` 34 個、HW2 選取檔）都在版控裡；`results/direction2_lr1/` 不會被 ignore。
- r09 預留的八個區塊和 `r09-draft.md` 相同。
- 環境檢查比對 GPU 型號與 UUID、torch／CUDA／numpy／scipy、執行緒變數，另擋 `D2_GRAPH_K`。在別台機器凍結也會過這關（它只和 LR1 自己的清單檔比），要靠 preflight 的逐位元比對擋下。

**報告程式**

- 不匯入 `lr1.py`、`rt2_lib.py`；凍結項自己重挑；雜湊自己重算。
- 竄改測試有意義：改結果、改原始值不重封、重封並改紀錄簿三種都抓得到。它抓不到的是兩邊同樣的觀念錯誤或共用的常數（建議 6）。

## 開跑前檢查清單

測試沒涵蓋、只在正式或 GPU 模式才走到的路徑：

| 路徑 | 狀態 | 開跑前怎麼驗 |
|---|---|---|
| `one_shot_marker` | **有錯**（必改 1） | 修好並補測試 |
| `ea2.ledger_once`、`ledger-reset` 正式版 | 本次用假模擬器走過，可行 | 不需再驗 |
| n=1,024 的寫檔、`summarize`、report | 本次用假資料走過（report 約 8 秒） | 不需再驗 |
| CUDA 後端、ablate 加速圖、`check_yield` | 沒驗 | 目標機器跑 `--dry --device cuda` 全流程 |
| 36,864 元素的手寫呼叫（8 GB 卡） | 沒跑過 | 預演；跑時看 `nvidia-smi` 的顯存 |
| 和已存紀錄的逐位元比對 | 只能在目標機器 | preflight 10 列全部 `ok` |

依序：

1. [ ] 改必改 1（與要採納的建議），跑測試，commit。
2. [ ] 改文件開頭為凍結字樣並 commit。
3. [ ] 目標機器：`test_lr1.py`、`--dry` 一次（預設 CPU）、`--dry --device cuda --out <暫存目錄>` 一次。設計 §7.3 的「演練」要明寫 `--device cuda`。
4. [ ] `freeze`：確認 `environment_differs_from_rt2`（同機器、同軟體時應是空的；驅動更新會列出 `driver`）、稽核交集 0；commit `manifest.json`、`seed_audit.json`。
5. [ ] `preflight` 通過（約 40 分）。
6. [ ] `rehearse` 4 項通過，記下手寫那項的秒數。
7. [ ] 開跑前：`.git/lr1-test-started` 與 `results/direction2_lr1/test/` 不存在；自己和別人都沒有 GPU 工作（`lr1.py` 只查別的帳號）；`free -h` 足夠。
8. [ ] 在 tmux 裡跑，輸出另存成 log（`lr1.py` 只印到畫面，不像 RT2 有 `progress.log`）。SSH 斷線會留下一個 `started` 項，要授權才能重跑。
9. [ ] 專案主人同意開跑。
10. [ ] 跑完：`report` 0 不符，commit `test/` 與結果。
