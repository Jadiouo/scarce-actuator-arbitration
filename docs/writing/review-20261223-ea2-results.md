# E-A2 結果文件與論文、網頁改寫的紅方審查（2026-12-23）

審查範圍：`docs/direction2/results/ea2.md`、`e1-v2.md`／`ea1.md` 頂端註記、`docs/direction2-paper/paper.tex`、`README.md` 的 E1 段、`docs/index.html` 與 `docs/zh/index.html` 的 E1 區塊。`number_audit.md` 不在範圍。只讀，除本檔外沒有改任何檔案，沒有 commit、沒有連其他機器、沒有用 GPU。

**總評：** 數字、決策樹、後果表命中列與執行順序都對得上。問題在改寫後的論文與網頁：有兩句碰到登記的禁用說法，主詞與「未再適應」標註沒有照登記，一項對現有敘述不利的事實沒寫。必改 5 條、建議 5 條。

## 重算結果（一致）

自行從 `test/*_raw.json` 重算（G＝(util_b[k,:,1]−util_b[0,:,1])/95000；t＝`scipy.stats.t.ppf(0.95, n−1)`），與 `ea2.md`、論文、網頁的數字及進位一致：

| 量 | 重算值 |
|---|---|
| G_orig(a\*)／G_orig(A_fresh_orig) | 0.033769／0.032244 |
| Δ [LB, UB]，n＝2048 | −0.001526 [−0.001854, −0.001197]，SD 0.009038 |
| Δ⁺／Δ⁺⁺ | −0.001526（與 Δ 逐位相同）／−0.001650 [−0.001992, −0.001308] |
| D_pool | 0.004367 [0.004051, 0.004683] |
| 跨設定 8 格、2×2 四格、§7.3、§7.4 十五條目、§7.5 | 全部相符 |
| §3 SEL 表、§4 13 點軌跡、§7.6 區塊平均與斜率 | 全部相符 |

執行面：六個 raw 的檔案雜湊與 `ledger.json` 相符、各一次 `completed`；ledger 的 git 歷史只有三次新增，沒有 reset；test seeds 為 92400000–92402047；選模（`7169ffb` 08:28）與再適應臂（`f978571` 09:39）早於 testcheck（`dad661f` 10:42）與第一個 test（10:54）；`plus_*` 在 `1ccb330` 之後、`aux/sec` 在 `3011dae` 之後。命中列 R3／R6／R8／R16 正確，四列要求的句子 `ea2.md` 都有，沒有看到 `ea2.md` 觸犯禁用句。

---

## 必改

### M1. 論文用了登記禁止的轉移假設，且「排除 0.001」會讓讀者以為判定受到保護
- 位置：`docs/direction2-paper/paper.tex:170`
- 原文：「The original side matters more for the verdict, because with the retuned side held fixed a stronger liar there would enlarge the measured reduction.」接「again an advantage of $0.001$ or more is ruled out.」
- 理由：
  - 「retuned side held fixed」就是零轉移假設。設計第六部分禁止「任何以轉移假設（零轉移或完全轉移）從 Δ_orig 推算 D 的變化的說法」；§0 第 2 點寫明原設定側變強時 D 的淨變化方向未知。
  - 照這句自己的邏輯讀下去還會更糟：E1 v2 的 UB_D＝0.004589，只要再加 0.000411 就到 0.005，而本檢查的門檻是 0.001（約 2.4 倍）。設計 §2.1 寫明 ε「不對應 D 的任何確定變化」，論文沒有講。（受測攻擊者點估計是 −0.0015，這裡說的是門檻的意義，不是說該攻擊者威脅判定。）
- 驗證：`0.005 - json.load(open('results/direction2/e1v2/result.json'))['UB_D']`（欄名以檔內為準）得 0.000411；`ea1.md` §7 第 4 點有同一算式。
- 建議改法：刪掉第一句，改成「The first check left the original side open. A liar that is stronger there may also be stronger against the retuned audit, so this check says nothing about how the reduction would change, and the margin of $0.001$ has no direct reading in units of that reduction.」

### M2. 再適應臂寫成「適應沒有幫助」
- 位置：`docs/direction2-paper/paper.tex:170` 末句
- 原文：「Adapting the new liar for a further 240 generations did not help: no later checkpoint beat its starting point on the selection seeds.」
- 理由：R8 欄規定「只寫……本臂未提供適應後的資訊」，且適應差距維持未補；第六部分禁止把結果寫成「適應無效」。「did not help」就是適應無效。
- 驗證：`e-a2.md` §2.4 的 R8 列與第六部分倒數的禁用清單；`plus.json` 的 `collapsed: true`。
- 建議改法：「We also ran a further 240 generations of adaptation on the new liar. No later checkpoint beat its starting point on the selection seeds, so this arm gives no information about an adapted liar, and that gap between the two sides remains open.」

### M3. 主詞與「未再適應」標註超出登記
- 位置與原文：
  - `paper.tex:22`（摘要）「Liars trained from scratch against each setting, one selected from three each time, did not exceed the one tested by our margin of $0.001$」
  - `paper.tex:35`（引言）「liars trained from scratch against each setting, one selected from three each time, did not exceed the tested one」（沒有未適應、也沒有 head start）
  - `paper.tex:164`（節標題）「Freshly trained liars were not meaningfully stronger than the one tested」
  - `paper.tex:192`（結論）「one newly trained liar per setting did not exceed the tested one」（沒有未適應、沒有不對稱）
  - `README.md:108`「one selected attacker trained from scratch per setting did not exceed it」
  - `docs/index.html:209`、`docs/zh/index.html:209`：有單一主詞，但全段沒寫「未再做適應」，不對稱理由只寫「在原設定訓練與挑選」
- 理由：設計 §2.2 規定 A_fresh_orig 一律標註「未再做適應」；第六部分禁止以「從頭訓練的攻擊者」為檢定對象；R3 要求寫不對稱時包含「A_fresh_orig 未再適應」。節標題是複數泛稱，而且「meaningfully」把 ε 說成有實質意義。另外 R3 列是「論文摘要：不變」，§0 寫明摘要不得超出登記摘要；摘要新增的這句沒有揭露為偏離。
- 驗證：`grep -nE "from scratch|Freshly|newly trained" docs/direction2-paper/paper.tex README.md docs/index.html`
- 建議改法：
  - 摘要：刪掉該句（最貼近「摘要不變」）；若保留，寫「For each setting, one liar selected from three newly trained ones, and not adapted further, did not exceed the tested liar by 0.001; on the original setting the tested liar had a head start.」並揭露摘要加了這句。
  - 節標題：「One newly trained liar per setting, without further adaptation, did not exceed the tested one by 0.001」。
  - 引言、結論、README、兩個網頁：加「without further adaptation／未再做適應」；引言與結論補原設定側較弱的半句。

### M4. 漏掉一項不利事實：原設定側這次新訓練本身比手上已有的攻擊者弱
- 位置：`paper.tex:170–172`、`paper.tex:188`、`README.md:108`、`index.html:209`、`zh/index.html:209`；`ea2.md:98–101` 只列出數字，沒有講出這一點
- 原文（論文）：「It was weaker, and again an advantage of $0.001$ or more is ruled out.」
- 事實（EA2_TEST、原設定）：
  - 三條在原設定上訓練的新鏈 0.031760／0.032244／0.033144。
  - 三個在 C2 上訓練的 E-A1 checkpoint 拿到原設定上是 0.033933／0.033694／0.033660。
  - 九組配對差全部單側區間小於 0（事後；受測的 run1 為 −0.0017、−0.0015、−0.0014）。
- 理由：為原設定訓練的搜尋，在原設定上輸給為另一個設定訓練的攻擊者，表示這次原設定側的搜尋偏弱，檢查「有沒有被低估」的力道有限。現在讀者只看到「更弱」，會以為原設定側查過而且沒事，而設計禁止把持平或更弱當成搜尋不弱的證據。
- 驗證：
  ```python
  import json, numpy as np
  R='results/direction2/ea2/'
  n=[p['name'] for p in json.load(open(R+'selection_frozen.json'))['pool']]
  o=json.load(open(R+'test/sec_orig_raw.json'))
  u=np.asarray(o['snap']['util_b'],float)[:,:,1]; g=(u[1:]-u[0])/o['T_score']
  print(dict(zip(n,g.mean(1))))
  print((g[n.index('ea2_fresh_run1')]-g[n.index('ea1_fresh_run0')]).mean())
  ```
- 建議改法（標描述性／事後，不要寫成「a\* 不是最強」）：「All three liars newly trained on the original setting scored below, on that setting, the three liars we had newly trained against the retuned audit (0.0318 to 0.0331 against 0.0337 to 0.0339; descriptive). This search was therefore a weak test of the original side.」網頁與 README 用一句白話；`ea2.md` §7.3 補同一句。

### M5. 論文少了登記要求的揭露：先驗範圍來自事後數字
- 位置：`paper.tex:170`
- 原文：「although it fell below the range we had written down beforehand ($-0.0003$ to $0.0010$)」
- 理由：設計第六部分限制 6 寫「先驗預期受 E-A1 事後數字影響，論文須揭露」。論文只揭露了 ε（`paper.tex:166`）。另外前半句說負差「在預期之中」，後半句說低於事先寫下的範圍（範圍大部分是正值），讀起來互相矛盾。
- 驗證：`grep -nE "post hoc|expected|beforehand" docs/direction2-paper/paper.tex`；`e-a2.md` §2.1「先驗預期」與第六部分第 6 點。
- 建議改法：「The range we had written down beforehand, $-0.0003$ to $0.0010$, was itself based on numbers seen after the first fresh-liar check. The result fell below it, and we have not tested why.」並刪掉「a negative difference was among the outcomes we expected」或改成只說明「它有主場優勢，所以負差不是獨立證據」。

---

## 建議

### S1. D_pool 的 C2 端在 test 上比 a\* 弱，沒有說明
- `ea2.md:68–74`、`paper.tex:172`（「let each setting be represented by the one with the largest gain on the selection seeds. The reduction computed this way was $0.0044$」）
- SEL（128 seeds）挑出的 A_C2′＝`ea2_fresh_run2`，在 EA2_TEST 的 C2 上是 0.029566，低於 a\*（0.030036）與 `C2_adapt0`（0.030594）。所以同一批 seeds 上 D_pool（0.0044）大於固定 a\* 的 0.0037，讀者可能以為「換成更強的攻擊者，降幅更大」。方向上不影響「低於 0.005」。
- 驗證：同 M4 的腳本改讀 `sec_C2_raw.json`。
- 改法：加一句「The liar picked on the selection seeds for the retuned side was not the strongest one there on the test seeds, so this figure overstates what a stronger pick would give.」另把「all 15 distinct liars from these experiments」改成「a fixed pool of 15 distinct liars」（A⁺⁺ 是第 16 個不同參數，不在池內）。

### S2. README 與網頁沒寫：修補後稽核上已知有比 a\* 強的攻擊者
- `docs/index.html:209`「This does not show it is the strongest possible.」（中文同段）、`README.md:108`「neither shows it is the strongest」
- 論文 `paper.tex:168` 有寫「not the strongest we have」。`C2_adapt0` 在 EA2_TEST 的 C2 上又高 0.000558 [0.00031, 0.00081]（事後），是第三批 seeds。現在的寫法像是「理論上可能有更強的」。
- 改法：加一句「在修補後的稽核上，另一個先前就有的攻擊者實際上略高（約 0.0006，非登記比較）」。

### S3. 網頁與 README 把完整性檢查寫得像穩健性驗證
- `docs/index.html:209`「Was the attacker simply too weak?」、`README.md:108`「checked whether the attacker was too weak」
- 設計 §0：「這是完整性聲明，不是穩健性驗證」。問句後面接「Neither exceeded」，讀者會讀成「不弱」。
- 改法：改成陳述句「兩個後續檢查各測了一個新訓練的攻擊者」，並寫「這是補查缺口，不能證明原本的搜尋夠強」。論文 §sec:attacker 也可加半句。

### S4. 執行紀錄有三處沒寫完整
- `ea2.md:139` 起的 §8：
  - 沒列 `c43c07a`（實作 commit 之後改了 `ea2_launch.sh`，開跑前略過一個 E-A1 測試）；只寫在 `direction2-notes.md`。
  - 設計步驟 12、13 要求 commit；`report_check_*.json`、`posthoc.json`、`scripts/ea2_recheck.py`、`ea2.md` 目前仍是未追蹤。
  - 設計第三部分要求 testcheck 與 test 期間同帳號其他 GPU 程式已停（或使用者接受風險）；§8 沒記錄實際狀況。
- 驗證：`git show --stat c43c07a`；`git status --short results/direction2/ea2 scripts/`。
- 改法：§8 各補一句；閉門會議前 commit。

### S5. 機器名仍在公開分支的檔案裡
- `docs/direction2/results/ea1.md:5,176,239,244,245,247`（共用機名與兩個主機名，含本機名）；`results/direction2/ea2/seed_audit.json:6541–6542`（路徑清單帶出兩個主機名的 E-A1 report 檔名）。
- `ea2.md`、`e-a2.md`、論文、兩個網頁、README 沒有查到機器名或帳號名。
- `origin/direction2-freeze` 已含這些檔案。E-A2 登記要求不寫機器名。
- 改法：`seed_audit.json` 受 manifest 的 `seed_audit_sha256` 釘住，不要直接改；是否處理 `ea1.md` 與檔名請使用者決定，至少不要在新文字裡再寫。`direction2-notes.md`（不在本次範圍）含更多機器名與路徑，push 前另查。

---

## 不影響

- `e1-v2.md`、`ea1.md` 頂端註記只新增行，主詞限定與「不表示沒有更強」都有，原數字未動。
- 中英網頁 E1 區塊內容一致（M3、M4、S2、S3 兩邊同樣適用）。
- 論文種子表的原設定側區塊、`tab:order` 的日期與 git 日期相符。
- 本機 `report` 的 `matches: false`、git bundle 同步、adapt 第一次失敗、`ledger.json` 合併停頓，`ea2.md` §8 都有揭露。末位浮點差的逐欄比對我沒有重跑（`report` 與存檔比對需要寫檔或另寫腳本），只確認兩個 `report_check_*.json` 的命中列相同。

---

## 第二輪（最後一輪，2026-12-23）

**結論：沒有必改項。** M1–M5、S1–S4 都已解決，沒有查到新的禁用句、自相矛盾或改過頭。S5 交使用者決定，未再查。

### 逐條

| 條 | 狀態 | 依據 |
|---|---|---|
| M1 | 解決 | `paper.tex:172` 改成不推降幅方向，並寫明門檻 0.001 在降幅單位上沒有直接讀法 |
| M2 | 解決 | 「did not help」已刪，改為「這一臂沒有提供適應後的資訊」；適應差距由 `paper.tex:170`、限制段的不對稱句帶到 |
| M3 | 解決 | 摘要該句已刪；引言、節標題、結論、README、兩個網頁的主詞都是單一攻擊者，正文或句內有「未再適應」 |
| M4 | 解決 | 論文、README、兩個網頁、`ea2.md` §7.3 都寫了新鏈在原設定上輸給三個 C2 訓練的攻擊者 |
| M5 | 解決 | `paper.tex:170` 寫明先驗範圍來自事後數字、結果落在其下、原因未檢定 |
| S1–S4 | 解決 | `ea2.md` §7.1 讀法與 §8、`paper.tex:174`、README 與網頁 |

- **新數字重算（從 `sec_*_raw.json`）全部相符：** 九組配對差（A_fresh_orig 對三者 −0.001689／−0.001451／−0.001416，九個單側上界全部小於 0）；`C2_adapt0` 對 a\*（C2）0.000558 [0.000310, 0.000807]；`ea2_fresh_run2` 對 a\*（C2）−0.000470 [−0.000773, −0.000167]；固定 a\* 的降幅 0.003734。`posthoc.json` 兩個新區塊與重算一致，`check` 仍是 957 項 0 不符（沒有重跑 `ea2_recheck.py` 完整模式，因為它會覆寫檔案）。
- **摘要：** 刪句後完整，各句在正文都有對應。
- **中英網頁：** E1 兩段逐句對應，一致。
- **PDF：** `docs/direction2-paper/paper.pdf`（14:08:50）晚於 `paper.tex`（14:08:41），`pdftotext` 查到的是新節標題，沒有舊句。

### 建議（語氣與清晰度，不必改也不擋）

1. `README.md:108`、`docs/index.html:209`、`docs/zh/index.html:209`：「三個新攻擊者都輸給另外三個……」沒寫是**在原本的稽核上**比的，前後兩組又都是新訓練的。建議加「在原本的稽核上」／「on the original audit」。
2. `paper.tex:174`：「For the previously picked liar alone it was $0.0037$ on the same seeds」旁可補「(0.0042 on the retuning test seeds)」，免得讀者以為兩個數字打架；「put a fixed pool … on 2,048 seeds」改成「evaluated … on」。
3. `paper.tex:22`（摘要，刪句前就有）：「lowered its gain」前一句剛講曲線，「its」可能被讀成曲線；改「the learned liar's gain」。
