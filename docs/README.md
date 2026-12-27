# 專案文件入口

先看 [README](../README.zh-TW.md)（[English](../README.md)）的短版；每個階段的完整數字、更正與撤回的主張在[詳細結果](detailed-results.md)（英文）。這頁是設計、結果與歷史文件的索引。研究已於 2026 年 12 月結案。

| 對外名稱 | 文件裡的名稱 |
|---|---|
| 階段 1：派遣 | Part I、dispatch |
| 階段 2：稽核時機 | 方向一、Direction 1 |
| 階段 3：學習型說謊者 | 方向二、Direction 2；對修好的清單重比＝HW2 |
| 階段 4：第一次重新調參 | E1、E1 v2；後續檢查 E-A1、E-A2 |
| 階段 5：第二次調參、重複量測 | RT2、LR1 |

| 想了解什麼 | 從這裡開始 | 證據與規格 |
|---|---|---|
| 學習型說謊者與稽核調參 | [方向二入口](direction2/README.md) | [凍結規格](direction2-spec.md)、[凍結登記](direction2-freeze.md) |
| 固定稽核與手寫攻擊的比較 | [方向一結果](direction1/results/summary.md) | [數字稽核](direction1/results/number-audit.md)、[論文草稿](direction1-paper/paper.pdf) |
| 移動服務、距離成本與資訊價值 | [空間派遣入口](dispatch/README.md) | [主張與證據](dispatch/claims.md)、[論文草稿](paper/paper.pdf) |
| 專案為何改變方向 | [整體決策紀錄](project/decisions.md) | [文獻](project/literature.md)、[後續方向](project/future-directions.md) |
| 怎麼在學校機器執行 | [部署手冊](../deploy/README_zh.md) | [正式評估協定](direction2/design/main-evaluation.md) |

`direction2/` 分成 `design/`（設計與實作）、`results/`（結果）、`reviews/`（審查）、`history/`（過程紀錄）、`archive/`（已淘汰但保留的材料）。方向一採相同分類。原始數據仍集中在 repository 的 `results/`，不複製進文件目錄。

`direction2-spec.md` 與 `direction2-freeze.md` 保留原路徑和原始內容，以維持凍結憑證、檔案雜湊和評估入口的一致性。公開的 `paper/`、`direction1-paper/`、`demo/`、`demo2/` 網址也保留。歷史規格、原始結果 JSON、設計者操作日誌及舊程式註解可能引用搬動前的文件名稱，對照 [搬移索引](file-map.md) 即可查到現址；原始證據中的路徑不做事後改寫。

部分設計與歷史文件會提到內部草稿或審查紀錄（例如 `docs/writing/` 底下的檔案），那些不一定有公開。
