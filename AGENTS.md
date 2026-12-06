# AGENTS.md

這是 Privacy Meter 的 fork。本分支（`ramia-heuristic`）加上了 RaMIA（Range Membership Inference Attack）的改善實驗。

- 實驗程式與 AI 代理人說明：`experiments/heuristic/AGENTS.md`。動手前必讀。
- 研究脈絡、已做過的實驗、結果與建議方向：`docs/RaMIA_實驗進度總整理.md`
- 術語表：`slides/RaMIA 術語表.md`

除非任務明確要求，不要修改 Privacy Meter 原本的程式（`attacks.py`、`audit.py`、`modules/` 等）。
`audit.py` 和 `modules/ramia/ramia_scores.py` 已經修正過 RaMIA 評估的三個錯誤，詳見進度總整理 3.1 節。
