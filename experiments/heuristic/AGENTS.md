# AI 代理人說明：RaMIA 範圍內搜尋實驗

給接手這個資料夾的 AI 代理人（Claude Code、Codex、Cursor 等）與組員。
**開始任何工作前，先讀完本檔，再讀 `docs/RaMIA_實驗進度總整理.md`**（研究脈絡、已做過的實驗與結果、建議方向）。

---

## 1. 這個資料夾在做什麼

研究問題：在 RaMIA（Range Membership Inference Attack）中，在**相同的目標模型查詢次數 B** 下，能否用比論文「隨機抽樣＋RMIA＋截尾平均」更好的方式，在一個「範圍」內挑查詢點或組合分數，以分辨 IN／OUT 範圍。

以下方向都沒有贏過論文方法：

- 啟發式搜尋
- 換分數
- 多項目標函數
- 鄰域平均

瓶頸是單次查詢的雜訊。有起色的有兩個：

- **步驟 D：增加參考模型**。每張圖的 OUT 參考模型從 3 個加到 12 個後，「隨機抽樣＋phi」從落後變成追平論文方法；10 個 seed 檢定只有無增強・大範圍顯著小贏（+0.007，p = 0.03）。
- **步驟 E：換讀出方式**。查詢點不變，截尾平均換成軟性最大值，4 種條件都小幅進步（+0.0025，p = 0.006）。

新實驗的目標，是在同一套評估流程下嘗試新方向。

---

## 2. 環境

- **Python**：3.10。
- **套件**：repo 根目錄的 `requirements.txt`，另外需要 `scikit-learn`、`matplotlib`、`pyyaml`。
- **GPU**：必要。程式寫死 `device = "cuda:0"`，推論時使用 `torch.autocast("cuda", dtype=torch.float16)`。
  - 原作者環境：RTX 5070（12 GB）、torch 2.10 nightly cu128。RTX 50 系列需要 cu128；其他 GPU 用 `requirements.txt` 的 torch 2.4.1 即可。
- **作業系統**：原作者使用 Windows。路徑都用 `os.path.join` 和 `ROOT`，跨平台可用。
- **執行位置**：所有腳本都**在 `experiments/heuristic/` 目錄下執行**，因為它們用 `from common import ...` 做相對匯入。
  - 輸出路徑通常寫成 `../../demo_cifar10/heuristic/<name>`。
  - `--log_dir` 則是相對於 repo 根目錄，例如 `demo_cifar10`。

---

## 3. 資料與模型（不在 git 裡，必須先準備）

需要的檔案，路徑都相對於 repo 根目錄：

| 路徑 | 內容 |
|---|---|
| `data/cifar10.pkl` | CIFAR-10 訓練池（50k） |
| `data/cifar10_population.pkl` | 母體資料（10k 測試集） |
| `demo_cifar10/models/` | 8 個無資料增強的 WRN-28-2：`model_0.pkl` … `model_7.pkl`、`models_metadata.json`、`memberships.npy` |
| `demo_cifar10_aug/models/` | 8 個有資料增強的模型，同樣三種檔案，**使用相同的訓練切分** |
| `demo_cifar10*/heuristic/tune_large_best.json`、`tune_small_best.json` | 調好的搜尋超參數。步驟 B、C、D 需要 |
| `demo_cifar10_r14/`、`demo_cifar10_aug_r14/`（選用，步驟 D） | 14 個模型的 `models_metadata.json`、`memberships.npy`，以及模型 8–13 的 `.pkl`。模型 0–7 的路徑直接指向 `demo_cifar10*/models/`，所以這兩組資料夾都要有。可用 `sh train_r14.sh` 重新產生 |
| `demo_cifar10_r26/`、`demo_cifar10_aug_r26/`（選用，k = 9、12） | 26 個模型的 metadata、memberships，以及模型 14–25 的 `.pkl`。模型 0–13 指向上面兩組資料夾，所以 `demo_cifar10*/` 和 `*_r14/` 都要有。可用 `sh train_r26.sh` 重新產生（seed 2028） |

**取得方式（擇一）**

1. **向原作者拿**（建議）：把 `data/`、`demo_cifar10/`、`demo_cifar10_aug/` 整包放到 repo 根目錄。
2. **自己重新產生**（每個模型約 10 分鐘，結果會跟現有數字略有不同）：

   ```bash
   # 在 repo 根目錄：產生資料檔與前幾個模型
   python run_range_mia.py --cf configs/ramia/cifar10.yaml
   # 在 experiments/heuristic/：補到 8 個模型（4 對互補切分）
   python train_extra_models.py --cf configs/ramia/cifar10.yaml --num_pairs 2
   # 資料增強組：沿用同一份切分
   python train_extra_models.py --log_dir demo_cifar10_aug --augment \
       --splits_from demo_cifar10/models/memberships.npy
   # 搜尋超參數（每個 log_dir 和範圍大小各跑一次）
   python tune_hparams.py --log_dir demo_cifar10 --rot 15 --bri 0.2 --con 0.2 --budget 20 \
       --out ../../demo_cifar10/heuristic/tune_large.json
   python tune_hparams.py --log_dir demo_cifar10 --rot 5 --bri 0.1 --con 0.1 --budget 20 \
       --out ../../demo_cifar10/heuristic/tune_small.json
   ```

   **注意**：`run_range_mia.py` 產生的模型數量取決於 config。最後必須是 8 個模型、4 對互補切分，也就是模型 2k 和 2k+1 互補。可以用 `np.load('.../memberships.npy').shape == (8, 50000)` 檢查。

---

## 4. 角色與資料流

| 角色 | 模型 | 說明 |
|---|---|---|
| 目標模型 | `target = 0` | 被攻擊、要判斷訓練資料的模型 |
| Pseudo-target | `paired = target + 1`（target 為偶數時） | 與目標模型互補訓練。**所有調參只能在它上面做** |
| 參考模型 | `refs = [2, 3, 4, 5, 6, 7]` | 每張來源圖剛好有 3 個參考模型沒看過它（OUT） |

**一個實驗的標準流程**（照抄 `e6_objective.py` 或 `e7_neighborhood.py` 的 `main()`）：

```python
rng = np.random.default_rng(seed)
ev_src, ev_in, ev_low, ev_high = make_ranges(memberships[target], [], n_per_class, spec, rng)       # 評估用範圍
tu_src, tu_in, tu_low, tu_high = make_ranges(memberships[paired], ev_src, n_per_class, spec, rng)  # 調參用範圍
```

- 這兩行的**順序和 rng 不可更改**。這樣同一個 seed 會產生跟所有既有實驗完全相同的範圍，結果才能直接比較。
- 範圍的參數盒子：`RangeSpec(rot, bri, con, flip=True)`。
  - 大範圍：`rot=15, bri=0.2, con=0.2`。
  - 小範圍：`rot=5, bri=0.1, con=0.1`。

---

## 5. 程式介面（新增方法時要遵守）

### 5.1 目標函數（objective）
- **呼叫方式**：`objective(u) -> np.ndarray [n]`。
  - `u` 是 `[n, 4]` 的單位空間座標，每一列對應一個範圍，欄位順序是 `(rot, flip, bri, con)`，flip 欄是 0／1。
- **必要屬性**：
  - `spec`
  - `theta(u)`：把 u 轉成絕對參數
  - `target_queries`：累計查詢目標模型的次數。**每查一張圖就要加 1**。
- **現有實作**：

| 類別 | 位置 | 說明 |
|---|---|---|
| `RangeObjective` | `common.py` | RMIA 分數 |
| `PhiLCBObjective` | `e6_objective.py` | phi 差值 − λ·σ。也提供 `terms(u)`，回傳 `(d, sigma)` |
| `NeighborhoodObjective` | `e7_neighborhood.py` | 包住另一個目標函數，每次評估查 m 個點 |

- **查詢參考模型不算進預算**，但只能用 OUT 參考模型。用 `RMIAScorer.ref_mask(src_idx)`，或 `~memberships[refs][:, src].T`。

### 5.2 搜尋策略（`search.py`）
- **函式簽名**：`strategy(objective, n, budget, rng, flip=True, **hparams) -> np.ndarray [n, budget]`。
  - 回傳的是每次評估得到的分數，依時間順序排列。
- **預算**：必須**剛好**呼叫 objective `budget` 次，每次傳入 n 列。
- **註冊**：加進 `STRATEGIES` 字典，就能用 `run_search.run_strategy(name, ...)` 呼叫。超參數由 `--hparams` 的 JSON 傳入。
- **不要用 `surrogate_guided`**：它已知有參考模型洩漏問題，只保留作為紀錄。

### 5.3 讀出方式（把 [n, B] 的分數變成範圍分數）
- `run_search.tune_k(tu_hist, tu_in, directions)`：在 pseudo-target 上選出 (方向, k)。
- `run_search.apply_k(ev_hist, direction, k)`：套用到目標模型。
- `e6_objective.readout_metrics(ev_hist, tu_hist, ev_in, tu_in)`：一次算出 max、topk、trimmed 三種讀出的 AUC、TPR@1%、TPR@0.1%。
- `e6_objective.tune_score(hist, is_in)`：在 pseudo-target 上選設定時用的分數。一半資料選 k，另一半算 AUC。

### 5.4 分數與統計量（`e5_signals.py`）
- `model_logits(models, images) -> [n, M, C]`
- `per_model_stats(logits, y) -> {p, logp, phi, margin, mentr, negent}`，每個都是 `[n, M]`。
- `SignalScorer.scores(stats, src_idx)`：轉成「目標模型 − OUT 參考模型平均」的相對分數。

---

## 6. 硬性規則（違反的話，結果無效）

1. **禁止在目標模型上選任何設定**。λ、k、截尾比例、(m, s)、搜尋超參數、offline_a，全部只能在 pseudo-target 的範圍（`tu_*`）上選。可以記錄「所有設定在目標模型上的結果」當消融，但**不能用它來挑最佳設定**。
2. **查詢預算必須相等**。每個方法對每個範圍查目標模型剛好 B 次，並加上 `assert obj.target_queries == budget * n`。
3. **只能使用 OUT 參考模型**。任何用到參考模型的計算，都要先排除訓練過該來源圖的模型。曾經因為沒排除，得到假的 AUC 0.71；排除後是 0.49–0.53。
4. **範圍要用 `make_ranges` 與相同 seed 產生**，不要自己另外抽。舊實驗用 seed 0、1、2；k = 12 已補到 0～9。**新實驗建議跑 10 個 seed**：seed 之間的標準差約 0.01，3 個 seed 判斷不了 0.01 以內的差距。
5. **每個實驗都要在同一批範圍上重跑 B1**（論文方法：`run_strategy("random", RangeObjective(...))` 搭配 `readout_metrics(...)["trimmed"]`），並用它當比較基準。
6. **不要只看 TPR@0.1% FPR 下結論**。只有 1000 個 OUT 範圍，0.1% 等於 1 個誤判。
7. **小心 RMIA 的 1.0 天花板**。用 RMIA 分數取 max 時會大量平手，TPR@低 FPR 會失真。
8. **不要修改既有結果資料夾**。新實驗請寫到新的輸出資料夾。
9. **不要把模型、資料、結果檔 commit 進 git**。`demo*/` 已被 `.gitignore` 排除。

---

## 7. 結果格式

每個 seed 存一個 `results_seed{seed}.json`，放在 `--out` 資料夾。建議沿用步驟 B、C 的結構：

```json
{
  "B1_random_rmia": {
    "max": {"auc": 0.0, "tpr@1%fpr": 0.0, "tpr@0.1%fpr": 0.0},
    "topk": {"...": "..."}, "trimmed": {"...": "..."},
    "k": 1, "trim": ["top", 1], "max_mean_in": 0.0, "max_mean_out": 0.0
  },
  "<method>": {
    "config_tuned": "<在 pseudo-target 上選出的設定>",
    "tune_scores": {"<config>": 0.0},
    "selected": {"<與 B1 相同結構>": "..."},
    "per_config": {"<config>": {"<與 B1 相同結構>": "..."}}
  }
}
```

- 步驟 B 的鍵名是 `lambda_tuned`、`per_lambda`。
- 整理表格的程式可參考 `e7_summarize.py`。它會讀 4 種條件 × 3 seeds，輸出 mean ± std 的 Markdown 表格。

---

## 8. 新實驗的工作流程

1. **複製最接近的腳本當起點**：
   - 換目標函數或搜尋目標：複製 `e7_neighborhood.py` 或 `e6_objective.py`。
   - 只換分數、不搜尋：複製 `e5_signals.py`。
2. **先跑小規模測試**，約 30 秒，確認不會出錯：

   ```bash
   python <script>.py --seeds 0 --n_per_class 100 --budget 10 \
       --hparams ../../demo_cifar10/heuristic/tune_large_best.json --out ../../demo_cifar10/heuristic/smoke_<name>
   ```

   跑完刪掉 `smoke_<name>`。
3. **檢查 B1**：在無增強、大範圍、B = 50 的設定下，B1 trimmed 的 AUC 應該約 **0.58**（三個 seed 約 0.583、0.580、0.584）。數字差很多，代表範圍、模型或資料不一致。
4. **正式跑 4 種條件**：{`demo_cifar10`, `demo_cifar10_aug`} × {大範圍, 小範圍}，每種 3 seeds。
   - 背景執行，並把 log 寫到檔案。
   - 時間參考：每個 seed 約 1～13 分鐘，依方法數量而定。
   - 腳本最好支援「已存在的 `results_seed*.json` 就略過」（參考 `e7_neighborhood.py`），中斷後才能續跑。
5. **寫 `<name>_summarize.py` 產生表格**，並與 B1、`e6_summary.md`、`e7_summary.md` 比較。
6. **把結論補進 `docs/RaMIA_實驗進度總整理.md`**：第 3 節加一小節，第 4 節的表格加一列。

---

## 9. 現有結果基準（B = 50，範圍 AUC，3 seeds 平均）

| 方法 | 無增強・大 | 無增強・小 | 有增強・大 | 有增強・小 |
|---|---|---|---|---|
| B1 論文方法 | 0.582 | 0.665 | 0.596 | 0.632 |
| 期中最佳 RMIA 搜尋 | 0.581 | 0.663 | 0.584 | 0.624 |
| 步驟 B 最佳 | 0.582 | 0.650 | 0.578 | 0.612 |
| 步驟 C 最佳 | 0.578 | 0.650 | 0.586 | 0.610 |

**步驟 D**：使用 `*_r14` 的模型，每張圖 6 個 OUT 參考模型。B1 也會隨參考模型數量改變，比較時要用同一個 k 的 B1。

| 方法（k = 6） | 無增強・大 | 無增強・小 | 有增強・大 | 有增強・小 |
|---|---|---|---|---|
| B1 論文方法 | 0.587 | 0.668 | 0.595 | 0.632 |
| 隨機＋phi | 0.591 | 0.663 | 0.592 | 0.625 |

| 方法（k = 12，`*_r26`） | 無增強・大 | 無增強・小 | 有增強・大 | 有增強・小 |
|---|---|---|---|---|
| B1 論文方法 | 0.588 | 0.673 | 0.600 | 0.638 |
| 隨機＋phi | 0.596 | 0.677 | 0.597 | 0.627 |

上表只有 3 個 seed。k = 12 用 10 個 seed 的配對檢定（隨機＋phi 減 B1）：無增強・大 +0.007（p = 0.03），其他三種條件約 0（p > 0.5）。見 `e9_seeds_summary.md`。

**步驟 E**：B1 的查詢點不變，讀出從截尾平均換成軟性最大值，4 種條件 +0.004、+0.001、+0.001、+0.003（合併 p = 0.006）。見 `e10_readout_summary.md`。

詳細表格：`demo_cifar10/heuristic/e5_summary.md`、`e6_summary.md`、`e7_summary.md`、`demo_cifar10_r14/heuristic/e8_summary.md`、`demo_cifar10_r26/heuristic/e8_refs_table.md`、`e9_seeds_summary.md`、`e10_readout_summary.md`（需要先取得結果檔）。

---

## 10. 檔案一覽

| 檔案 | 用途 |
|---|---|
| `common.py` | `RangeSpec`、`apply_transform`、`load_cifar`、`load_models`、`true_class_probs`、`RMIAScorer`、`RangeObjective` |
| `search.py` | 搜尋策略與 `STRATEGIES` |
| `run_search.py` | 期中主實驗；`make_ranges`、`run_strategy`、`tune_k`、`apply_k` |
| `tune_hparams.py` | 在 pseudo-target 上調搜尋超參數 |
| `e0_landscape.py` | 分數地形（單點 AUC 對變換距離） |
| `e5_signals.py` | 步驟 A：比較多種分數 |
| `e6_objective.py` | 步驟 B：phi − λσ 目標函數；`PhiLCBObjective`、`readout_metrics`、`tune_score` |
| `e7_neighborhood.py` | 步驟 C：鄰域平均；`NeighborhoodObjective` |
| `e8_refs.py` | 步驟 D：用前 k 對參考模型（k 個 OUT 參考模型）重跑 B1 與 phi 目標函數。`--fast` 快約 1.9 倍；`--save_hist` 存下每個範圍的分數紀錄 |
| `train_r14.sh`、`run_e8.sh` | 步驟 D：訓練模型 8–13、跑 4 種條件 |
| `train_r26.sh`、`run_e8_r26.sh`、`e8_plot.py` | 步驟 D 延伸：訓練模型 14–25、跑 k = 9／12（`--fast`）、畫 k = 3～12 比較圖 |
| `run_e9_seeds.sh`、`e9_summarize.py` | k = 12 補跑 seed 3～9，10 個 seed 配對檢定 |
| `e10_readout.py` | 步驟 E：在存下的分數紀錄上比較讀出方式（只用 CPU） |
| `*_summarize.py`、`summarize.py` | 整理表格與圖 |
| `train_extra_models.py` | 追加模型對、資料增強組；中斷後重跑會略過已訓練的切分。**已用過的 seed：2026、2027、2028**，新模型要換 seed |
| `slide_figures.py` | 期中簡報圖 |
