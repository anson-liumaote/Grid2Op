# Grid2Op 36-bus 電網調度：PPO

系統理論期末專題。用強化學習（PPO）在 Grid2Op 上做電網拓撲調度，目標是在對手隨機攻擊線路的情況下，讓電網盡量撐久不停電。主要指標是**存活步數**（撐過的步數 / episode 總步數）。

## 環境

- Grid2Op `l2rpn_neurips_2020_track1_small`（L2RPN NeurIPS 2020 robustness track）：36 個變電站、59 條線、22 部發電機、37 個負載，每個 episode 8062 步。
- 對手會隨機攻擊 10 條線中的一條。
- 後端用 LightSim2Grid。
- 訓練設定對齊 [RL2Grid](https://arxiv.org/abs/2503.23101)（bus36-MO-v0）的 PPO。部分動作集與獎勵移植自 RL2Grid 原始碼（MIT，見 `data/RL2Grid_LICENSE`）。

## 方法

- **只在危險時決策**：最大線路負載率 < 0.95 時由啟發式規則接手（重新連回斷線、恢復原始拓撲，即 RL2Grid 的「R」），超過才交給 agent。
- **PPO**：actor [256,128,64]、critic [512,256,128] 的 MLP，actor/critic 分開的 optimizer，觀測值逐環境做 running 正規化。用 `--preset rl2grid` 一次套用 RL2Grid 的全部設定。
- **非同步收集**：每個 worker process 各自跑一個環境、收集完整 rollout，不用 lock-step 的 vector env（`rollout.py`）。
- **自選動作集 K100**：RL2Grid 排名前面的動作幾乎都在變電站 16，碰不到對手常攻擊的線路附近。`select_actions.py` 改成在實際危險狀態上逐一模擬候選動作，再用貪婪集合覆蓋挑出 100 個動作（`data/custom_actions_k100.npz`）。

## 檔案

| 檔案 | 用途 |
|---|---|
| `ppo.py` | PPO 訓練（可 `--resume` 續跑） |
| `grid_env.py` | Grid2Op 環境包裝：動作集、啟發式、觀測、情境順序 |
| `model.py` | Actor-critic 網路、觀測正規化 |
| `rollout.py` | 非同步 rollout 收集 |
| `rewards.py` | RL2Grid 的訓練獎勵 |
| `evaluate.py` | 跟只用啟發式的基準做配對評估 |
| `select_actions.py` | 用危險狀態覆蓋率挑動作集 |
| `validate_actions.py` | 不訓練、直接檢查動作集（一步貪婪上限） |
| `teacher_actions.py` | 在全部 66,978 個拓撲動作上暴力搜尋，分析動作集還差多少 |
| `make_csv_dataset.py` | 把資料集解壓成 .csv，加快 episode 重置 |
| `docs/research_notes_grid2op.md` | 文獻整理 |

## 使用方式

```bash
pip install -r requirements.txt
python make_csv_dataset.py            # 選用：需要約 4.5 GB 空間，重置會快很多

# 訓練（RL2Grid 設定 + K100 動作集）
python ppo.py --preset rl2grid --num-envs 16 --rollout-len 1250 \
    --action-file data/custom_actions_k100.npz --run-name ppo36_k100

# 評估（50 個情境，跟 R-only 基準配對比較）
python evaluate.py runs/ppo36_k100/ckpt.pt --episodes 50
```

Checkpoint 和 log 會寫到 `runs/<run-name>/`（這個資料夾不進 git）。

## 結果

評估用 50 個情境、seed 12345。PPO 跟基準在每個情境用同一個隨機種子，所以對手的攻擊相同，可以做配對比較。

| 策略 | 平均存活步數 | 存活率 | 完整撐完 |
|---|---|---|---|
| Do-nothing | 507 | 6.3% | – |
| 只用啟發式（R-only） | 824 | 10.2% | 0% |
| PPO + RL2Grid 50 動作，8000 萬決策 | 1046 | 13.0% | 0% |
| PPO + K100，8000 萬決策 | **3122** | **38.7%** | 26% |

K100 對 R-only 的配對差是 +2298 步（95% CI +1488 ~ +3109），50 個情境裡 45 個較好、3 個相同、2 個較差。

![K100 vs RL2Grid 50 動作的訓練曲線](figures/training_k100_vs_paper16.png)

幾點觀察：

- 用 RL2Grid 的 50 個動作，大約 500 萬決策後就不再進步。分析對手攻擊造成過載的時刻，發現只有 12% 存在任何單一動作能把負載壓回 1 以下，所以瓶頸在動作集，不是演算法。
- 換成 K100 後，在攻擊造成過載的事件中，有動作能救的比例從 18% 升到 54%。
- Teacher 測試顯示，K100 在單步能救的比例上已經和全部 66,978 個動作一樣。剩下救不了的情況，任何單一動作都救不了。

`snapshots/2026-11-28_before_rl2grid_preset/` 是改成 RL2Grid 設定之前的程式備份。
