# 對話紀錄:系統理論期末專題 — Grid2Op 強化學習

- 研究日期:2026-11-11
- 匯出日期:2026-11-14

---

## 使用者提問

> https://grid2op.readthedocs.io/en/latest/
> https://proceedings.mlr.press/v133/marot21a.html
> arxiv.org/abs/2503.23101
> proceedings.iclr.cc/paper_files/paper/2026/file/d9a7358e7778a9c1facbfe53cb26e459-Paper-Conference.pdf
> https://scholar.google.com.tw/scholar?as_q=Grid2Op&as_publication=ieee+transactions&hl=zh-TW ...(IEEE Transactions 篩選的 Google Scholar 搜尋)
>
> 你的目標是協助我完成系統理論的期末專題,以上連結是助教提供的參考資料,目標是 Implement various RL algorithms to achieve the objective. 幫我檢視參考資料,研究相關文獻,分析期末專題目標與可行的方法。

---

## 研究過程(摘要)

1. 檢查本機環境:專案資料夾為空;GPU 為 RTX 4060 Laptop(8 GB);Python 3.12.9;尚未安裝 grid2op、torch 等套件。
2. 讀取 Grid2Op 官方文件首頁、可用環境列表(available_envs)、Gymnasium 相容說明(gym)。
3. 讀取 Marot et al. 2021(PMLR v133)摘要頁。
4. 讀取 RL2Grid(arXiv 2503.23101)HTML 全文,擷取任務設計、獎勵、啟發式、演算法與結果表。
5. 下載並閱讀 MARL2Grid-TR(ICLR 2026)PDF 前 10 頁。
6. Google Scholar 連結被轉址,無法抓取;改以網路搜尋補查,並閱讀 2025 年 RL 拓撲最佳化綜述(arXiv 2504.08210)。
7. 搜尋 L2RPN 得獎解法(Teacher–Tutor–Junior–Senior PPO)、課程學習相關論文,以及 IEEE Transactions 出處(未能確認)。

---

## 回覆:研究結果與建議

我讀完了助教的四份資料並補查了相關文獻。結論是:這個專題最可行的做法是在 14-bus 電網上比較多種 RL 演算法「有無專家啟發式」的存活率。

### 專題目標是什麼

助教沒有明寫「objective」。從參考資料推斷,它指的是 Grid2Op 的標準任務:讓 agent 像調度員一樣操作電網,在負載與再生能源波動、線路故障下**盡量長時間不停電**。這點建議跟助教確認,尤其是指定的環境與評分方式。

- **模擬方式**:每步代表 5 分鐘,一個 episode 是一週到一個月(約 2,000–8,000 步)。
- **失敗條件**:出現孤島或供需不平衡就 game over;線路過載連續超過 3 步會被自動斷開,可能引發連鎖跳脫。
- **主要指標**:存活率,即撐過的步數除以 episode 總步數。
- **兩類動作**:
  - 拓撲控制(離散):線路開關與變電站匯流排切換,動作數隨元件數指數成長。
  - 再調度/棄電/儲能(連續):調整發電機輸出。

### 參考資料重點

| 資料 | 內容 | 對專題的意義 |
|---|---|---|
| Grid2Op 文件 | 環境框架,提供 Gymnasium 包裝(`GymEnv`、`DiscreteActSpace`、`BoxGymObsSpace`) | 實作基礎;入門環境是 `l2rpn_case14_sandbox` |
| Marot et al. 2021(L2RPN NeurIPS 2020 回顧) | 競賽設計與得獎解法分析 | 得獎者都不是純 RL,而是 RL 加上動作空間縮減與專家規則 |
| RL2Grid(arXiv 2503.23101) | 單一 agent 基準,比較 DQN、PPO、SAC、TD3、LagrPPO | 最接近「實作多種 RL 演算法」的範本,程式碼公開 |
| MARL2Grid-TR(ICLR 2026) | 多 agent 基準,比較 QPLEX、MAPPO、LagrMAPPO | 進階延伸方向 |
| Google Scholar 連結 | 搜尋 IEEE Transactions 中的 Grid2Op 論文 | 無法抓取該頁,也沒能用搜尋確認任何一篇的 IEEE 期刊出處,需要在瀏覽器開啟 |

RL2Grid 與 MARL2Grid 的數字最能說明問題難度(存活率,1.0 為撐完全程):

| 14-bus 拓撲任務 | 存活率 | 來源 |
|---|---|---|
| 什麼都不做 | 0.18 | 兩篇一致 |
| DQN 原版 / 加 idle 啟發式 | 0.07 / 0.86 | RL2Grid |
| PPO 原版 / 加 idle 啟發式 | 0.74 / 0.99 | RL2Grid |
| SAC 原版 / 加 idle 啟發式 | 0.17 / 0.56 | RL2Grid |
| MAPPO(多 agent) | 0.79 | MARL2Grid |

到 36-bus 與 118-bus,RL2Grid 中最好的方法存活率也只有約 0.3。

#### 補充細節(研究過程中擷取)

- **RL2Grid 獎勵**:R = α·R_survive + β·R_overload + η·R_cost,α=1.0、β=0.5、η=0.5。
- **RL2Grid 啟發式**:Idle(所有線路負載 < 95% 時不動作)、Recovery(安全時逐步回復原始拓撲,每步最多改一個變電站)。
- **RL2Grid 再調度任務(連續)**:bus14 上 PPO 0.17、SAC 0.01、TD3 0.06;bus118-MOB-v0 上 PPO 0.25。
- **RL2Grid 訓練預算**:CleanRL 實作,50 個平行環境,每次訓練上限 48 小時,總計超過 18 萬 CPU 小時。
- **MARL2Grid 再調度(bus118,連續)**:PPO 0.67、MAPPO 0.58、MASAC 0.25、RecoPowerline 0.34、DoNothing 0.29。
- **MARL2Grid 再調度獎勵**:R = 1 − Σρ_l / |L_c|(直接反映線路負載餘裕)。
- **拓撲動作數**:一個雙匯流排變電站的有效組態數為 2^(N_lines+N_gen+N_load−1) − 1;36-bus 中單一變電站可超過 65,000 種。

### 文獻中反覆出現的有效技巧

2025 年的綜述(arXiv 2504.08210)整理了 26 個解法,其中 11 個用 PPO。幾乎所有成功解法都用了下列技巧:

1. **Idle 門檻**:最大線路負載率 ρ 低於約 0.95 時直接不動作,只在危險時交給 RL。
2. **線路重連規則**:斷開的線路冷卻結束後自動接回。
3. **動作空間縮減**:用模擬篩出少數有效動作,例如 NeurIPS 2020 第二名的 PPO 解法把動作縮到 208 個。
4. **模仿學習預訓練**:先用貪婪搜尋的專家產生資料,監督式訓練後再用 PPO 微調(Teacher–Tutor–Junior–Senior)。
5. **回復原始拓撲**:電網安全時切回預設配置。

綜述中整理的代表性解法:

| 解法 | 場合 | 演算法 | 電網 |
|---|---|---|---|
| A3C-2019 | L2RPN 2019 | A3C、課程學習、對稱性縮減 | 14-bus |
| DDQN-2019 | L2RPN 2019 | Dueling DQN、模仿學習、優先回放 | 14-bus |
| SMAAC-2021 | L2RPN 2020 WCCI(冠軍) | SAC + afterstate + GNN | 36-bus |
| SAS-2021 | L2RPN 2020 NeurIPS(兩賽道冠軍) | 隨機策略、top-K 動作集、演化策略 | 36/118-bus |
| Binbinchen-2020 | L2RPN 2020 NeurIPS(第二) | Teacher–Tutor–Junior–Senior + PPO | 36-bus |
| D3QN-2020 | L2RPN 2020 NeurIPS(第三) | Dueling Double DQN | 36/118-bus |
| AlphaZero-2022 | L2RPN 2022 WCCI(冠軍) | MCTS + 交叉熵再調度 | 118-bus |
| D3QN-2022 | 競賽外 | 優先回放 D3QN,9 個動作 | 14-bus(存活約 82%) |
| Curriculum-2023 | 競賽外 | 課程學習 + 模仿學習 | 36-bus |

### 建議的做法

本機是 RTX 4060 筆電(8 GB),而 RL2Grid 每次訓練用 50 個平行環境跑 48 小時,所以 36-bus 以上不實際。建議:

- **環境**:`l2rpn_case14_sandbox`,搭配 `lightsim2grid` 後端加速。
- **任務**:拓撲控制(離散動作),並把動作縮減到 50–200 個。
- **演算法**:DQN(Double/Dueling)、PPO、離散版 SAC 三種,以 CleanRL 或 Stable-Baselines3 實作。
- **對照組**:Do-Nothing agent,以及用 `obs.simulate()` 的貪婪 agent。
- **實驗設計**:每個演算法跑「原版」與「加 idle + 重連啟發式」兩種,多個 seed,在未見過的時間序列上評估存活率。

若時間有餘,可擇一延伸:

- **模仿學習預訓練 + PPO**:最可能明顯提升成績。
- **連續動作的再調度任務**:可多比較 TD3,演算法種類更多。
- **MAPPO 多 agent**:實作成本最高。

### 需要決定的事

- 助教是否指定了環境或電網規模?若必須做 36-bus 或 118-bus,訓練預算與方法都要重新規劃。
- 評分看的是最終成績、演算法數量,還是分析報告?這會決定該往「多演算法比較」還是「單一方法衝高分」投入。

### 參考來源

- [Grid2Op documentation](https://grid2op.readthedocs.io/en/latest/)
- [Grid2Op available environments](https://grid2op.readthedocs.io/en/latest/available_envs.html)
- [Grid2Op Gymnasium compatibility](https://grid2op.readthedocs.io/en/latest/gym.html)
- [Learning to run a Power Network Challenge: a Retrospective Analysis (PMLR 133)](https://proceedings.mlr.press/v133/marot21a.html)
- [RL2Grid (arXiv 2503.23101)](https://arxiv.org/abs/2503.23101) · [程式碼](https://github.com/emarche/RL2Grid)
- [MARL2Grid-TR (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/file/d9a7358e7778a9c1facbfe53cb26e459-Paper-Conference.pdf)
- [Optimizing Power Grid Topologies with RL: A Survey (arXiv 2504.08210)](https://arxiv.org/html/2504.08210v1)
- [L2RPN NeurIPS 2020 PPO Solution](https://github.com/AsprinChina/L2RPN_NIPS_2020_a_PPO_Solution)
- [Curriculum Based RL of Grid Topology Controllers (arXiv 2112.09996)](https://arxiv.org/abs/2112.09996)
- [Multi-Agent RL for Power Grid Topology Optimization (arXiv 2310.02605)](https://arxiv.org/pdf/2310.02605)
- [Managing power grids through topology actions: rule-based vs RL agents (Energy and AI)](https://www.sciencedirect.com/science/article/pii/S2666546823000484)
- [Hierarchical RL for Power Network Topology Control (arXiv 2311.02129)](https://arxiv.org/pdf/2311.02129)

---

## 使用者提問

> 你可以匯出一份這個對話的紀錄給我

## 回覆

已匯出本檔案。
