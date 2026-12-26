# 定期定額轉化預測與商品推薦

> 以金控為情境：在行銷資源有限的前提下，找出該優先接觸哪些尚未理財的存款戶與卡戶、推薦什麼樣的定期定額組合，以及如何驗證這個策略能提升手續費收入。

![客戶篩選漏斗圖：9,000 位客戶，篩出 7,717 位還沒有理財商品的客戶、4,755 位有 12,000 元以上可以投資的客戶，最後選出 951 位優先接觸客戶](images/funnel.png)

**Summary**

Using simulated data for 9,000 bank customers, this project ranks non-investing deposit and credit-card customers by their expected fee value for starting a regular investment plan (SIP) in funds or ETFs, then recommends a KYC-compliant core–satellite portfolio to each. Contacting the top 20% of eligible customers (951 people) reaches 47% of customers who convert, 2.36 times the efficiency of a random list (out-of-fold evaluation). Recommendations are drawn only from products allowed by each customer's KYC level, enforced by an assert check. Because the labels represent conversion without marketing, the incremental effect of marketing is framed as a scenario and left to an A/B test.

## 重點結果

- 在可推薦客戶（4,755 人）中，依期望價值排序接觸前 20%（951 人），可以找到 **47.2%** 的轉化客戶，名單轉化率 19.2%，是隨機名單的 **2.36 倍**。不建模、只依活存餘額排序是 2.01 倍（156 位轉化），所以建模多找到 **27 位**轉化者。這是用 out-of-fold 分數實測的結果，這裡的轉化是沒有行銷介入的自然轉化。
- 951 位客戶都拿到符合自己 KYC 等級的核心＋衛星定期定額組合；推薦只會從客戶 KYC 允許的商品中挑選，程式用 assert 檢查。
- 行銷每讓轉化率相對提升 10%，第一年約新增 **18 位**轉化客戶、**2.5 萬元**手續費和 **189 萬元** AUM 流入，約等於每接觸 1,000 人多帶來 1.5 萬元手續費（相較隨機名單）。提升幅度是情境假設，實際數字要用 A/B 測試量測。

## 互動 Dashboard

[![Tableau Dashboard](images/dashboard.png)](https://public.tableau.com/views/_17964640349830/1_1?:language=zh-TW&:display_count=n&:origin=viz_share_link)

用 Tableau Public 呈現名單成效、轉化訊號與推薦結構，可依 KYC 風險等級篩選。[開啟互動版](https://public.tableau.com/views/_17964640349830/1_1?:language=zh-TW&:display_count=n&:origin=viz_share_link)

## 商業問題與專案定位

**商業問題**：在行銷資源有限的情況下，面對持有信用卡或活存、但尚未理財的既有客戶，應該優先接觸誰、推薦什麼符合 KYC 的定期定額組合，以及如何驗證這個策略能提升財富管理與投信的手續費收入？

**專案定位**：資料是模擬的，所以本專案不宣稱證明了「未理財客戶有投資需求」。轉化標籤由設定的公式產生，模型學到的規律只是把這些設定重現出來。這個專案能展示的是不依賴這個假設的部分：資源有限時怎麼排出優先接觸的名單、怎麼做出符合 KYC 規範的推薦與配置，以及怎麼設計 A/B 測試驗證核心假設。文中的分析結論都只代表模擬資料裡的結果，不是對真實客戶的發現。

## 流程

| 步驟 | 要回答的問題 | 方法 | 產出 | notebook |
| --- | --- | --- | --- | --- |
| 資料清洗 | 資料可以信任嗎？ | 處理缺值、重複列、哨兵值，補齊月份後線性插值 | `data_cleaned/` 的清洗後資料表 | [01_資料清洗](01_資料清洗.ipynb) |
| EDA | 哪些客戶特徵和轉化有關？ | 分組轉化率與 8 個問題的檢查 | 特徵設計的依據 | [02_EDA](02_EDA.ipynb) |
| 轉化傾向模型 | 每位客戶開始定期定額的機率？ | 邏輯迴歸（9 個特徵），5-fold 取得 out-of-fold 分數 | `outputs/propensity_scores.csv` | [03_轉化傾向模型](03_轉化傾向模型.ipynb) |
| 期望價值排序 | 考慮收入後，該優先接觸誰？ | 期望價值 = 轉化機率 × 月扣款 × 手續費係數，取可推薦客戶的前 20% | 接觸名單 951 人（`outputs/contact_list.csv`） | [04_期望價值排序](04_期望價值排序.ipynb) |
| 內容過濾推薦 | 該推薦什麼組合、扣多少？ | 依 KYC 過濾商品，用消費輪廓和商品權重算 cosine 相似度，配置核心＋衛星 | `outputs/recommendations.csv` | [05_內容過濾推薦](05_內容過濾推薦.ipynb) |
| KPI 量化試算 | 換算成多少效率與收入？ | Lift 與 bootstrap、依推薦商品計算手續費、行銷相對提升情境 | 名單效率、每人年手續費、情境推估 | [06_KPI量化試算](06_KPI量化試算.ipynb) |

## 資料

資料是模擬的：9,000 位客戶的主檔、逐月活存餘額、逐月信用卡消費、逐月 App 瀏覽紀錄、9 檔理財商品目錄，另有一張轉化標籤表。

9,000 人中，還沒有持有理財商品的 7,717 人是分析母體（轉化率 6.7%）；其中扣掉 3 個月緊急預備金後，可投資閒置資金 ≥ 12,000 元的 4,755 人是可推薦客戶。

特徵只用 2026/08 以前的資料，標籤是 2026/09–2026/11 這三個月內有沒有開始定期定額，兩段時間分開，避免模型用到未來的資訊。

各特徵的觀察期間不同：活存餘額為 2025/08～2026/07 共 12 個月，信用卡消費與 App 瀏覽為 2026/03～2026/08 共 6 個月。

## 我的判斷與 AI 分工

推薦投資之前，我先替每位客戶留 3 個月的緊急備用金，扣掉後還有閒錢的人才會進到推薦名單。

我原本以為收入高的人更可能投資。做 EDA 時拿活存相近的客戶來比，發現收入高低看不出明顯差別，放進模型後 AUC 也沒有變好，所以最後沒有放收入。

核心和衛星的比例是我參考理財網站後設定的。保守型能承受的風險低，所以不配衛星；穩健型是 80:20，積極型是 70:30。衛星金額不到 1,000 元時，就只配核心。

有些做法是 AI 建議，我弄懂後才採用：

- 用邏輯迴歸，因為看得到每個特徵加減多少分，能解釋客戶為什麼排在前面。這版還沒有和其他模型比較。
- 用 5-fold 交叉驗證，因為轉化者只有 520 人，只切一次 70:30，分數容易隨切法晃動。
- 先聯絡前 20% 的客戶，把理財專員的時間留給期望價值高的人，其他人用 App 推播。20% 是憑直覺設的，實際要看專員能聯絡多少人。

資料清洗的程式主要是我自己寫的，卡住時請 AI 提示步驟；後來精簡 notebook 時，由 AI 協助合併重複的程式。EDA 的問題由我設計，EDA 和之後的程式、模擬資料的生成程式由 AI 撰寫，決策和解讀由我負責。

## 如何確保結果正確

結果用以下三項驗證：

1. Bootstrap：期望價值排序比機率排序多收的預估手續費是 +10.1%，重抽 2,000 次（seed 42，先依 customer_id 排序）的 95% 區間是 +3.3%～+16.5%，不包含 0（[06](06_KPI量化試算.ipynb)）。
2. AUC 理論上限：用全部 7,717 位客戶的生成機率算出上限 0.729，模型的 OOF AUC 是 0.716（達上限的 94%），沒有超過上限（[03](03_轉化傾向模型.ipynb)）。
3. 交付名單 = 評估名單：接觸名單和評估用的名單都是 OOF 期望價值排序的前 951 人，04 用 assert 檢查（[04](04_期望價值排序.ipynb)）。

## 主要假設

只列會影響數字的假設，細節在各 notebook 開頭的參數區。

| 假設 | 設定 | 依據 |
| --- | --- | --- |
| 建議月扣款 | （平均活存餘額 − 3 個月刷卡支出）÷ 12，無條件捨去到千元，上限 10,000 元 | 無條件捨去才能保證一年扣款不超過可投資閒置資金 |
| 推薦門檻 | 可投資閒置資金 ≥ 12,000 元（最低月扣款 1,000 元） | 參考證券商 ETF 定期定額門檻；基金門檻可能較高，統一用 1,000 元 |
| 申購費率 | 基金 1.5%、ETF 0.1% | 基金取牌告 3% 與網路 5 折之間；ETF 取券商牌告 0.1425% 打折後略高的值 |
| 經理費率 | 基金 1.5%、ETF 0.4% | 基金取股票型下限；ETF 沒有直接來源，可能高估 |
| 計算期間 | 只算轉化後第一年，年平均累積資產 = 月扣款 × 6.5 | 與扣款規則一致，不假設續扣率與投資報酬 |
| 行銷相對提升 | 10%／20%／30% 三個情境 | 沒有資料依據，以敏感度分析呈現，實際值用 A/B 測試量測 |

## 限制

- 標籤是沒有行銷介入的自然轉化，模型找得到會轉化的人，但無法證明行銷有效，需要用 A/B 測試量測；951 人分成兩組，每組約 475 人，只能偵測約 40% 以上的相對提升。
- 沒有購買紀錄，無法評估推薦準不準，只檢查合規與覆蓋。
- 資料是模擬的，分布參考國外資料集，點擊行為也是模擬的，不一定反映台灣金融市場。
- ETF 經理費率 0.4% 沒有直接來源，可能高估；它只影響 KPI 的手續費金額，不影響名單與推薦結果。
- 收入只算第一年且是毛收入，低估定期定額的長期價值，也沒有扣除接觸成本。
- 核心推薦大多是全球市值型 ETF，個人化程度低；商品權重約半數依業務直覺設定。
- 收入高的客戶轉化率較高，但拿活存相近的客戶來比，就看不出明顯差別，所以收入沒有放進模型。這個結果只適用於這份模擬資料：13 筆異常的收入讓公式裡的收入加分幾乎沒有作用，真實客戶不一定如此。

## 專案結構與執行方式

```
├── README.md
├── requirements.txt           # 套件版本
├── 01_資料清洗.ipynb
├── 02_EDA.ipynb
├── 03_轉化傾向模型.ipynb
├── 04_期望價值排序.ipynb
├── 05_內容過濾推薦.ipynb
├── 06_KPI量化試算.ipynb
├── build_tableau_data.py      # 產出 Tableau Dashboard 用的彙總資料
├── data_raw/                  # 原始模擬資料（含髒資料）
├── data_cleaned/              # 清洗後的資料
├── outputs/                   # 模型評分、接觸名單、推薦結果
│   └── tableau/               # Dashboard 用的三張 CSV（客戶層級、Gains 曲線、推薦長表）
├── data_generation/           # 模擬資料的生成程式；分析 notebook 不 import，只在對答案時讀取 true_prob.csv
└── images/                    # README 用的圖片
```

**執行方式**：依編號順序執行 notebook（02 EDA 可以獨立執行）。06 之後在根目錄執行 `python build_tableau_data.py`，會依 `outputs/` 的評分與推薦結果產出 `outputs/tableau/` 下的三張 CSV，供 Tableau 使用；腳本最後會用 assert 檢查人數與轉化人數和 notebook 一致。在 Google Colab 執行時，第一個 code cell 會自動安裝中文字型；在本機執行前，先用 `pip install -r requirements.txt` 安裝套件。

**執行環境**：本機 Windows（Python 3.12.3）、pandas 2.2.2、NumPy 1.26.4、scikit-learn 1.5.0、statsmodels 0.15.0、SciPy 1.13.1、Matplotlib 3.8.4、imbalanced-learn 0.12.3。

## 作者

- 姓名：黎光耀
- Email：a36901031@gmail.com
- LinkedIn：https://www.linkedin.com/in/kuang-yao-li-156397169/
