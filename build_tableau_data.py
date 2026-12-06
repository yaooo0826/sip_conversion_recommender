"""
產出 Tableau Dashboard 用的彙總資料(放在 repo 根目錄執行:python build_tableau_data.py)

輸出到 outputs/tableau/:
1. tableau_customers.csv        客戶層級,分析母體 7,717 人,一人一列
2. tableau_gains.csv            Gains 曲線,三種排序方式 × 每 1% 接觸比例
3. tableau_recommendations.csv  推薦結果長表,接觸名單 951 人 × 核心/衛星

排序與評估口徑沿用 06_KPI量化試算.ipynb:
- 名單評估用 out-of-fold 分數 ev_score_oof = p_convert_oof × sip,避免模型看過答案
- 接觸名單 = 可推薦客戶 4,755 人中 ev_score_oof 前 951 人(實際轉化 183 人)
- 規則基準 = 只依 12 個月平均活存餘額排序(實際轉化 156 人)

兩份 951 人名單,不要混用:
- 「接觸名單」是 06 notebook 用 OOF 分數(模型沒看過該客戶)排出來的評估名單,
  KPI 與 Gains 曲線用它,因為評估不能用看過答案的分數。
- 「推薦名單」是 04 notebook 用完整模型排出來的實際執行名單(contact_list.csv 的 in_top20),
  推薦商品與預估手續費用它,因為上線時會用全部資料訓練的模型。
- 兩份重疊 916 人;轉化人數分別是 183(評估)與 182(執行)。
"""
import os
import re

import numpy as np
import pandas as pd

TOP_N = 951
# 費率係數 = 12 × 申購費率 + 6.5 × 經理費率,與 06 notebook 的 fee_by_product 一致
FEE_FACTOR_FUND = 12 * 0.015 + 6.5 * 0.015    # 0.2775
FEE_FACTOR_ETF = 12 * 0.001 + 6.5 * 0.004     # 0.038
ETF_IDS = {"P03", "P05", "P09"}
OUT = os.path.join("outputs", "tableau")
os.makedirs(OUT, exist_ok=True)

# ---------- 讀取 ----------
profile = pd.read_csv("data_cleaned/client_profile_cleaned.csv")
deposit = pd.read_csv("data_cleaned/deposit_balance_cleaned.csv")
card = pd.read_csv("data_cleaned/card_transactions_cleaned.csv")
app = pd.read_csv("data_cleaned/app_engagement_cleaned.csv")
scores = pd.read_csv("outputs/propensity_scores.csv")
contact = pd.read_csv("outputs/contact_list.csv")
recs = pd.read_csv("outputs/recommendations.csv")
catalog = pd.read_csv("data_cleaned/product_catalog_cleaned.csv")

# ---------- 1. 客戶層級表 ----------
avg_balance = deposit.groupby("customer_id")["checking_balance"].mean().rename("avg_balance_12m")
dominant_mcc = (card.groupby(["customer_id", "mcc_category"])["transaction_amount"].sum()
                .groupby("customer_id").idxmax().str[1].rename("主要消費類別"))
app_users = set(app["customer_id"])

cust = (scores[["customer_id", "y", "p_convert_oof"]]
        .merge(profile[["customer_id", "kyc_risk_rating", "income_tier", "tenure_months"]], on="customer_id", how="left")
        .merge(avg_balance, on="customer_id", how="left")
        .merge(dominant_mcc, on="customer_id", how="left")
        .merge(contact[["customer_id", "sip", "in_top20"]], on="customer_id", how="left"))

cust["主要消費類別"] = cust["主要消費類別"].fillna("無刷卡紀錄")
cust["是否轉化"] = cust["y"]
cust["活存四分位"] = pd.qcut(cust["avg_balance_12m"], 4, labels=["Q1(最低25%)", "Q2", "Q3", "Q4(最高25%)"]).astype(str)
cust["往來5年以上"] = np.where(cust["tenure_months"] >= 60, "是", "否")
cust["有App理財點擊"] = np.where(cust["customer_id"].isin(app_users), "有", "無")
cust["可推薦客戶"] = np.where(cust["sip"].notna(), "是", "否")   # 閒置資金達門檻、有推薦扣款金額

# 名單排序(只在可推薦客戶裡排)
elig = cust["sip"].notna()
cust.loc[elig, "ev_score_oof"] = cust.loc[elig, "p_convert_oof"] * cust.loc[elig, "sip"]
cust.loc[elig, "名單排名"] = cust.loc[elig, "ev_score_oof"].rank(ascending=False, method="first")
cust.loc[elig, "規則排名"] = cust.loc[elig, "avg_balance_12m"].rank(ascending=False, method="first")
cust["接觸名單"] = np.where(cust["名單排名"] <= TOP_N, "是", "否")        # 評估名單(OOF 排序,06)
cust["推薦名單"] = np.where(cust["in_top20"] == 1, "是", "否")           # 執行名單(完整模型排序,04)
cust["規則名單"] = np.where(cust["規則排名"] <= TOP_N, "是", "否")
# 預估年手續費:依推薦商品的實際費率(與 06 notebook 相同),同分客戶取候選商品的平均費率
def fee_factor(product_field):
    ids = re.findall(r"P\d{2}", str(product_field)) if pd.notna(product_field) else []
    if not ids:
        return 0.0
    return float(np.mean([FEE_FACTOR_ETF if p in ETF_IDS else FEE_FACTOR_FUND for p in ids]))

fee = (recs["core_amount"] * recs["core_product"].map(fee_factor)
       + recs["satellite_amount"] * recs["satellite_product"].map(fee_factor))
fee = pd.Series(fee.to_numpy(), index=recs["customer_id"]).rename("預估年手續費_若轉化")
cust = cust.merge(fee, on="customer_id", how="left")   # 只有推薦名單 951 人有值,其餘留空

cust_out = cust[["customer_id", "是否轉化", "kyc_risk_rating", "income_tier", "主要消費類別", "活存四分位",
                 "avg_balance_12m", "往來5年以上", "有App理財點擊", "可推薦客戶", "sip", "p_convert_oof",
                 "ev_score_oof", "名單排名", "接觸名單", "推薦名單", "規則排名", "規則名單", "預估年手續費_若轉化"]]
cust_out = cust_out.rename(columns={"kyc_risk_rating": "KYC風險等級", "income_tier": "收入級距",
                                    "avg_balance_12m": "平均活存餘額_12個月", "sip": "推薦月扣款",
                                    "p_convert_oof": "轉化機率_oof", "ev_score_oof": "期望價值分數_oof"})
cust_out = cust_out.round({"平均活存餘額_12個月": 0, "轉化機率_oof": 4, "期望價值分數_oof": 1, "預估年手續費_若轉化": 0})
cust_out.to_csv(os.path.join(OUT, "tableau_customers.csv"), index=False, encoding="utf-8-sig")

# ---------- 2. Gains 曲線 ----------
e = cust[elig].copy()
total_conv = e["y"].sum()
n = len(e)
rows = []
for method, rank_col in [("模型名單(期望價值)", "名單排名"), ("規則名單(只看活存餘額)", "規則排名")]:
    ordered = e.sort_values(rank_col)["y"].to_numpy()
    cum = np.cumsum(ordered)
    for pct in range(0, 101):
        k = int(round(n * pct / 100))
        rows.append({"排序方式": method, "接觸比例": pct / 100, "接觸人數": k,
                     "抓到的轉化者比例": (cum[k - 1] / total_conv) if k > 0 else 0.0})
for pct in range(0, 101):
    rows.append({"排序方式": "隨機名單", "接觸比例": pct / 100, "接觸人數": int(round(n * pct / 100)),
                 "抓到的轉化者比例": pct / 100})
gains = pd.DataFrame(rows).round({"抓到的轉化者比例": 4})
gains.to_csv(os.path.join(OUT, "tableau_gains.csv"), index=False, encoding="utf-8-sig")

# ---------- 3. 推薦結果長表 ----------
name_map = catalog.set_index("product_id")
def slot_rows(slot, pid, pname, amount_col, reason_col):
    d = recs[["customer_id", "kyc_risk_rating", "sip", pid, pname, amount_col, reason_col]].copy()
    d.columns = ["customer_id", "KYC風險等級", "月扣款", "商品代碼", "商品名稱", "配置金額", "推薦理由"]
    d["配置角色"] = slot
    return d[d["配置金額"] > 0]

long = pd.concat([slot_rows("核心", "core_product", "core_product_name", "core_amount", "core_reason"),
                  slot_rows("衛星", "satellite_product", "satellite_product_name", "satellite_amount", "satellite_reason")])
is_tie = long["商品代碼"].str.contains("／")
long.loc[is_tie, "商品名稱"] = "同分(多檔擇一)"
long["資產類別"] = long["商品代碼"].map(name_map["asset_class"]).fillna("多檔擇一")
long["商品風險等級"] = long["商品代碼"].map(name_map["risk_rating"])
long = long.merge(cust[["customer_id", "y"]].rename(columns={"y": "是否轉化"}), on="customer_id", how="left")
long.to_csv(os.path.join(OUT, "tableau_recommendations.csv"), index=False, encoding="utf-8-sig")

# ---------- 驗算:要跟 README / 06 notebook 的數字對得上 ----------
top = e[e["名單排名"] <= TOP_N]
rule = e[e["規則排名"] <= TOP_N]
base_rate = total_conv / n
assert len(cust) == 7717 and n == 4755
assert top["y"].sum() == 183, top["y"].sum()
assert rule["y"].sum() == 156, rule["y"].sum()
assert recs["customer_id"].nunique() == TOP_N
avg_fee = cust["預估年手續費_若轉化"].mean()
assert cust["預估年手續費_若轉化"].notna().sum() == TOP_N
assert round(avg_fee) == 1360, avg_fee
assert (cust["推薦名單"] == "是").sum() == TOP_N
assert (cust.loc[cust["預估年手續費_若轉化"].notna(), "推薦名單"] == "是").all()
overlap = ((cust["接觸名單"] == "是") & (cust["推薦名單"] == "是")).sum()
assert overlap == 916, overlap
q = cust.groupby("活存四分位")["y"].mean()
print(f"分析母體 {len(cust):,} 人;可推薦客戶 {n:,} 人;整體轉化率 {base_rate:.2%}")
print(f"接觸名單 {TOP_N} 人:轉化 {top['y'].sum()} 人,Lift {top['y'].mean() / base_rate:.2f},捕獲率 {top['y'].sum() / total_conv:.1%}")
print(f"規則名單:轉化 {rule['y'].sum()} 人;隨機期望 {TOP_N * base_rate:.1f} 人")
print(f"活存 Q4/Q1 轉化率倍數:{q['Q4(最高25%)'] / q['Q1(最低25%)']:.1f}")
print(f"推薦長表 {len(long):,} 列(核心 {(long['配置角色'] == '核心').sum()}、衛星 {(long['配置角色'] == '衛星').sum()})")
