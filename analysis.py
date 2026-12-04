"""
病媒蚊藥劑感受性測試的劑量-反應分析流程

做的事情：
1. 讀資料、做品質管制（敏感品系是否全死）
2. 依「有資訊的濃度數」判斷每組資料的可靠度
3. 用 probit 模型估計 LC50、LC95 與 95% 信賴區間（含異質性校正與 g 值檢查）
4. 資料不足的組別，只報 LC 落在哪兩個濃度之間
5. 用 logit 模型重算一次，檢查結果穩不穩定
6. 合併所有資料，估計房間大小與年份的效應
7. 存成 CSV，並畫兩張圖
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, logistic, chi2, t as t_dist
import matplotlib
matplotlib.use("Agg")                      # 不開視窗，直接存成圖檔
import matplotlib.pyplot as plt

pd.set_option("display.width", 200)        # 終端機印表格時不要把欄位省略成 ...
pd.set_option("display.max_columns", 20)


# =====================================================================
# 0. 設定（換藥劑、換資料時只改這裡）
# =====================================================================
CHEMICAL = "洛必寧"                                              # 藥劑名稱
BASE = Path(__file__).resolve().parent                           # 這支程式所在的資料夾
REAL_DATA = BASE.parent / "private_data" / f"{CHEMICAL}(高雄).xlsx"   # 真實資料（放在專案外面，不公開）
SAMPLE_DATA = BASE / "data" / "sample_data.xlsx"                 # 模擬資料（公開，讓別人能執行）
DATA_FILE = REAL_DATA if REAL_DATA.exists() else SAMPLE_DATA     # 有真實資料就用，沒有就用模擬資料
OUT_DIR = BASE / "results"                                       # 結果存放的資料夾

ROOM_INFO = {"A": ("大", 14), "B": ("大", 14), "C": ("小", 9)}   # 房間：大小、噴藥秒數
Z_CI = 1.96                                                      # 95% 信賴區間用的 z 值
EXAMPLE_DISTRICT = "三民區"                                       # 圖 2 要畫的區


# =====================================================================
# 1. 讀資料與品質管制
# =====================================================================
print("使用資料：", "真實資料" if DATA_FILE == REAL_DATA else "模擬資料（非真實測試結果）", "→", DATA_FILE.name)
df = pd.read_excel(DATA_FILE)
df["test_date"] = pd.to_datetime(df["test_date"], errors="coerce")
df["chemical"] = CHEMICAL
df["room_size"] = df["room"].map(lambda r: ROOM_INFO[r][0])
df["spray_sec"] = df["room"].map(lambda r: ROOM_INFO[r][1])
# 同一天、同一層樓、同一個房間的那一次噴藥，算一個「噴藥事件」
df["spray_event"] = (df["test_date"].dt.strftime("%Y-%m-%d") + "_" +
                     df["floor"].astype(str) + "_" + df["room"].astype(str))

field = df[df["strain"] == "野外品系"].copy()        # 野外品系：分析對象
sensitive = df[df["strain"] == "敏感品系"].copy()    # 敏感品系：只做品質管制
YEARS = sorted(int(y) for y in field["year"].unique())    # 資料裡有哪些年份
Y0, Y1 = YEARS[0], YEARS[-1]                              # 比較最早與最晚的兩年
DOSES = sorted(int(d) for d in field["dose"].unique())    # 資料裡有哪些稀釋倍數

print("藥劑:", CHEMICAL, "｜年份:", YEARS, "｜稀釋倍數:", DOSES)
print("資料列數:", len(df), "｜缺日期的列數:", int(df["test_date"].isna().sum()))
sens_mort = sensitive["n_dead_24h"] / sensitive["n_total"]
print("敏感品系最低死亡率:", round(float(sens_mort.min()), 3),
      "｜未達 100% 的杯數:", int((sens_mort < 1).sum()))


# =====================================================================
# 2. 可靠度：每組有幾個濃度的死亡率介於 0% 和 100% 之間
# =====================================================================
def reliability(n_partial):
    """有資訊的濃度數 → 可靠度等級"""
    if n_partial <= 1:
        return "無法估計"
    if n_partial == 2:
        return "薄弱"
    return "可信"


# 把三個房間合併，算每個「區 × 年 × 濃度」的死亡率
cell = (field.groupby(["district", "year", "dose"])
             .agg(n_dead=("n_dead_24h", "sum"), n_total=("n_total", "sum"))
             .reset_index())
cell["mort"] = cell["n_dead"] / cell["n_total"]
cell["partial"] = (cell["mort"] > 0) & (cell["mort"] < 1)

flags = (cell.groupby(["district", "year"])["partial"].sum()
             .reset_index(name="n_partial"))
flags["reliability"] = flags["n_partial"].apply(reliability)
print("\n可靠度分布:")
print(flags["reliability"].value_counts())


# =====================================================================
# 3. 劑量-反應模型
# =====================================================================
def fit_dose_response(g, link="probit"):
    """g：某一區、某一年的資料（每列是一杯）。回傳 LC50、LC95 與信賴區間。"""
    link_obj = sm.families.links.Probit() if link == "probit" else sm.families.links.Logit()
    quantile = norm.ppf if link == "probit" else logistic.ppf

    log_conc = np.log10(1 / g["dose"].values)            # 稀釋倍數 → 濃度的對數
    X = sm.add_constant(log_conc)
    y = np.column_stack([g["n_dead_24h"], g["n_total"] - g["n_dead_24h"]])   # (死, 活)

    result = sm.GLM(y, X, family=sm.families.Binomial(link=link_obj)).fit()
    a, b = result.params                     # 直線的起點 a 與斜率 b
    cov = np.asarray(result.cov_params())    # a、b 的不確定程度

    # 異質性校正（Finney 的標準做法）：
    # 三個房間的死亡率若差得比「純隨機」還多（卡方檢定 p < 0.05），
    # 就把不確定程度放大 h 倍，並改用 t 分布，信賴區間會變寬。
    pearson, df_resid = result.pearson_chi2, result.df_resid
    het_p = chi2.sf(pearson, df_resid)
    if het_p < 0.05:
        h = pearson / df_resid
        cov = cov * h
        crit = t_dist.ppf(0.975, df_resid)
    else:
        h, crit = 1.0, Z_CI
    # g 值：斜率本身不確定時，信賴區間不可信（g ≥ 0.5 就不要相信那個區間）
    g_value = crit**2 * cov[1, 1] / b**2

    dmin, dmax = g["dose"].min(), g["dose"].max()
    out = {}
    for p, name in ((0.50, "LC50"), (0.95, "LC95")):
        z = quantile(p)                      # 死亡率 p 對應的 probit（或 logit）值
        x_p = (z - a) / b                    # 解 z = a + b·x，得到濃度的對數
        grad = np.array([-1 / b, -x_p / b])  # delta 法：LC 對 a、b 的敏感度
        se = np.sqrt(grad @ cov @ grad)      # x_p 的標準誤
        lo, hi = x_p - crit * se, x_p + crit * se
        out[name] = 1 / 10**x_p              # 換回稀釋倍數
        out[name + "_low"] = 1 / 10**hi      # 注意：濃度越高 → 稀釋倍數越小，所以上下界對調
        out[name + "_high"] = 1 / 10**lo
        out[name + "_in_range"] = bool(dmin <= out[name] <= dmax)   # 有沒有落在測試範圍內
    out["intercept"] = a
    out["slope"] = b
    out["aic"] = result.aic
    out["chi2_per_df"] = pearson / df_resid  # 約 1 代表適配合理
    out["het_p"] = het_p                     # < 0.05 代表有異質性，已校正
    out["het_factor"] = h                    # 不確定程度放大的倍數（1 = 沒校正）
    out["g"] = g_value                       # ≥ 0.5：信賴區間不可信
    return out


def bracket(mort_by_dose, target):
    """資料不足時，只回答「LC 落在哪兩個稀釋倍數之間」。
    mort_by_dose：以稀釋倍數為索引的死亡率；target：0.5 或 0.95"""
    doses = sorted(mort_by_dose.index)       # 由濃到稀
    if mort_by_dose[doses[-1]] >= target:    # 最稀的都達標 → LC 比最稀的還稀
        return f"> {doses[-1]}"
    if mort_by_dose[doses[0]] < target:      # 最濃的都沒達標 → LC 比最濃的還濃
        return f"< {doses[0]}"
    last_reached = doses[0]
    for d in doses:
        if mort_by_dose[d] >= target:
            last_reached = d
        else:
            return f"{last_reached} ~ {d}"
    return f"> {doses[-1]}"


# =====================================================================
# 4. 每一區、每一年各算一次
# =====================================================================
rows = []
for (district, year), g in field.groupby(["district", "year"]):
    n_partial = int(flags.query("district == @district and year == @year")["n_partial"].iloc[0])
    row = {"district": district, "year": int(year), "chemical": CHEMICAL,
           "n_partial": n_partial, "reliability": reliability(n_partial)}

    if n_partial >= 2:
        probit = fit_dose_response(g, "probit")
        logit = fit_dose_response(g, "logit")
        row.update(probit)
        for name in ("LC50", "LC95"):
            note = "實測" if probit[name + "_in_range"] else "外插(超出測試範圍)"
            if probit["g"] >= 0.5:
                note += "；信賴區間不可信(g≥0.5)"
            row[name + "_note"] = note
            row[name + "_logit"] = logit[name]
        row["aic_logit"] = logit["aic"]
    else:
        mort = cell.query("district == @district and year == @year").set_index("dose")["mort"]
        row["LC50_range"] = bracket(mort, 0.50)
        row["LC95_range"] = bracket(mort, 0.95)
        row["LC50_note"] = row["LC95_note"] = "無法估計(僅報區間)"
    rows.append(row)

lc_table = pd.DataFrame(rows).sort_values(["district", "year"]).reset_index(drop=True)

print("\n===== LC 結果表（完整欄位請看 results/lc_table.csv）=====")
show_cols = ["district", "year", "reliability", "LC50", "LC50_note",
             "LC95", "LC95_low", "LC95_high", "LC95_note", "LC50_range", "LC95_range"]
show_cols = [c for c in show_cols if c in lc_table.columns]   # 沒有「無法估計」的組別時，區間欄位不存在
print(lc_table[show_cols].round(1))
n_het = int((lc_table.get("het_factor", pd.Series(dtype=float)) > 1).sum())
print(f"\n有異質性、已放寬信賴區間的組數：{n_het}（het_factor > 1）")


# =====================================================================
# 5. probit 與 logit 的比較（只比「實測」的 LC，外插值不比）
# =====================================================================
print("\n===== probit 與 logit 的比較（只比較「實測」的 LC，外插值不比）=====")
fitted = lc_table[lc_table["LC50"].notna()] if "LC50" in lc_table else lc_table.iloc[0:0]
for name in ("LC95", "LC50"):
    ok = fitted[fitted[name + "_in_range"].astype(bool)]
    if len(ok):
        diff = (ok[name + "_logit"] / ok[name] - 1).abs().max() * 100
        print(f"{name}：{len(ok)} 組，logit 與 probit 的最大差距 {diff:.1f}%")
n_probit_better = int((fitted["aic"] < fitted["aic_logit"]).sum())
print(f"AIC 較小的模型（probit / logit）各有幾組: {n_probit_better} / {len(fitted) - n_probit_better}")


# =====================================================================
# 6. 敏感度分析：合併所有資料，估計房間大小與年份的效應
# =====================================================================
print("\n===== 敏感度分析（probit，群聚穩健標準誤）=====")
sens = field.copy()
sens["log_conc"] = np.log10(1 / sens["dose"])
sens["small_room"] = (sens["room_size"] == "小").astype(float)
sens["later_year"] = (sens["year"] == Y1).astype(float)
dummies = pd.get_dummies(sens["district"], prefix="d", drop_first=True, dtype=float)
X = sm.add_constant(pd.concat([sens[["log_conc", "small_room", "later_year"]], dummies], axis=1))
y = np.column_stack([sens["n_dead_24h"], sens["n_total"] - sens["n_dead_24h"]])
groups = pd.factorize(sens["spray_event"])[0]
pooled = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.Probit())).fit(
    cov_type="cluster", cov_kwds={"groups": groups})
slope = pooled.params["log_conc"]
for var, label in (("small_room", "小房間（對大房間）"), ("later_year", f"{Y1} 年（對 {Y0} 年）")):
    coef, se = pooled.params[var], pooled.bse[var]
    factor = 10 ** (coef / slope)            # 這個效應相當於把濃度乘以幾倍
    print(f"{label}: 係數 {coef:.3f}（SE {se:.3f}），相當於濃度乘以 {factor:.2f} 倍")
print("註：年份效應與兩個噴藥日的條件無法分開（每年只有一個噴藥日）。")


# =====================================================================
# 7. 存檔
# =====================================================================
OUT_DIR.mkdir(exist_ok=True)
lc_table.to_csv(OUT_DIR / "lc_table.csv", index=False, encoding="utf-8-sig")
flags.to_csv(OUT_DIR / "reliability_flags.csv", index=False, encoding="utf-8-sig")


# =====================================================================
# 8. 畫圖
# =====================================================================
SURFACE, INK, INK2, GRID, LINK = "#fcfcfb", "#1f2328", "#57606a", "#e6e8eb", "#b8c0c8"
C0, C1 = "#5598e7", "#104281"            # 較早的年份淺藍、較晚的年份深藍
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def style_axes(ax):
    """讓座標軸、格線低調一點，資料才是主角"""
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def parse_range(text):
    """把 "160 ~ 320" 變成 (160, 320)；不是這種格式就回傳 None"""
    if isinstance(text, str) and "~" in text:
        lo, hi = text.split("~")
        return float(lo), float(hi)
    return None


def plot_lc95_by_district(table, path):
    """圖 1：每一區兩個年份的 LC95 與信賴區間"""
    by_district = {d: {int(r["year"]): r for _, r in g.iterrows()} for d, g in table.groupby("district")}
    order = sorted(by_district, key=lambda d: by_district[d].get(Y1, {}).get("LC95", np.nan)
                   if Y1 in by_district[d] else np.nan)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(order) + 1.8), facecolor=SURFACE)
    style_axes(ax)
    n_pairs = n_lower = 0
    lows, highs = [], []
    for y, d in enumerate(order):
        pts = {}
        for year, color, dy in ((Y0, C0, -0.13), (Y1, C1, 0.13)):
            r = by_district[d].get(year)
            if r is None:
                continue
            if pd.notna(r.get("LC95")):
                ax.plot([r["LC95_low"], r["LC95_high"]], [y + dy] * 2, color=color, lw=1.6, zorder=2)
                solid = str(r["LC95_note"]) == "實測" and r["reliability"] == "可信"   # 可信、實測、g < 0.5
                ax.plot(r["LC95"], y + dy, "o", ms=9, color=color, zorder=3,
                        markerfacecolor=color if solid else SURFACE,   # 空心 = 薄弱、外插或區間不可信
                        markeredgecolor=SURFACE if solid else color, markeredgewidth=1.5 if solid else 2)
                lows.append(r["LC95_low"]); highs.append(r["LC95_high"])
                pts[year] = r["LC95"]
            else:
                rng = parse_range(r.get("LC95_range"))
                if rng:
                    ax.plot(rng, [y + dy] * 2, color=color, lw=7, alpha=0.3, solid_capstyle="butt", zorder=2)
                    ax.text(rng[1] * 1.08, y + dy, f"僅能界定 {rng[0]:.0f}~{rng[1]:.0f}",
                            va="center", fontsize=8, color=INK2)
                    lows.append(rng[0]); highs.append(rng[1] * 1.6)
        if len(pts) == 2:
            ax.plot([pts[Y0], pts[Y1]], [y - 0.13, y + 0.13], color=LINK, lw=1, zorder=1)
            n_pairs += 1
            n_lower += pts[Y1] < pts[Y0]
    ax.set_xscale("log")
    left, right = min(lows) * 0.8, max(highs) * 1.2       # 依資料決定範圍，誤差線不會被切掉
    nice = (10, 20, 30, 50, 80, 100, 150, 200, 300, 500, 800, 1000, 1500, 2000, 3000, 5000)
    ticks = [x for x in nice if left <= x <= right]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(x) for x in ticks])
    ax.minorticks_off()
    ax.set_xlim(left, right)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=10, color=INK)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("LC95（稀釋倍數，越大代表越稀的藥就能達到 95% 死亡率）", fontsize=9, color=INK2)
    if n_lower * 2 >= n_pairs:      # 標題寫多數區的方向
        title = f"{n_pairs} 個區中有 {n_lower} 個區的 LC95 在 {Y1} 年低於 {Y0} 年（需要較濃的藥）"
    else:
        title = f"{n_pairs} 個區中有 {n_pairs - n_lower} 個區的 LC95 在 {Y1} 年高於 {Y0} 年（較稀的藥就有效）"
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=26)
    handles = [plt.Line2D([0], [0], marker="o", color=c, lw=1.6, ms=8, markeredgecolor=SURFACE, label=f"{y} 年")
               for c, y in ((C0, Y0), (C1, Y1))]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False,
              fontsize=9, labelcolor=INK2, borderaxespad=0.2)       # 放在標題下方，不壓到資料
    fig.text(0.01, 0.01,
             "稀釋倍數越大代表藥越稀；點：LC95 估計值，橫線：95% 信賴區間。\n"
             "空心點：資料薄弱、外插值或信賴區間不可信（g 值 0.5 以上）；淺色粗條：資料不足、只能界定範圍。\n"
             f"藥劑：{CHEMICAL}。年份與噴藥日無法分開（每年只有一個噴藥日）。",
             fontsize=8, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.12, right=0.97, top=0.90, bottom=0.19)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_dose_response(field_data, table, district, path):
    """圖 2：某一區兩個年份的劑量-反應曲線"""
    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    style_axes(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    lo_x, hi_x = DOSES[0] * 0.7, DOSES[-1] * 1.4             # 比測試範圍稍寬一點
    xs = np.logspace(np.log10(lo_x), np.log10(hi_x), 300)    # 要畫曲線的稀釋倍數範圍
    lc50, lc_text = {}, {}
    for year, color in ((Y0, C0), (Y1, C1)):
        g = field_data[(field_data["district"] == district) & (field_data["year"] == year)]
        if g.empty:
            continue
        pooled_mort = g.groupby("dose")[["n_dead_24h", "n_total"]].sum()
        ax.plot(pooled_mort.index, pooled_mort["n_dead_24h"] / pooled_mort["n_total"] * 100, "o",
                color=color, ms=7, markeredgecolor=SURFACE, zorder=3)
        fit = table[(table["district"] == district) & (table["year"] == year)].iloc[0]
        if pd.isna(fit.get("intercept", np.nan)):
            continue
        curve = norm.cdf(fit["intercept"] + fit["slope"] * np.log10(1 / xs)) * 100
        ax.plot(xs, curve, color=color, lw=2.2, zorder=2)
        parts = []
        for name, p in (("LC50", 50), ("LC95", 95)):
            if fit[name + "_in_range"]:                       # 只標示實測的 LC
                ax.plot(fit[name], p, "o", ms=9, mfc=SURFACE, mec=color, mew=2, zorder=4)
                parts.append(f"{name} {fit[name]:.0f}")
        lc_text[year] = "、".join(parts)                      # 數值寫在圖例，避免壓到曲線
        if fit["LC50_in_range"]:
            lc50[year] = fit["LC50"]
    ax.set_xscale("log")
    ax.set_xticks(DOSES)
    ax.set_xticklabels([str(d) for d in DOSES])
    ax.minorticks_off()
    ax.set_xlim(hi_x, lo_x)                                   # 反轉：越往右藥越濃
    ax.set_ylim(-3, 103)
    ax.set_ylabel("24 小時死亡率（%）", fontsize=9, color=INK2)
    ax.set_xlabel("稀釋倍數（越往右藥越濃）", fontsize=9, color=INK2)
    ratio = lc50[Y0] / lc50[Y1] if (Y0 in lc50 and Y1 in lc50) else None
    if ratio and ratio > 1.05:
        title = f"{district}：{Y1} 年需要約 {ratio:.1f} 倍的濃度，才能殺死一半的蚊子"
    elif ratio and ratio < 0.95:
        title = f"{district}：{Y1} 年只需約 {ratio:.2f} 倍的濃度，就能殺死一半的蚊子"
    else:
        title = f"{district}：{Y0} 與 {Y1} 年的劑量-反應曲線"
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    handles = [plt.Line2D([0], [0], marker="o", color=c, lw=2.2, ms=8, markeredgecolor=SURFACE,
                          label=f"{y} 年（{lc_text[y]}）" if lc_text.get(y) else f"{y} 年")
               for c, y in ((C0, Y0), (C1, Y1))]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9, labelcolor=INK2)
    fig.text(0.01, 0.01, "點：三個房間合併後的觀察死亡率；曲線：probit 擬合；"
             "空心圓：LC50、LC95（稀釋倍數，只標示實測值，數值見圖例）。",
             fontsize=8, color=INK2, va="bottom")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.9, bottom=0.17)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


plot_lc95_by_district(lc_table, OUT_DIR / "fig1_lc95_by_district.png")
if EXAMPLE_DISTRICT in set(field["district"]):
    plot_dose_response(field, lc_table, EXAMPLE_DISTRICT, OUT_DIR / "fig2_dose_response.png")
print("\n完成。結果存在：", OUT_DIR)
