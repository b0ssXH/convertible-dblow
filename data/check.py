# =============================================================================
# D1 验收自检：对应 Excel 里的三条验收标准，跑一次出结论
#   ① 日线落库   行数 ≥ 50 万，日期覆盖 2018 至今
#   ② 字段齐全   至少含 date / symbol / open / high / low / close / volume
#   ③ 公式正确   手算转股价值与溢价率，与数据源对得上
# 运行：python data/check.py
# =============================================================================
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

results = []          # 收集每条验收的结论，最后统一打印


def record(name, ok, detail):
    results.append((name, ok, detail))
    print(f"  [{'通过' if ok else '不通过'}] {name} — {detail}")


# =============================================================================
# ① 日线落库
# =============================================================================
print("\n① 日线落库")
px = pd.read_parquet(ROOT / "data/raw/cov_daily.parquet")
px["date"] = pd.to_datetime(px["date"])

n_row = len(px)
d_min, d_max = px["date"].min(), px["date"].max()
n_sym = px["symbol"].nunique()
n_dup = int(px.duplicated(["date", "symbol"]).sum())

print(f"     行数 {n_row:,} / 标的 {n_sym} 只 / {d_min.date()} → {d_max.date()}")
record("行数 ≥ 50 万", n_row >= 500_000, f"实际 {n_row:,}")
record("覆盖 2018 年至今", d_min <= pd.Timestamp("2018-01-01"),
       f"最早 {d_min.date()}")
record("无重复 (date, symbol)", n_dup == 0, f"重复 {n_dup} 行")

# =============================================================================
# ② 字段齐全
# =============================================================================
print("\n② 字段齐全")
required = ["date", "symbol", "open", "high", "low", "close", "volume"]
missing = [c for c in required if c not in px.columns]
print(f"     实际列: {list(px.columns)}")
record("必需字段齐全", not missing, f"缺 {missing}" if missing else "7 列都在")

# 顺带看缺失率，全 0 才说明没有整列空值
na = px[["open", "high", "low", "close"]].isna().mean().sum()
record("价格列无缺失", na == 0, f"缺失率合计 {na:.4%}")

# =============================================================================
# ③ 公式正确：拿 3 只券，手算 vs 数据源
# =============================================================================
# 逻辑：数据源自己带了「转股价值」「转股溢价率」两列，
# 我们用「转股价」「正股价」「债现价」按公式重算一遍，
# 两个结果对得上，说明你理解对了公式，也说明数据没被污染。
print("\n③ 公式正确（手算 vs 数据源）")

basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
cols = ["债券代码", "债券简称", "正股价", "转股价", "债现价", "转股价值", "转股溢价率"]
d = basic[cols].dropna()
d = d[(d["转股价"] > 0) & (d["正股价"] > 0) & (d["债现价"] > 0)]

# 取首、中、尾三只，保证不是同一时期的券
picks = d.iloc[[0, len(d) // 2, -1]]

header = f"{'简称':<8}{'转股价':>8}{'正股价':>8}{'债现价':>8}{'手算转股价值':>12}{'源转股价值':>11}{'手算溢价率':>10}{'源溢价率':>9}"
print("     " + header)

all_ok = True
for _, r in picks.iterrows():
    # 公式一：转股价值 = 100 / 转股价 × 正股价
    conv = 100.0 / r["转股价"] * r["正股价"]
    # 公式二：溢价率 = 债现价 / 转股价值 − 1
    prem = (r["债现价"] / conv - 1) * 100

    ok_conv = abs(conv - r["转股价值"]) < 0.01
    ok_prem = abs(prem - r["转股溢价率"]) < 0.01
    all_ok &= ok_conv and ok_prem

    print(f"     {str(r['债券简称']):<8}{r['转股价']:>8.2f}{r['正股价']:>8.2f}"
          f"{r['债现价']:>8.2f}{conv:>12.4f}{r['转股价值']:>11.4f}"
          f"{prem:>9.2f}%{r['转股溢价率']:>8.2f}%")

    # 把算术过程写出来，方便拿计算器复核
    print(f"       转股价值 = 100 ÷ {r['转股价']:.2f} × {r['正股价']:.2f} = {conv:.4f}")
    print(f"       溢价率   = {r['债现价']:.2f} ÷ {conv:.4f} − 1 = {prem:.2f}%")

record("3 只券公式一致", all_ok, "手算与数据源差异 < 0.01")

# =============================================================================
# 汇总
# =============================================================================
print("\n" + "=" * 60)
failed = [r for r in results if not r[1]]
if failed:
    print(f"验收未通过 {len(failed)} 项：")
    for name, _ok, detail in failed:
        print(f"  ✗ {name}：{detail}")
else:
    print(f"验收全部通过（{len(results)} 项）—— D1 完成，可以进 D2")

# =============================================================================
# 附：每月在市转债数量
# =============================================================================
cnt = px.groupby(px["date"].dt.to_period("M"))["symbol"].nunique()
cnt.index = cnt.index.to_timestamp()      # PeriodIndex 转时间轴，横轴才按日期排

fig, ax = plt.subplots(figsize=(10, 4))
cnt.plot(ax=ax)
ax.set_title("每月在市转债数量")
ax.set_ylabel("只数")
ax.set_xlabel("")
fig.tight_layout()
fig.savefig(REPORTS / "count_by_month.png", dpi=150)
print("\n图已存 reports/count_by_month.png")
