# =============================================================================
# 把策略净值和「中证转债指数」画在一张图上，同起点归一化
# 运行：python backtest/compare_bench.py
# =============================================================================
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import akshare as ak
from pathlib import Path

from core import perf

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ---- 拉基准：中证转债指数 000832（列名 date / close）-----------------------
idx = ak.index_zh_daily_sina(symbol="sh000832")
idx["date"] = pd.to_datetime(idx["date"])
bench = idx.set_index("date")["close"].sort_index()
bench = bench / bench.iloc[0]          # 归一到 1

# ---- 读策略净值 -------------------------------------------------------------
nav = pd.read_parquet(ROOT / "data/clean/dblow_nav.parquet")["nav"]
nav = nav / nav.iloc[0]

print("策略:", perf(nav))
print("基准:", perf(bench))

fig, ax = plt.subplots(figsize=(11, 4.5))
nav.plot(ax=ax, label="双低策略")
bench.plot(ax=ax, label="中证转债指数")
ax.legend()
ax.set_title("双低策略 vs 中证转债指数")
fig.tight_layout()
fig.savefig(REPORTS / "dblow_nav.png", dpi=150)
print("图已存 reports/dblow_nav.png")
