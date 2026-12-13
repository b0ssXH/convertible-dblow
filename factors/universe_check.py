# =============================================================================
# 可投池体检：先看每条规则各剔掉多少，再画池子数量曲线判断形状对不对
# 运行：python factors/universe_check.py
# 产出：终端剔除统计 + reports/universe_size.png
# =============================================================================
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from universe import build_universe, clean_rating, redeem_codes_from

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Microsoft YaHei", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
px = pd.read_parquet(ROOT / "data/raw/cov_daily.parquet")
redeem = pd.read_parquet(ROOT / "data/raw/redeem.parquet")

basic["债券代码"] = basic["债券代码"].astype(str)
# 必须先转 datetime，否则和上市时间比较会报类型错
px["date"] = pd.to_datetime(px["date"])
dates = sorted(px["date"].unique())

# ---- 逐条统计剔除数量，任何一条异常都说明字段理解错了 ----------------------
print("全样本        :", len(basic))                              # 应约 1068
print("缺上市时间    :", basic["上市时间"].isna().sum())
print("规模 < 2 亿   :", (basic["发行规模"].fillna(0) < 2).sum())   # 单位是亿元
print("评级分布      :", clean_rating(basic["信用评级"]).value_counts().head(5).to_dict())

# 注意：这张表是全市场「强赎状态表」，不是「已强赎名单」
# 整列剔除会把几乎所有在交易的债删光，池子变空且不报错
redeem_codes = redeem_codes_from(redeem)
print("全表条数      :", len(redeem), "（含未触发强赎的）")
print("已公告强赎    :", len(redeem_codes))

# ---- 生成池子并看形状 ------------------------------------------------------
uni = build_universe(dates, basic, redeem_codes)
size = pd.Series({d: len(v) for d, v in uni.items()}).sort_index()

print("池子大小      :", size.iloc[0], "→", size.iloc[-1])

fig, ax = plt.subplots(figsize=(11, 4))
size.plot(ax=ax)
ax.set_title("每日可投转债数量")
ax.set_ylabel("只数")
ax.set_xlabel("")
fig.tight_layout()
fig.savefig(REPORTS / "universe_size.png", dpi=150)
print("图已存 reports/universe_size.png")

# 合理形状：2018 年几十只 → 2022 年后 400 只以上
# 如果一开始就是 400+，说明你在用今天的名单回测历史（幸存者偏差）
