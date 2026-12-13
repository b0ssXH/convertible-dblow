# =============================================================================
# 未来函数自检：故意做一次「错的」回测，看结果会不会明显变好
# 运行：python backtest/leak_test.py
# =============================================================================
import pandas as pd
from pathlib import Path

from core import perf, positions

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_parquet(ROOT / "data/raw/510300.parquet")
df["date"] = pd.to_datetime(df["date"])
px = df.set_index("date")["close"].sort_index()
ret = px.pct_change().fillna(0)

# 双均线信号，和 toy_ma.py 完全一致
ma20 = px.rolling(20).mean()
ma60 = px.rolling(60).mean()
sig = (ma20 > ma60).astype(float).to_frame("x")

# 正确：信号平移一天，今天收盘出信号 → 明天持仓
pos_ok = positions(sig, shift=1)["x"]
nav_ok = (1 + pos_ok * ret).cumprod()

# 错误：当天就用当天信号，等于「收盘价一出来就立刻成交」
nav_leak = (1 + sig["x"] * ret).cumprod()

ok_r, leak_r = perf(nav_ok), perf(nav_leak)
print("正确 :", ok_r)
print("泄漏 :", leak_r)

gap = leak_r["年化收益"] - ok_r["年化收益"]
print(f"\n年化差距: {gap:+.2%}")

# 判定顺序：先看方向，再看幅度
# 方向对（泄漏更赚）说明框架接对了；幅度大说明未来函数影响大
if gap <= 0:
    print("自检失败：泄漏版没有更赚，说明 pos 没真正作用到收益上")
    print("          去查 pos 和 ret 的 index 是否对齐")
elif gap < 0.01:
    print("可疑：差距不到 1 个百分点，未来函数影响偏小，建议再查一遍")
else:
    print("自检通过：泄漏版明显更赚，说明框架确实用到了未来信息")
    print("          记住这个差距 —— 这就是不做 shift(1) 会让你虚增的收益")
