# =============================================================================
# 同一套动量信号，三档权重各跑一遍，看风险平价到底值多少钱
# 输出一张对比表 + 三条净值，最后一句话结论
# =============================================================================
import numpy as np
import pandas as pd

from core import perf
from etf_momentum import load_pool
from weights import eq_weights, inv_vol_weights, erc_weights

POOL = ["510300", "510500", "512100", "159915",
        "510880", "518880", "511010", "513100"]
px = load_pool(POOL)
ret = px.pct_change().fillna(0)
mom = px / px.shift(20) - 1

sig_dates = px.groupby([px.index.year, px.index.month]).apply(
    lambda g: g.index[-1]).values

rows, navs = [], {}
for mode in ("等权", "逆波动", "风险平价"):
    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in sig_dates:
        pick = mom.loc[d].dropna().nlargest(3).index      # 选券逻辑三档完全相同
        if mode == "等权":
            ww = eq_weights(pick)
        elif mode == "逆波动":
            ww = inv_vol_weights(ret.loc[:d, pick])       # 只用到 d 为止的数据
        else:
            # 用最近 120 日协方差，年化（×252）后再算 ERC
            cov = ret.loc[:d, pick].tail(120).cov().values * 252
            ww = pd.Series(erc_weights(cov), index=pick)
        w.loc[d, pick] = ww

    w = w.ffill().fillna(0)
    nav = (1 + (w.shift(1) * ret).sum(axis=1)).cumprod()
    navs[mode] = nav
    rows.append({"权重": mode, **perf(nav)})

print(pd.DataFrame(rows)[["权重", "年化收益", "最大回撤", "Calmar"]])

# 结论模板：
# 「风险平价把最大回撤从 A% 降到 B%，年化从 X% 降到 Y%，
#   Calmar 从 P 提升到 Q —— 对小资金来说回撤比收益更重要。」
