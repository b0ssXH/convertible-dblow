# =============================================================================
# 给动量加一道「绝对动量」闸门：所有资产动量都 < 0 时，切到国债躲一躲
# =============================================================================
import numpy as np
import pandas as pd

SAFE = "511010"        # 国债 ETF，当避风港用


def run_with_abs(px, lookback: int = 20, top: int = 3):
    """带绝对动量过滤的动量轮动。

    参数
    ----
    px : DataFrame
        宽表，index 日期，columns 是 ETF 代码。
    lookback : int，默认 20
        动量回看窗口（交易日）。
    top : int，默认 3
        持有几只。

    返回
    ----
    (nav, weights) 二元组，同 run_momentum。

    与纯动量的差别
    -------------
    纯动量永远满仓，哪怕全市场都在跌。这里多一个判断：如果所有候选
    动量都为负，就全仓国债。代价是牛市初期可能踏空，好处是熊市回撤
    显著变小。
    """
    mom = px / px.shift(lookback) - 1
    ret = px.pct_change().fillna(0)
    sig_dates = px.groupby([px.index.year, px.index.month]).apply(
        lambda g: g.index[-1]).values

    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in sig_dates:
        m = mom.loc[d].dropna()
        pick = m[m > 0].nlargest(top).index       # 只在上涨的资产里选
        if len(pick) == 0:
            pick = [SAFE]                         # 全在跌，躲进国债
        w.loc[d, pick] = 1.0 / len(pick)

    w = w.ffill().fillna(0)
    nav = (1 + (w.shift(1) * ret).sum(axis=1)).cumprod()
    return nav, w
