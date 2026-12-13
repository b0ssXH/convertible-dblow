# =============================================================================
# 五分组检验：把全市场按双低值从小到大分成 5 档，各档单独跑一遍
# 如果收益随档位单调递减（双低越高越差），说明因子是真的有效
# 运行位置：项目根目录下 python factors/quintile.py
# =============================================================================
import numpy as np
import pandas as pd


def month_ends(dates) -> list:
    """每个月最后一个交易日。

    参数
    ----
    dates : DatetimeIndex
        全部交易日。

    返回
    ----
    list，用于决定哪天生成信号。

    说明
    ----
    这里自带一份，不从 backtest 里 import —— 否则从 factors/ 目录直接
    运行脚本时会因为找不到 backtest 包而报 ImportError。
    """
    s = pd.Series(dates, index=dates)
    return s.groupby([dates.year, dates.month]).max().tolist()


def quintile_nav(p: pd.DataFrame, universe: dict, q: int = 5,
                 n_per: int = 20) -> pd.DataFrame:
    """按双低值分层回测。

    参数
    ----
    p : DataFrame
        因子面板，含 date / symbol / close / dblow。
    universe : dict
        可投池，{日期: [代码, ...]}。
    q : int，默认 5
        分几组。Q1 是双低值最低（最便宜）的一组，Q5 最高。
    n_per : int，默认 20
        每组最少多少只券才参与。池子太小的月份直接跳过，
        避免某组只有 3 只券、结果被个别标的带偏。

    返回
    ----
    DataFrame，列名 Q1…Q5，每列一条净值曲线。

    读图方法
    -------
    五条线应基本单调。若 Q1 和 Q2 缠绕、Q4 和 Q5 互换，说明因子在中段
    失效，或极值组被少数标的污染。
    """
    px = p.pivot(index="date", columns="symbol", values="close").sort_index()
    dl = p.pivot(index="date", columns="symbol", values="dblow").reindex(px.index)
    ret = px.pct_change().fillna(0)

    w = {i: pd.DataFrame(np.nan, index=px.index, columns=px.columns)
         for i in range(q)}

    for d in month_ends(px.index):
        pool = [s for s in universe.get(d, []) if pd.notna(dl.loc[d].get(s))]
        if len(pool) < q * n_per:
            continue
        rank = dl.loc[d, pool].rank(method="first")     # 1 = 双低值最小
        for i in range(q):
            lo = rank[(rank > i * len(pool) / q) &
                      (rank <= (i + 1) * len(pool) / q)].index
            w[i].loc[d, lo] = 1.0 / len(lo)

    out = {}
    for i in range(q):
        wi = w[i].ffill().fillna(0)
        out[f"Q{i + 1}"] = (1 + (wi.shift(1) * ret).sum(axis=1)).cumprod()
    return pd.DataFrame(out)


# 用法：先构造 p 和 universe（见 D4），然后
#   navs = quintile_nav(p, uni)
#   print(navs.iloc[-1])        # 五组的累计净值，应该递减
