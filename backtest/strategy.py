# =============================================================================
# 双低策略回测：月末出信号，次月首个交易日调仓，等权持有前 N 只
# =============================================================================
import numpy as np
import pandas as pd


def month_ends(dates) -> list:
    """找出每个月的最后一个交易日。

    参数
    ----
    dates : DatetimeIndex
        全部交易日。

    返回
    ----
    list
        每个月最后一天的日期列表，用于决定「哪天生成信号」。
    """
    s = pd.Series(dates, index=dates)
    return s.groupby([dates.year, dates.month]).max().tolist()


def rebalance_dates(dates, freq: str = "M") -> list:
    """按频率生成调仓日。

    参数
    ----
    dates : DatetimeIndex
        全部交易日。
    freq : str，默认 "M"
        "W" 每周、 "2W" 每两周、 "M" 每月。

    返回
    ----
    list
        调仓日列表（每个区间的最后一个交易日）。
    """
    if freq == "M":
        return month_ends(dates)
    rule = {"W": "W-MON", "2W": "2W-MON"}.get(freq)
    if rule is None:
        raise ValueError(f"freq 只能是 W / 2W / M，收到 {freq!r}")
    s = pd.Series(dates, index=dates)
    return s.resample(rule).max().dropna().tolist()


def run(p: pd.DataFrame, universe: dict, n: int = 30, freq: str = "M",
        max_price: float = None, max_premium: float = None,
        return_weights: bool = False):
    """跑一遍双低轮动回测。

    参数
    ----
    p : DataFrame
        因子面板，需含 date / symbol / close / dblow。
    universe : dict
        可投池，{日期: [代码, ...]}，由 factors.universe.build_universe 生成。
    n : int，默认 30
        每期持仓数量。越小越集中、波动越大；越大越接近指数。
    freq : str，默认 "M"
        调仓频率，W / 2W / M。
    max_price : float | None
        价格上限，None 表示不限。
    max_premium : float | None
        溢价率上限（小数），None 表示不限。

    返回
    ----
    Series
        净值曲线，index 是交易日，起始值 1。

    时序逻辑（很重要）
    -----------------
    调仓日收盘后 → 用当天数据算双低值 → 选出前 N 只 → 次日开盘成交。
    代码里体现为权重矩阵先 ffill，再 shift(1) 乘收益。
    """
    px = p.pivot(index="date", columns="symbol", values="close").sort_index()
    dl = p.pivot(index="date", columns="symbol", values="dblow").reindex(px.index)
    pm = p.pivot(index="date", columns="symbol", values="premium").reindex(px.index) \
        if "premium" in p.columns else None
    dates = px.index

    # 权重矩阵：全是 NaN，只在调仓日填值，其余日子靠 ffill 延续
    w = pd.DataFrame(np.nan, index=dates, columns=px.columns)
    for d in rebalance_dates(dates, freq):
        # 当天的可投池：双低值非空 + 通过价格/溢价率过滤
        pool = []
        for s in universe.get(d, []):
            if pd.isna(dl.loc[d].get(s)):
                continue
            if max_price is not None and px.loc[d].get(s) > max_price:
                continue
            if max_premium is not None and pm is not None \
                    and pm.loc[d].get(s) > max_premium:
                continue
            pool.append(s)
        if not pool:
            continue
        pick = dl.loc[d, pool].nsmallest(n).index      # 取双低值最小的 n 只
        w.loc[d, pick] = 1.0 / len(pick)               # 等权

    w = w.ffill().fillna(0)          # 调仓日之间保持持仓不变
    ret = px.pct_change().fillna(0)
    port = (w.shift(1) * ret).sum(axis=1)   # shift(1)：信号次日才生效
    nav = (1 + port).cumprod()
    # D5 归因需要权重矩阵，按需返回
    if return_weights:
        return nav, w
    return nav
