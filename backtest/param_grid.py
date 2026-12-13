# =============================================================================
# 参数网格：把「持仓数」和「调仓频率」所有组合跑一遍，看策略稳不稳
# 好策略在参数空间里是一整片高原，不是一根针
# =============================================================================
import itertools

import pandas as pd

from core import perf
from strategy import run


def grid_search(p, universe, ns=(10, 20, 30), freqs=("W", "2W", "M")):
    """遍历参数组合，返回每组的表现。

    参数
    ----
    p : DataFrame
        因子面板。
    universe : dict
        可投池。
    ns : tuple，默认 (10, 20, 30)
        持仓数量的候选值。
    freqs : tuple，默认 ("W", "2W", "M")
        调仓频率：W = 每周，2W = 双周，M = 每月。

    返回
    ----
    DataFrame，每行一组参数，列：持仓数 / 调仓频率 / 年化 / 最大回撤 / Calmar。
    """
    rows = []
    for n, f in itertools.product(ns, freqs):        # 笛卡尔积，3×3 = 9 组
        nav = run(p, universe, n=n, freq=f)
        r = perf(nav)
        rows.append({"持仓数": n, "调仓频率": f,
                     "年化": r["年化收益"], "最大回撤": r["最大回撤"],
                     "Calmar": r["Calmar"]})
    return pd.DataFrame(rows)


# res = grid_search(p, universe)
# pivot = res.pivot(index="持仓数", columns="调仓频率", values="Calmar")
# print(pivot.round(2))
