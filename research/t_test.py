# =============================================================================
# 对 CAR 做显著性检验：这个超额是真有效，还是样本太小碰巧看起来有效
# =============================================================================
import numpy as np
import pandas as pd
from scipy import stats

PRE, POST = 10, 20


def test_car(curves: np.ndarray) -> dict:
    """对每个事件的窗口末 CAR 做单样本 t 检验（原假设：均值 = 0）。

    参数
    ----
    curves : ndarray, shape (n_events, n_days)
        car_curve() 内部那个对齐后的矩阵，每行一个事件。

    返回
    ----
    dict：样本数 / 平均 CAR / 中位数 / t 值 / p 值 / 显著（p<0.05）。

    前提假设
    -------
    ① 各事件相互独立 —— 同一时期的多个事件其实相关，严格做法要聚类；
    ② CAR 近似正态 —— 样本少于 30 时 t 检验不可靠。
    这两条在报告里要主动承认，别假装不存在。
    """
    # 用 nansum：窗口内个别交易日停牌会留下 NaN，
    # 直接用 sum 会让整行变 NaN，所有统计量都成 nan
    final = np.nansum(curves, axis=1)           # 每个事件的窗口累计超额
    final = final[np.isfinite(final)]
    t, p = stats.ttest_1samp(final, 0.0)        # 单样本检验：均值是否为 0
    return {
        "样本数": int(len(final)),
        "平均 CAR": round(float(np.nanmean(final)), 4),
        "中位数": round(float(np.median(final)), 4),
        "t 值": round(float(t), 3),
        "p 值": round(float(p), 4),
        # 注意返回布尔值，不要返回 "是"/"否" 字符串——
        # 字符串里连 "否" 都是真值，调用方 if res["显著"] 会判错
        "显著": bool(p < 0.05),
    }


# 分组用法：按事件日当天溢价率中位数拆成高低两组，各跑一次 test_car。
# 预期：强赎公告后，高溢价组的 CAR 显著为负。
