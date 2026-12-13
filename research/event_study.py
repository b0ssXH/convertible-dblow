# =============================================================================
# 事件研究：把「下修公告 / 强赎公告」前后 30 天的超额收益对齐求平均
# 用来回答：条款博弈的钱是不是真的、在哪个窗口能赚到
# =============================================================================
import numpy as np
import pandas as pd

PRE, POST = 10, 20       # 事件窗口：公告前 10 天 到 公告后 20 天


def abnormal_returns(px: pd.DataFrame, bench: pd.Series) -> pd.DataFrame:
    """计算每只债相对基准的超额收益（AR）。

    参数
    ----
    px : DataFrame
        宽表，index 日期，columns 是转债代码。
    bench : Series
        基准指数收盘价（这里用中证转债指数）。

    返回
    ----
    DataFrame
        与 px 同形状，值是「个券收益 − 基准收益」。

    说明
    ----
    严格的事件研究要用市场模型（回归估 alpha/beta）再算异常收益。
    这里用最简单的「市场调整模型」：直接减基准收益。对转债这种
    与指数高度相关的品种，误差可以接受，报告里说明即可。
    """
    r = px.pct_change()
    b = bench.pct_change().reindex(r.index)
    return r.sub(b, axis=0)


def car_curve(ar: pd.DataFrame, events: pd.DataFrame, return_curves: bool = False,
              pre: int = PRE):
    """把所有事件的 AR 对齐后求平均，再累加成 CAR。

    参数
    ----
    ar : DataFrame
        abnormal_returns() 的输出。
    events : DataFrame
        事件表，需含 code（转债代码）和 event_date（公告日）两列。

    返回
    ----
    Series
        index 是相对天数（−pre … +POST），值是平均累计异常收益。
        若 return_curves=True，额外返回 (n_events × n_days) 的矩阵。
        pre 默认 10（主研究窗口）；取 30 时可复现「事前 30 天分解」。

    对齐逻辑
    -------
    对每个事件找到公告日在 ar 里的位置 i，取 [i-10, i+20] 这一段；
    把所有事件的这一段摞成矩阵，按列求均值，再逐日累加。
    """
    curves = []
    for _, e in events.iterrows():
        if e["code"] not in ar.columns:
            continue
        try:
            i = ar.index.get_loc(e["event_date"])     # 公告日在时间轴上的位置
        except KeyError:
            continue                                  # 当天不是交易日，跳过
        if i < pre or i + POST >= len(ar):
            continue                                  # 窗口越界，跳过
        curves.append(ar.iloc[i - pre:i + POST + 1][e["code"]].values)

    if not curves:
        empty = pd.Series(dtype=float)
        return (empty, np.empty((0, pre + POST + 1))) if return_curves else empty

    arr = np.vstack(curves)                  # 行 = 事件，列 = 相对天数
    car = np.cumsum(np.nanmean(arr, axis=0))  # 先按列平均，再累加
    out = pd.Series(car, index=range(-pre, POST + 1))
    # return_curves=True 时把原始矩阵也返回，供 t 检验使用
    return (out, arr) if return_curves else out
