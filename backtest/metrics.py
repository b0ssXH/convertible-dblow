# =============================================================================
# 完整绩效指标：在 core.perf 的基础上加「分年、回撤区间、月度胜率」
# 面试官问「你策略回撤什么时候发生的」，答案就在 drawdown_table 里
# =============================================================================
import numpy as np
import pandas as pd

TD = 252        # 一年交易日数


def yearly_returns(nav: pd.Series) -> pd.Series:
    """按自然年切分，算每年的收益率。

    参数
    ----
    nav : Series
        净值序列，index 是交易日。

    返回
    ----
    Series
        index 是年份末日期，值是当年收益率（小数）。
    """
    y = nav.resample("YE").last()
    r = y.pct_change()
    r.iloc[0] = y.iloc[0] / nav.iloc[0] - 1      # 第一年没有「上一年末」，单独算
    return r.round(4)


def drawdown_table(nav: pd.Series, top: int = 3) -> pd.DataFrame:
    """找出最深的几段回撤，输出起止日期和持续天数。

    参数
    ----
    nav : Series
        净值序列。
    top : int，默认 3
        返回回撤最深的几段。

    返回
    ----
    DataFrame，列：开始 / 结束 / 最大回撤 / 持续天数。

    原理
    ----
    先算每日的「水下深度」= 净值 / 历史最高 − 1，它 ≤ 0。
    深度从 0 变负的那一刻是回撤起点，回到 0 的那一刻是终点。
    """
    dd = nav / nav.cummax() - 1
    rows, in_dd = [], False
    for dt, v in dd.items():
        if v < 0 and not in_dd:
            start, in_dd = dt, True
        elif v == 0 and in_dd:
            seg = dd.loc[start:dt]
            rows.append({"开始": start, "结束": dt,
                         "最大回撤": round(seg.min(), 4),
                         "持续天数": (dt - start).days})
            in_dd = False
    return pd.DataFrame(rows).nsmallest(top, "最大回撤")


def full_report(nav: pd.Series, ret: pd.Series, rf: float = 0.015) -> dict:
    """一次性输出 6 个核心指标。

    参数
    ----
    nav : Series
        净值序列。
    ret : Series
        日收益序列，用于算波动和月度胜率。
    rf : float，默认 0.015
        年化无风险利率。

    返回
    ----
    dict，键：年化收益 / 年化波动 / 最大回撤 / Sharpe / Calmar / 月度胜率。
    """
    ann = nav.iloc[-1] ** (TD / len(nav)) - 1
    vol = ret.std() * np.sqrt(TD)
    mdd = (nav / nav.cummax() - 1).min()
    # 月度胜率：每月收益大于 0 的月份占比
    monthly = ret.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    return {
        "年化收益": round(ann, 4),
        "年化波动": round(vol, 4),
        "最大回撤": round(mdd, 4),
        "Sharpe": round((ann - rf) / vol, 3),
        "Calmar": round(ann / abs(mdd), 3),
        "月度胜率": round((monthly > 0).mean(), 3),
    }
