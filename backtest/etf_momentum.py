# =============================================================================
# ETF 跨资产动量：每月末选出过去 20 日涨得最好的 3 只，等权持有下个月
# 运行：python backtest/etf_momentum.py
# =============================================================================
import numpy as np
import pandas as pd
from pathlib import Path

from core import perf

ROOT = Path(__file__).resolve().parents[1]


def load_pool(codes) -> pd.DataFrame:
    """读取并合并多只 ETF 的收盘价。

    参数
    ----
    codes : list[str]
        ETF 代码，对应 data/raw/etf_{code}.parquet。

    返回
    ----
    DataFrame，index 日期，每列一只 ETF，已 ffill 处理停牌日。

    为什么要 ffill
    -------------
    不同 ETF 的交易日历略有差异（尤其跨境 ETF），不填充会产生大量 NaN，
    动量算出来全是空值。
    """
    frames = []
    for c in codes:
        d = pd.read_parquet(ROOT / f"data/raw/{c}.parquet")
        d["date"] = pd.to_datetime(d["date"])
        frames.append(d.set_index("date")["close"].rename(c))
    return pd.concat(frames, axis=1).sort_index().ffill()


def run_momentum(px: pd.DataFrame, lookback: int = 20, top: int = 3):
    """跑动量轮动。

    参数
    ----
    px : DataFrame
        宽表，index 日期，columns 是 ETF 代码。
    lookback : int，默认 20
        动量回看窗口（交易日）。20 ≈ 一个月。
    top : int，默认 3
        持有几只。

    返回
    ----
    (nav, weights)：净值 Series + 每日权重 DataFrame（算换手用）。
    """
    mom = px / px.shift(lookback) - 1        # 区间收益率就是最简单的动量
    ret = px.pct_change().fillna(0)

    sig_dates = px.groupby([px.index.year, px.index.month]).apply(
        lambda g: g.index[-1]).values        # 每月最后一个交易日

    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in sig_dates:
        pick = mom.loc[d].dropna().nlargest(top).index
        if len(pick):
            w.loc[d, pick] = 1.0 / len(pick)

    w = w.ffill().fillna(0)
    port = (w.shift(1) * ret).sum(axis=1)    # 次日生效
    return (1 + port).cumprod(), w
