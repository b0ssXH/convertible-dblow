# =============================================================================
# 回测基础组件：宽表转换 / 绩效计算 / 持仓生成
# 这个文件被后面所有策略 import，所以只放最通用的东西
# =============================================================================
import time
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252        # 一年交易日数，年化换算用


def to_wide(df: pd.DataFrame, value: str = "close") -> pd.DataFrame:
    """长表转宽表：行是日期，列是标的代码。

    参数
    ----
    df : DataFrame
        长表，至少含 date、symbol 两列。
    value : str，默认 "close"
        要铺到宽表里的字段名，比如改成 "volume" 就是成交额宽表。

    返回
    ----
    DataFrame
        index 为日期，columns 为 symbol，值为 value 列。
    """
    w = df.pivot(index="date", columns="symbol", values=value)
    return w.sort_index()


def perf(nav: pd.Series, rf: float = 0.015) -> dict:
    """从净值序列算 6 个核心绩效指标。

    参数
    ----
    nav : Series
        净值序列，起始值一般为 1，index 是交易日。
    rf : float，默认 0.015
        无风险利率（年化），算 Sharpe 用。默认取 1.5% 约等于一年期国债。

    返回
    ----
    dict，键为中文指标名：
        年化收益  按 252 交易日折算的几何年化
        年化波动  日收益标准差 × sqrt(252)
        最大回撤  净值 / 历史最高 − 1 的最小值（负数）
        Sharpe    (年化收益 − 无风险) / 年化波动
        Calmar    年化收益 / |最大回撤|，中低波产品最看这个
    """
    nav = nav.dropna()
    ret = nav.pct_change().dropna()

    years = len(nav) / TRADING_DAYS
    # 几何年化：先算总倍数，再开「年」次方。不能用「总收益 / 年数」
    ann = nav.iloc[-1] ** (1 / years) - 1
    vol = ret.std() * np.sqrt(TRADING_DAYS)
    # 先算历史最高，再看当前比最高低多少，最小值就是最大回撤
    dd = (nav / nav.cummax() - 1).min()

    return {
        "年化收益": round(ann, 4),
        "年化波动": round(vol, 4),
        "最大回撤": round(dd, 4),
        "Sharpe": round((ann - rf) / vol, 3) if vol else np.nan,
        "Calmar": round(ann / abs(dd), 3) if dd else np.nan,
    }


def positions(signal: pd.DataFrame, shift: int = 1) -> pd.DataFrame:
    """把信号矩阵变成「可执行」的持仓权重。

    参数
    ----
    signal : DataFrame
        信号矩阵，index 是日期，columns 是标的。
        值 1 表示「当天收盘后决定要持有」，0 表示不持有。
    shift : int，默认 1
        向前平移的天数。1 表示「今天的信号明天才生效」。
        **不要改成 0**，那是未来函数：用当天收盘价决定当天持仓。

    返回
    ----
    DataFrame，与 signal 同形状，已平移且空值填 0。
    """
    return signal.shift(shift).fillna(0)


def check_freshness(inputs, producer=None, label="上游产出", gap_seconds: int = 60,
                    data_files=None) -> bool:
    """检查上游产出是不是最新的，防止「改了代码没重跑」用旧结果下结论。

    D4 改一个参数，D5/D6/D7 的每个数字都会变。靠人记「上次什么时候跑的」
    不可靠，交给文件时间戳。

    参数
    ----
    inputs : list
        要检查的产出文件路径（str 或 Path）。
    producer : str | Path | list | None
        生产这些文件的脚本，可以传单个路径或路径列表。
        **要把依赖的模块也传进来**（比如 run_main.py 和它 import 的 strategy.py），
        否则改了库文件、产出却没重跑，这个检查会漏掉。
    label : str
        打印用的名字，比如 "D4 产出"。
    gap_seconds : int
        几个文件之间允许的最大生成时间差，超过说明不是同一次跑的。
    data_files : list | None
        原始数据文件。产出比数据文件还旧，说明「数据更新过但没重跑」。
        这类过期靠 producer 比对查不出来——数据变了、脚本没变时，
        producer 的时间戳不会动。

    返回
    ----
    bool
        True 表示看起来是最新的；False 表示缺失或已过期。
    """
    paths = [Path(p) for p in inputs]

    missing = [p.name for p in paths if not p.exists()]
    if missing:
        print(f"   ⚠ 缺少 {label}：{missing}")
        return False

    stamps = [p.stat().st_mtime for p in paths]
    newest = max(stamps)
    print(f"   {label}距今 {(time.time() - newest) / 3600:.1f} 小时")

    ok = True

    if producer is not None:
        prods = [producer] if isinstance(producer, (str, Path)) else list(producer)
        newer = [Path(x) for x in prods
                 if Path(x).exists() and newest < Path(x).stat().st_mtime]
        if newer:
            names = "、".join(x.name for x in newer)
            print(f"   ⚠ {label}比 {names} 还旧 —— 代码改过但没重跑")
            print(f"     下面的结论是基于旧结果算的，不可用")
            ok = False

    if len(paths) > 1 and newest - min(stamps) > gap_seconds:
        print(f"   ⚠ {label}的 {len(paths)} 个文件不是同一次生成的")
        ok = False

    if data_files:
        fresh = [Path(x).name for x in data_files
                 if Path(x).exists() and newest < Path(x).stat().st_mtime]
        if fresh:
            print(f"   ⚠ 数据文件比{label}还新 —— 数据更新过但没重跑："
                  f"{'、'.join(fresh)}")
            ok = False

    return ok
