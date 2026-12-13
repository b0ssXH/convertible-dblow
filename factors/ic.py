# =============================================================================
# Rank IC：每一期算「因子排名」和「未来收益排名」的相关性
# 单个 IC 没意义，要看一串 IC 的均值、标准差和胜率
# =============================================================================
import pandas as pd
from scipy.stats import spearmanr

FWD = 5        # 用未来 5 个交易日的收益做检验，别改成 1（噪声太大）


def rank_ic(p: pd.DataFrame, factor: str = "dblow") -> pd.Series:
    """计算逐期的 Rank IC 序列。

    参数
    ----
    p : DataFrame
        因子面板，含 date / symbol / close / factor 列。
    factor : str，默认 "dblow"
        用哪一列当因子值。

    返回
    ----
    Series
        index 是日期，值是当期的 Spearman 相关系数。
        双低是「越小越好」，所以这个序列**应该是负的**。
        想要正数就在调用前给因子取负号，并在报告里说明。

    为什么用 Spearman 而不是 Pearson
    -------------------------------
    Spearman 只看排名不看数值大小，对极端值（比如一只溢价率 300% 的
    异常券）更稳健。做因子检验基本都用它。
    """
    df = p[["date", "symbol", "close", factor]].copy()
    df = df.sort_values(["symbol", "date"])

    # 未来 FWD 日收益：先算 FWD 日收益率，再把结果向前挪 FWD 行
    # shift(-FWD) 表示「把未来的值拉到今天」，这是算 forward return 的标准写法
    df["fwd"] = df.groupby("symbol")["close"].pct_change(FWD).shift(-FWD)

    ics = {}
    for dt, g in df.dropna(subset=["fwd", factor]).groupby("date"):
        if len(g) < 30:              # 当天样本太少，相关系数不可靠，跳过
            continue
        ics[dt] = spearmanr(g[factor], g["fwd"]).statistic

    return pd.Series(ics).sort_index()


# ic = rank_ic(p)
# print("IC 均值:", round(ic.mean(), 4))       # 绝对值 > 0.03 算有点东西
# print("ICIR  :", round(ic.mean() / ic.std(), 3))   # > 0.3 可用，> 0.5 好
# print("IC>0  :", round((ic > 0).mean(), 3))  # 方向稳定性
