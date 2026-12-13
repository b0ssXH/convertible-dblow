# =============================================================================
# 三种权重算法：等权 / 逆波动率 / 风险平价（ERC）
# 信号完全不变，只换「怎么分配资金」，用来证明风险平价的价值
# =============================================================================
import numpy as np
import pandas as pd


def eq_weights(cols) -> pd.Series:
    """等权：每个标的分一样多的钱。

    参数
    ----
    cols : 可迭代
        标的代码列表。

    返回
    ----
    Series，index 为代码，值全为 1/n，和为 1。
    """
    return pd.Series(1.0 / len(cols), index=cols)


def inv_vol_weights(ret: pd.DataFrame, window: int = 60) -> pd.Series:
    """逆波动率权重：波动越小，配得越多。

    参数
    ----
    ret : DataFrame
        日收益率矩阵，index 日期、columns 标的。
    window : int，默认 60
        用最近多少个交易日估波动率。太短噪声大，太长跟不上结构变化。

    返回
    ----
    Series，权重和为 1。

    注意
    ----
    逆波动率只在「资产间相关性为 0」时才等于风险平价。真实资产相关
    性不为 0，所以它和 ERC 的结果必须不一样 —— 一样就说明代码错了。
    """
    vol = ret.tail(window).std()
    w = 1.0 / vol.replace(0, np.nan)     # 波动为 0（长期停牌）会除爆，先置空
    return (w / w.sum()).fillna(0)


def erc_weights(cov: np.ndarray, iters: int = 2000, tol: float = 1e-9):
    """风险平价（等风险贡献）权重，迭代求解。

    参数
    ----
    cov : ndarray, shape (n, n)
        年化协方差矩阵。
    iters : int，默认 2000
        最大迭代次数。
    tol : float，默认 1e-9
        收敛阈值，各资产风险贡献的最大偏差小于它就算收敛。

    返回
    ----
    ndarray, shape (n,)
        权重向量，和为 1。

    原理
    ----
    边际风险贡献 MRC = Σw（Σ 是协方差矩阵）
    风险贡献     RC  = w × MRC
    目标：让所有 RC 相等。用「按偏差比例调整权重再归一化」的方式迭代，
    这个简单的乘性更新收敛得很快，2000 次绰绰有余。
    """
    n = cov.shape[0]
    w = np.ones(n) / n                     # 从等权出发
    for _ in range(iters):
        mrc = cov @ w
        rc = w * mrc                       # 每个资产的实际风险贡献
        target = rc.mean()                 # 目标：所有资产都等于均值
        # 贡献偏大的降权、偏小的加权，开方是为了不让震荡太大
        w = w * np.sqrt(target / np.where(rc > 0, rc, 1e-12))
        w = w / w.sum()
        if np.max(np.abs(w * (cov @ w) - target)) < tol:
            break
    return w
