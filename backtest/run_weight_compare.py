# =============================================================================
# D9 主程序：同一套信号，三种权重，只看权重有多大影响
#
# 这是「只换一个变量」的对照实验：
#   选股逻辑（动量前 3 只）三档完全相同
#   唯一变的，是这 3 只之间怎么分配资金
#
# 运行：python backtest/run_weight_compare.py
# 前置：python data/download_etf.py
# 产出：reports/d9_weights.png
# =============================================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("data", "factors", "backtest"):
    sys.path.insert(0, str(ROOT / sub))

from core import perf                       # noqa: E402
from etf_momentum import load_pool          # noqa: E402
from weights import eq_weights, erc_weights, inv_vol_weights  # noqa: E402

POOL = ["510300", "510500", "512100", "159915",
        "510880", "518880", "511010", "513100"]
START = "2018-01-01"
LOOKBACK = 20      # 动量回看
TOP = 3            # 持有几只
WINDOW = 120       # 估波动/协方差的窗口


def month_ends(idx) -> list:
    s = pd.Series(idx, index=idx)
    return s.groupby([idx.year, idx.month]).max().tolist()


def weights_for(mode: str, sub_ret: pd.DataFrame) -> pd.Series:
    """按指定模式算权重。

    参数
    ----
    mode : str
        "等权" / "逆波动" / "风险平价"。
    sub_ret : DataFrame
        入选标的在估计窗口内的日收益率。
    """
    cols = sub_ret.columns
    if mode == "等权":
        return eq_weights(cols)
    if mode == "逆波动":
        return inv_vol_weights(sub_ret, window=WINDOW)
    if mode == "风险平价":
        # 协方差要年化，否则日频数值太小、权重被噪声主导
        cov = sub_ret.tail(WINDOW).cov().values * 252
        w = erc_weights(cov)
        return pd.Series(w, index=cols)
    raise ValueError(f"未知模式 {mode!r}")


def backtest(px: pd.DataFrame, mode: str) -> pd.Series:
    """月末选动量前 TOP 只，按 mode 分配权重，持有一个月。"""
    ret = px.pct_change().fillna(0)
    mom = px / px.shift(LOOKBACK) - 1

    w = pd.DataFrame(np.nan, index=px.index, columns=px.columns)
    for d in month_ends(px.index):
        # 估计窗口至少要有 WINDOW 天，否则波动率估不准
        pos = px.index.get_loc(d)
        if pos < WINDOW:
            continue
        cand = mom.loc[d].dropna()
        if len(cand) < TOP:
            continue
        pick = cand.nlargest(TOP).index
        sub = ret.loc[:d, pick].tail(WINDOW)
        ww = weights_for(mode, sub)
        w.loc[d, pick] = ww.values

    w = w.ffill().fillna(0)
    return (1 + (w.shift(1) * ret).sum(axis=1)).cumprod()


def main() -> None:
    files = [ROOT / f"data/raw/{c}.parquet" for c in POOL]
    if any(not f.exists() for f in files):
        raise SystemExit("缺少 ETF 数据，先跑：python data/download_etf.py")

    px = load_pool(POOL).loc[START:]
    print(f"   面板 {px.shape[0]} 天 × {px.shape[1]} 只")

    print("\n" + "=" * 62)
    print("① 只换权重算法，选股完全相同（动量前 3 只）")

    navs, rows = {}, []
    for mode in ("等权", "逆波动", "风险平价"):
        nav = backtest(px, mode)
        navs[mode] = nav
        rows.append({"权重算法": mode, **perf(nav)})

    tbl = pd.DataFrame(rows)
    print(tbl[["权重算法", "年化收益", "年化波动", "最大回撤", "Calmar"]]
          .to_string(index=False))

    # ---------------- 关键验证 ----------------
    print("\n" + "=" * 62)
    print("② 关键验证：风险平价不能等于逆波动率")

    ret = px.pct_change().fillna(0)
    sub = ret.tail(WINDOW).dropna(axis=1, how="any")
    if sub.shape[1] >= 3:
        cols = sub.columns[:3]
        w_inv = inv_vol_weights(sub[cols], window=WINDOW).values
        w_erc = erc_weights(sub[cols].cov().values * 252)
        print(f"   取 3 只示例：{list(cols)}")
        print(f"   逆波动率 : {np.round(w_inv, 4)}")
        print(f"   风险平价 : {np.round(w_erc, 4)}")
        same = np.allclose(w_inv, w_erc, atol=1e-3)
        print(f"\n   两者是否相同: {'是 ✗ —— 代码有问题' if same else '否 ✓ —— 符合预期'}")
        if not same:
            print("   差异来自相关性：逆波动率只看各自方差，风险平价还看协方差")

    # ---------------- 风险贡献检查 ----------------
    print("\n" + "=" * 62)
    print("③ 风险平价的收敛检查（各资产风险贡献应该相等）")
    if sub.shape[1] >= 3:
        cov = sub[cols].cov().values * 252
        w = erc_weights(cov)
        rc = w * (cov @ w)
        print(f"   各资产风险贡献: {np.round(rc / rc.sum(), 4)}")
        print(f"   最大偏差     : {np.abs(rc / rc.sum() - 1 / len(w)).max():.2%}")

    # ---------------- 一句话结论 ----------------
    print("\n" + "=" * 62)
    print("④ 一句话结论")
    eq, rp = perf(navs["等权"]), perf(navs["风险平价"])
    print(f"   风险平价把最大回撤从 {eq['最大回撤']:.1%} 降到 {rp['最大回撤']:.1%}，"
          f"代价是年化从 {eq['年化收益']:.1%} 变成 {rp['年化收益']:.1%}；"
          f"Calmar {eq['Calmar']:.2f} → {rp['Calmar']:.2f}。")

    # ---------------- 出图 ----------------
    import matplotlib.pyplot as plt
    import plot_style  # noqa: F401  统一中文字体、负号、配色

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for mode, nav in navs.items():
        nav.plot(ax=ax, label=mode)
    ax.set_title("同一套选股信号，只换权重算法")
    ax.set_ylabel("净值")
    ax.set_xlabel("")
    ax.legend()
    fig.tight_layout()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    fig.savefig(reports / "d9_weights.png", dpi=150)
    plt.close(fig)
    print("\n   图已存 reports/d9_weights.png")


if __name__ == "__main__":
    main()
