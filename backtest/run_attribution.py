# =============================================================================
# D5 主程序：把 D4 的净值拆开看
#
# 产出四样东西：
#   ① 分年收益表      每年赚多少、最惨亏多少
#   ② 回撤区间表      前三大回撤的起止日期和持续天数
#   ③ 三维归因        钱从哪来（价格区间 / 评级）
#   ④ 三条带数字的结论
#
# 运行：python backtest/run_attribution.py
# 前置：先跑 python backtest/run_main.py（它会生成 data/clean/ 下的三个文件）
# =============================================================================
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("data", "factors", "backtest"):
    sys.path.insert(0, str(ROOT / sub))

from core import check_freshness, perf    # noqa: E402
from metrics import drawdown_table, yearly_returns  # noqa: E402


def load_inputs():
    """读 D4 的产出：净值、权重、面板。"""
    clean = ROOT / "data/clean"
    need = ["dblow_nav.parquet", "dblow_weights.parquet", "dblow_panel.parquet"]
    missing = [f for f in need if not (clean / f).exists()]
    if missing:
        raise SystemExit(
            f"缺少 D4 的产出：{missing}\n"
            "先跑：python backtest/run_main.py")

    nav = pd.read_parquet(clean / "dblow_nav.parquet")["nav"]
    w = pd.read_parquet(clean / "dblow_weights.parquet")
    panel = pd.read_parquet(clean / "dblow_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    return nav, w, panel


def section_yearly(nav):
    print("=" * 62)
    print("① 分年收益")
    print(f"{'年份':<6}{'收益':>10}{'年内最大回撤':>14}")

    years = sorted(set(nav.index.year))
    for y in years:
        seg = nav.loc[str(y)]
        if len(seg) < 2:
            continue
        r = seg.iloc[-1] / seg.iloc[0] - 1
        dd = (seg / seg.cummax() - 1).min()
        print(f"{y:<6}{r:>9.2%}{dd:>13.2%}")


def section_drawdown(nav, top=3):
    print("\n" + "=" * 62)
    print("② 回撤区间（前三大）")
    tbl = drawdown_table(nav, top=top)
    if tbl.empty:
        print("   没有回撤区间")
        return
    for _, r in tbl.iterrows():
        print(f"   {str(r['开始'])[:10]} → {str(r['结束'])[:10]}   "
              f"{r['最大回撤']:>8.2%}   持续 {r['持续天数']} 天")


def section_attribution(w, panel, key, bins=None, label=None, title=""):
    """按某个维度拆解收益贡献。

    参数
    ----
    key : str
        panel 里用来分组的列，如 "close"（价格）或 "评级"。
    bins / label :
        分箱边界与组名，None 表示 key 已是离散值。
    """
    px = panel.pivot(index="date", columns="symbol", values="close").sort_index()
    ret = px.pct_change().fillna(0)

    ww = w.reindex(index=ret.index, columns=ret.columns).fillna(0)
    contrib = ww.shift(1) * ret          # 每只券每天的贡献

    meta = panel.set_index(["date", "symbol"])[key]
    if bins is not None:
        meta = pd.cut(meta, bins=bins, labels=label)

    df = contrib.stack().to_frame("c")
    df.index.names = ["date", "symbol"]
    df["g"] = meta.reindex(df.index)
    df = df.dropna(subset=["g"])

    # 用对数收益分解：各组可以严格相加，占比才有意义
    import numpy as np
    df["lr"] = np.log1p(df["c"].astype(float))

    g = df.groupby("g", observed=True)["lr"].sum()
    share = g / g.sum()

    print(f"\n   按{title}：")
    shown = 0
    for name, lr in g.reindex(share.abs().sort_values(ascending=False).index).items():
        if abs(share[name]) < 0.005:
            continue                      # 占比太小不显示
        print(f"     {str(name):<14} 累计收益 {np.expm1(lr):>9.2%}   占比 {share[name]:>6.1%}")
        shown += 1
    print(f"     （对数收益分解，占比严格加总 100%）")


def section_conclusions(nav, w, panel):
    print("\n" + "=" * 62)
    print("④ 三条结论（抄进报告/简历）")

    r = perf(nav)
    years = len(nav) / 252
    print(f"\n   1) {nav.index[0].year}–{nav.index[-1].year}（{years:.1f} 年）"
          f"年化 {r['年化收益']:.1%}，最大回撤 {r['最大回撤']:.1%}，Calmar {r['Calmar']:.2f}。")

    # 换手率
    turnover = w.diff().abs().sum(axis=1).sum() / 2 / years
    print(f"   2) 年化单边换手 {turnover:.0%}，按双边 0.3% 估算，"
          f"每年成本约 {turnover * 0.003:.2%}。")

    tbl = drawdown_table(nav, top=1)
    if not tbl.empty:
        row = tbl.iloc[0]
        print(f"   3) 最大回撤发生在 {str(row['开始'])[:10]} → {str(row['结束'])[:10]}，"
              f"持续 {row['持续天数']} 天，幅度 {row['最大回撤']:.1%}。")



def main() -> None:
    nav, w, panel = load_inputs()

    print("=" * 62)
    print(f"输入：净值 {len(nav)} 个交易日 | 权重 {w.shape[0]}×{w.shape[1]} | "
          f"面板 {len(panel):,} 行")
    clean = ROOT / "data/clean"
    check_freshness(
        [clean / n for n in ("dblow_nav.parquet",
                             "dblow_weights.parquet",
                             "dblow_panel.parquet")],
        producer=[ROOT / "backtest/run_main.py",
                  ROOT / "backtest/strategy.py",
                  ROOT / "factors/dblow.py",
                  ROOT / "factors/universe.py"],
                           data_files=[ROOT / "data/raw/cov_basic.parquet",
                                      ROOT / "data/raw/cov_daily.parquet",
                                      ROOT / "data/raw/bond_info.parquet",
                                      ROOT / "data/raw/adj_logs.parquet",
                                      ROOT / "data/raw/redeem.parquet"],
        label="D4 产出",
    )

    section_yearly(nav)
    section_drawdown(nav)

    print("\n" + "=" * 62)
    print("③ 归因（钱从哪来）")

    # 价格区间：把每天的转债按价格切成三档
    section_attribution(w, panel, "close", bins=[0, 110, 130, 999],
                        label=["<110 偏债型", "110-130 平衡型", ">130 偏股型"],
                        title="价格区间")

    # 评级：从基本信息里取
    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    basic["债券代码"] = basic["债券代码"].astype(str)
    from universe import clean_rating
    rating = dict(zip(basic["债券代码"],
                      clean_rating(basic["信用评级"])))
    panel["评级"] = panel["symbol"].str[2:].map(rating)
    section_attribution(w, panel, "评级", title="评级")

    section_conclusions(nav, w, panel)

    # 出图
    import matplotlib.pyplot as plt
    import plot_style  # noqa: F401  统一中文字体、负号、配色

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    # 水下曲线
    dd = (nav / nav.cummax() - 1) * 100       # 换算成百分数，纵轴直接读 %
    fig, ax = plt.subplots(figsize=(11, 3.5))
    dd.plot(ax=ax, color="#C00000")
    ax.fill_between(dd.index, dd.values, 0, color="#C00000", alpha=0.25)
    ax.set_title("水下曲线：距历史最高点还差多少")
    ax.set_ylabel("回撤（%）")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(reports / "d5_underwater.png", dpi=150)

    print("\n图已存 reports/d5_underwater.png")


if __name__ == "__main__":
    main()
