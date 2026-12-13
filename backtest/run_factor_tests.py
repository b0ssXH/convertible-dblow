# =============================================================================
# D7 主程序：五分组 + Rank IC
#
# 回答一个问题：策略赚钱，是因为「双低因子有用」，还是因为「大盘在涨」？
#   五分组 → 看是否存在单调性
#   Rank IC → 看因子和未来收益的相关性稳不稳
#
# 运行：python backtest/run_factor_tests.py
# 前置：先跑 python backtest/run_main.py
# 产出：reports/d7_quintile.png + reports/d7_ic.png + 终端统计
# =============================================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("data", "factors", "backtest"):
    sys.path.insert(0, str(ROOT / sub))

from core import check_freshness, perf        # noqa: E402
from ic import rank_ic                        # noqa: E402
from quintile import quintile_nav             # noqa: E402
from universe import build_universe, redeem_codes_from  # noqa: E402


def main() -> None:
    clean = ROOT / "data/clean"
    if not check_freshness([clean / "dblow_panel.parquet"],
                           producer=[ROOT / "backtest/run_main.py",
                  ROOT / "backtest/strategy.py",
                  ROOT / "factors/dblow.py",
                  ROOT / "factors/universe.py"],
                           data_files=[ROOT / "data/raw/cov_basic.parquet",
                                      ROOT / "data/raw/cov_daily.parquet",
                                      ROOT / "data/raw/bond_info.parquet",
                                      ROOT / "data/raw/adj_logs.parquet",
                                      ROOT / "data/raw/redeem.parquet"],
                           label="D4 面板"):
        raise SystemExit("先跑：python backtest/run_main.py")

    p = pd.read_parquet(clean / "dblow_panel.parquet")
    p["date"] = pd.to_datetime(p["date"])

    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    basic["债券代码"] = basic["债券代码"].astype(str)
    rc = redeem_codes_from(pd.read_parquet(ROOT / "data/raw/redeem.parquet"))
    uni = build_universe(sorted(p["date"].unique()), basic, rc)

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    # ---------------- ① 五分组 ----------------
    print("=" * 62)
    print("① 五分组：Q1 是最便宜的一组")
    navs = quintile_nav(p, uni, q=5, n_per=20)

    rows = []
    for col in navs.columns:
        r = perf(navs[col])
        rows.append({"分组": col, "累计净值": navs[col].iloc[-1],
                     "年化": r["年化收益"], "波动": r["年化波动"],
                     "最大回撤": r["最大回撤"]})
    tbl = pd.DataFrame(rows)
    print(tbl.to_string(index=False))

    # 单调性检验：年化是否依次递减
    ann = tbl["年化"].values
    mono = all(ann[i] >= ann[i + 1] for i in range(len(ann) - 1))
    print(f"\n   单调递减: {'是 ✓' if mono else '否 ✗'}")
    print(f"   Q1 与 Q5 的年化差: {ann[0] - ann[-1]:+.2%}")

    import matplotlib.pyplot as plt
    import plot_style  # noqa: F401  统一中文字体、负号、配色

    fig, ax = plt.subplots(figsize=(11, 4.5))
    navs.plot(ax=ax)
    ax.set_title("五分组净值：Q1 最便宜，Q5 最贵")
    ax.set_ylabel("净值")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(reports / "d7_quintile.png", dpi=150)
    plt.close(fig)
    print("   图已存 reports/d7_quintile.png")

    # ---------------- ② Rank IC ----------------
    print("\n" + "=" * 62)
    print("② Rank IC（双低是越小越好，所以 IC 应该是负的）")
    ic = rank_ic(p, factor="dblow")

    if len(ic) == 0:
        print("   ⚠ 没有算出任何 IC，检查面板")
        return

    mean, std = ic.mean(), ic.std()
    icir = mean / std if std else np.nan
    print(f"   期数     : {len(ic)}")
    print(f"   IC 均值  : {mean:+.4f}   （绝对值 > 0.03 算有点东西）")
    print(f"   IC 标准差: {std:.4f}")
    print(f"   ICIR     : {icir:+.3f}   （> 0.3 可用，> 0.5 好）")
    print(f"   IC < 0 占比: {(ic < 0).mean():.1%}  （负号说明方向对）")

    fig, ax = plt.subplots(figsize=(11, 3.2))
    ic.plot(ax=ax, color="#4472C4")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(mean, color="#C00000", linestyle="--",
               label=f"均值 {mean:.4f}")
    ax.set_title("逐期 Rank IC")
    ax.set_ylabel("IC")
    ax.set_xlabel("")
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports / "d7_ic.png", dpi=150)
    plt.close(fig)
    print("   图已存 reports/d7_ic.png")

    # ---------------- ③ 结论 ----------------
    print("\n" + "=" * 62)
    print("③ 三条结论（抄进报告）")
    print(f"   1) Q1（最便宜）年化 {ann[0]:.1%}，Q5（最贵）年化 {ann[-1]:.1%}，"
          f"价差 {ann[0] - ann[-1]:+.1%}。")
    print(f"   2) Rank IC 均值 {mean:+.4f}、ICIR {icir:+.2f}、"
          f"负值占比 {(ic < 0).mean():.0%}。")
    print(f"   3) 五分组单调性：{'成立' if mono else '不成立，需说明原因'}。")


if __name__ == "__main__":
    main()
