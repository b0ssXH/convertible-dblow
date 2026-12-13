# =============================================================================
# D6 主程序：参数敏感性 + 过滤条件消融
#
# 回答两个问题：
#   ① 我这组参数是「高原」里随便挑的一个，还是「针尖」上抠出来的？
#   ② 那几个过滤条件，各自到底值多少钱？
#
# 运行：python backtest/run_grid_ablation.py
# 前置：先跑 python backtest/run_main.py（产出面板）
# 产出：reports/d6_heatmap.png + 终端表格
# =============================================================================
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("data", "factors", "backtest"):
    sys.path.insert(0, str(ROOT / sub))

import plot_style                         # noqa: E402  统一字体
from core import check_freshness          # noqa: E402
from filter_switch import run_switches    # noqa: E402
from heatmap import draw_heatmap          # noqa: E402
from param_grid import grid_search        # noqa: E402
from universe import build_universe, redeem_codes_from  # noqa: E402


FREQ_ORDER = ["W", "2W", "M"]
FREQ_LABEL = {"W": "每周", "2W": "每两周", "M": "每月"}


def load_panel() -> pd.DataFrame:
    """读 D4 存好的面板（已含 conv_price 折线还原后的结果）。"""
    clean = ROOT / "data/clean"
    p = pd.read_parquet(clean / "dblow_panel.parquet")
    p["date"] = pd.to_datetime(p["date"])
    return p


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

    p = load_panel()
    print(f"   面板 {len(p):,} 行 | 双低值有效 {p['dblow'].notna().sum():,}")

    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    basic["债券代码"] = basic["债券代码"].astype(str)
    redeem_codes = redeem_codes_from(pd.read_parquet(ROOT / "data/raw/redeem.parquet"))
    dates = sorted(p["date"].unique())

    # 两套池子：带强赎剔除 / 不带。消融实验要靠它对比
    def make_universe() -> dict:
        # 池子五条规则（含剔除强赎）始终生效：它们是「资格定义」而非可选开关
        return build_universe(dates, basic, redeem_codes)

    universe = make_universe()

    # ---------------- ① 参数网格 ----------------
    print("\n" + "=" * 62)
    print("① 参数网格：持仓数 × 调仓频率")
    grid = grid_search(p, universe, ns=(10, 20, 30), freqs=tuple(FREQ_ORDER))
    # 按「持仓数升序 + 频率从高频到低频」排，和热力图保持同一个顺序
    grid["_f"] = grid["调仓频率"].map({k: i for i, k in enumerate(FREQ_ORDER)})
    grid = grid.sort_values(["持仓数", "_f"]).drop(columns="_f")
    show = grid.assign(调仓频率=grid["调仓频率"].map(FREQ_LABEL))
    print(show[["持仓数", "调仓频率", "年化", "最大回撤", "Calmar"]]
          .to_string(index=False))

    pivot = (grid.pivot(index="持仓数", columns="调仓频率", values="Calmar")
                 .reindex(columns=FREQ_ORDER)
                 .rename(columns=FREQ_LABEL))
    print("\n   Calmar 矩阵（行=持仓数，列=调仓频率）：")
    print(pivot.round(3).to_string())

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    draw_heatmap(pivot, reports / "d6_heatmap.png")
    print("\n   热力图已存 reports/d6_heatmap.png")

    # 判断是高原还是尖峰
    vals = pivot.values
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    print(f"\n   Calmar 区间 [{lo:.2f}, {hi:.2f}]，极差 {hi - lo:.2f}")
    if hi - lo < 0.3 and lo > 0:
        print("   → 一整片都在 0 以上且差距小：高原，参数稳健")
    elif hi - lo > 1.0:
        print("   → 只有一个格子突出：尖峰，有过拟合嫌疑")

    # ---------------- ② 过滤消融 ----------------
    print("\n" + "=" * 62)
    print("② 过滤条件消融：每次只加一个条件")
    tbl = run_switches(p, make_universe, n=30)
    print(tbl[["设置", "年化收益", "最大回撤", "Calmar"]].to_string(index=False))

    base = tbl.iloc[0]
    print("\n   相对基线的边际效果：")
    for _, r in tbl.iloc[1:].iterrows():
        d_ann = r["年化收益"] - base["年化收益"]
        d_dd = r["最大回撤"] - base["最大回撤"]
        print(f"     {r['设置']:<14} 年化 {d_ann:+.2%} | 回撤 {d_dd:+.2%}")

    tbl.to_csv(reports / "d6_switches.csv", index=False, encoding="utf-8-sig")
    print("\n   消融表已存 reports/d6_switches.csv")


if __name__ == "__main__":
    import numpy as np
    main()
