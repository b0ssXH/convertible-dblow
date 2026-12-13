# =============================================================================
# D8 主程序：ETF 动量轮动 + 绝对动量过滤
#
# 回答两个问题：
#   ① 20 日动量选前 3 只，比等权持有 8 只强还是弱？
#   ② 加一道「全都跌就躲进国债」的闸门，回撤能降多少、代价多大？
#
# 运行：python backtest/run_etf_momentum.py
# 前置：python data/download_etf.py
# 产出：reports/d8_momentum.png
# =============================================================================
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("data", "factors", "backtest"):
    sys.path.insert(0, str(ROOT / sub))

from abs_momentum import run_with_abs       # noqa: E402
from core import perf                       # noqa: E402
from etf_momentum import load_pool, run_momentum  # noqa: E402

POOL = ["510300", "510500", "512100", "159915",
        "510880", "518880", "511010", "513100"]
START = "2018-01-01"


def yearly(nav: pd.Series) -> pd.DataFrame:
    """分年收益 + 年内最大回撤。"""
    rows = []
    for y in sorted(set(nav.index.year)):
        seg = nav.loc[str(y)]
        if len(seg) < 2:
            continue
        rows.append({
            "年份": y,
            "收益": seg.iloc[-1] / seg.iloc[0] - 1,
            "年内回撤": (seg / seg.cummax() - 1).min(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    files = [ROOT / f"data/raw/{c}.parquet" for c in POOL]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"缺少 ETF 数据：{missing}\n先跑：python data/download_etf.py")

    px = load_pool(POOL).loc[START:]
    print(f"   面板 {px.shape[0]} 天 × {px.shape[1]} 只 | "
          f"{px.index.min().date()} → {px.index.max().date()}")
    print(f"   缺失率 {px.isna().mean().mean():.2%}")

    # ---------------- 三条曲线 ----------------
    print("\n" + "=" * 62)
    print("① 三条曲线的绩效")

    nav_pure, _ = run_momentum(px, lookback=20, top=3)
    nav_abs, _ = run_with_abs(px, lookback=20, top=3)
    # 等权基准：8 只各 1/8，买入持有
    ret = px.pct_change().fillna(0)
    nav_eq = (1 + ret.mean(axis=1)).cumprod()

    tbl = pd.DataFrame([
        {"策略": "等权持有", **perf(nav_eq)},
        {"策略": "纯动量", **perf(nav_pure)},
        {"策略": "动量+绝对过滤", **perf(nav_abs)},
    ])
    print(tbl[["策略", "年化收益", "年化波动", "最大回撤", "Calmar"]]
          .to_string(index=False))

    # ---------------- 绝对动量的代价与好处 ----------------
    print("\n" + "=" * 62)
    print("② 绝对动量过滤的代价与好处")
    p0, p1 = perf(nav_pure), perf(nav_abs)
    print(f"   年化    {p0['年化收益']:.2%} → {p1['年化收益']:.2%}  "
          f"({p1['年化收益'] - p0['年化收益']:+.2%})")
    print(f"   最大回撤 {p0['最大回撤']:.2%} → {p1['最大回撤']:.2%}  "
          f"({p1['最大回撤'] - p0['最大回撤']:+.2%})")
    print(f"   Calmar  {p0['Calmar']:.2f} → {p1['Calmar']:.2f}")

    better = p1["Calmar"] > p0["Calmar"]
    print(f"\n   → 绝对动量让 Calmar {'变好 ✓' if better else '变差 ✗'}："
          f"{'用收益换回撤是划算的' if better else '代价大于好处'}")

    # ---------------- 分年 ----------------
    print("\n" + "=" * 62)
    print("③ 分年收益（动量策略最容易失效的地方）")
    y = yearly(nav_pure)
    print(y.to_string(index=False, float_format=lambda v: f"{v: .2%}"))
    bad = y[y["收益"] < 0]
    print(f"\n   亏损年份：{list(bad['年份'])}"
          if len(bad) else "\n   没有亏损年")

    # ---------------- 出图 ----------------
    import matplotlib.pyplot as plt
    import plot_style  # noqa: F401  统一中文字体、负号、配色

    fig, ax = plt.subplots(figsize=(11, 4.5))
    nav_eq.plot(ax=ax, label="等权持有", color="#808080", linestyle="--")
    nav_pure.plot(ax=ax, label="纯动量")
    nav_abs.plot(ax=ax, label="动量+绝对过滤")
    ax.set_title("ETF 动量轮动：绝对动量过滤主要是在压回撤")
    ax.set_ylabel("净值")
    ax.set_xlabel("")
    ax.legend()
    fig.tight_layout()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    fig.savefig(reports / "d8_momentum.png", dpi=150)
    plt.close(fig)
    print("\n   图已存 reports/d8_momentum.png")


if __name__ == "__main__":
    main()
