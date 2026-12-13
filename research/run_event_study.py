# =============================================================================
# D10 主程序：下修事件研究
#
# 事件源用 adj_logs.parquet —— 那是真实的「下修生效日」，
# 比手工整理 csv 更完整，也比臆造数据可信。
#
# 回答一个问题：下修公告前后，转债的超额收益到底有多少、显著不显著？
#
# 运行：python research/run_event_study.py
# 前置：python data/download_adj_logs.py + python backtest/run_main.py
# 产出：reports/d10_car.png
# =============================================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for sub in ("data", "factors", "backtest", "research"):
    sys.path.insert(0, str(ROOT / sub))

from core import check_freshness                  # noqa: E402
from event_study import PRE, POST, abnormal_returns, car_curve  # noqa: E402
from t_test import test_car                       # noqa: E402


def load_events() -> pd.DataFrame:
    """把下修记录转成事件表：code + event_date。"""
    adj = pd.read_parquet(ROOT / "data/raw/adj_logs.parquet")
    adj["债券代码"] = adj["债券代码"].astype(str)
    adj["event_date"] = pd.to_datetime(adj["新转股价生效日期"], errors="coerce")

    # 债券代码 -> 带交易所前缀的 symbol，和价格宽表的列名对齐
    def to_symbol(c):
        return ("sh" if str(c)[:3] in ("110", "111", "113", "118") else "sz") + str(c)

    adj["code"] = adj["债券代码"].map(to_symbol)
    ev = adj.dropna(subset=["event_date"])[["code", "event_date"]]
    # 同一天同一只债只算一次
    return ev.drop_duplicates().reset_index(drop=True)


def main() -> None:
    clean = ROOT / "data/clean"
    if not check_freshness([clean / "dblow_panel.parquet"],
                           producer=ROOT / "backtest/run_main.py",
                           data_files=[ROOT / "data/raw/cov_basic.parquet",
                                      ROOT / "data/raw/cov_daily.parquet",
                                      ROOT / "data/raw/bond_info.parquet",
                                      ROOT / "data/raw/adj_logs.parquet",
                                      ROOT / "data/raw/redeem.parquet"],
                           label="D4 面板"):
        raise SystemExit("先跑：python backtest/run_main.py")

    p = pd.read_parquet(clean / "dblow_panel.parquet")
    p["date"] = pd.to_datetime(p["date"])
    px = p.pivot(index="date", columns="symbol", values="close").sort_index()

    # 基准：全市场等权。没有中证转债指数，用它代替并声明局限
    ret = px.pct_change()
    bench = (1 + ret.mean(axis=1).fillna(0)).cumprod()
    print(f"   价格宽表 {px.shape[0]} 天 × {px.shape[1]} 只")
    print(f"   基准：全市场等权（{px.shape[1]} 只债的日收益均值）")

    events = load_events()
    print(f"   事件：{len(events)} 个下修生效日，涉及 {events['code'].nunique()} 只债")

    # ---------------- ① 算 AR / CAR ----------------
    print("\n" + "=" * 62)
    print(f"① CAR 曲线（窗口 [−{PRE}, +{POST}]）")
    ar = abnormal_returns(px, bench)
    car, curves = car_curve(ar, events, return_curves=True)

    if len(car) == 0 or len(curves) == 0:
        raise SystemExit("没有可用事件（窗口越界或当天非交易日），检查事件表")

    print(f"   有效事件 {len(curves)} 个")
    print(f"   事件日当天 CAR: {car.loc[0]:+.2%}")
    print(f"   窗口末端 CAR  : {car.loc[POST]:+.2%}")
    print(f"   窗口最低点    : {car.min():+.2%}（第 {car.idxmin()} 天）")

    # ---------------- ② 显著性 ----------------
    print("\n" + "=" * 62)
    print("② t 检验（原假设：窗口累计超额 = 0）")
    res = test_car(curves)
    for k, v in res.items():
        if isinstance(v, float):
            print(f"   {k:<8} {v:.4f}")
        else:
            print(f"   {k:<8} {v}")

    n = res.get("样本数", len(curves))
    print()
    if n < 30:
        print(f"   ⚠ 样本只有 {n} 个，t 检验不可靠 —— 只报均值，不下显著性结论")
    elif res.get("显著"):
        print("   → p < 0.05，超额收益显著")
    else:
        print("   → p ≥ 0.05，无法拒绝「超额为 0」")

    # ---------------- ③ 出图 ----------------
    import matplotlib.pyplot as plt
    import plot_style  # noqa: F401  统一中文字体、负号、配色

    fig, ax = plt.subplots(figsize=(10, 4.5))
    car_wide = car_curve(ar, events, pre=30)
    car_wide.plot(ax=ax, marker="o", markersize=3)
    ax.axvline(0, color="#C00000", linestyle="--", label="事件日（生效日）")
    # 董事会提议日无直接数据（adj_logs 只有股东大会日，与生效日仅差 1 个交易日），
    # 按「提议公告通常早于生效日 20~40 天」画推断区间带
    ax.axvspan(-40, -20, color="#2E74B5", alpha=0.12,
               label="董事会提议日（推断区间 −40 ~ −20 日）")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"下修事件的累计异常收益（{len(curves)} 个样本）")
    ax.set_xlabel("相对事件日的交易日")
    ax.set_ylabel("CAR")
    ax.legend()
    # 宽窗诊断曲线（pre=30）：把「事前爬升」完整画出来，
    # 与 Table 5.3 的事前 30 天分解一一对应
    car_wide = car_curve(ar, events, pre=30)
    print("③ 宽窗分段核对（pre=30，对应论文 Table 5.3）：")
    segs = [(-30, -20), (-20, -10), (-10, -1), (0, 0), (1, 20)]
    for a, b in segs:
        prev = car_wide.loc[a - 1] if a > -30 else 0.0
        print(f"   [{a:+d}, {b:+d}] {car_wide.loc[b] - prev:+.4f}")

    fig.tight_layout()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    fig.savefig(reports / "d10_car.png", dpi=150)
    plt.close(fig)
    print("\n   图已存 reports/d10_car.png")

    # ---------------- ④ 三条结论 ----------------
    print("\n" + "=" * 62)
    print("④ 三条结论")
    print(f"   1) 样本 {n} 个下修事件，事件日当天 CAR {car.loc[0]:+.2%}，"
          f"窗口末端 {car.loc[POST]:+.2%}。")
    print(f"   2) t 值 {res.get('t 值', float('nan')):.2f}、"
          f"p 值 {res.get('p 值', float('nan')):.4f}"
          f"（{'显著' if res.get('显著') else '不显著'}）。")
    print(f"   3) 基准用的是全市场等权而非中证转债指数，"
          f"存在基准误差；同期多个事件并不独立，t 检验会高估显著性。")


if __name__ == "__main__":
    main()
