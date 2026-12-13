# =============================================================================
# D4 主程序：把散落的零件串起来，跑出第一条双低净值
#
# 它解决一个问题：dblow.py / strategy.py 只定义了函数，没有入口，
# 光跑它们什么都不会发生。这个脚本负责「读数据 → 拼面板 → 算因子 →
# 建池子 → 回测 → 存净值」全流程。
#
# 运行：python backtest/run_main.py
# 产出：data/clean/dblow_nav.parquet  +  reports/dblow_nav.png
# =============================================================================
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# 三个子目录都要能 import：data/ 下有 loader，factors/ 下有 dblow、universe
for sub in ("data", "factors", "backtest"):
    sys.path.insert(0, str(ROOT / sub))

from core import perf                      # noqa: E402
from dblow import add_factors              # noqa: E402
from loader import to_symbol               # noqa: E402
from strategy import run                  # noqa: E402
from universe import build_universe, redeem_codes_from  # noqa: E402

START = "2018-01-01"
N_HOLD = 30                                # 每期持仓 30 只


def load_bond_panel() -> pd.DataFrame:
    """读转债日线 + 基础信息，拼成 date/symbol/close/conv_price/stock_code。"""
    px = pd.read_parquet(ROOT / "data/raw/cov_daily.parquet")
    px["date"] = pd.to_datetime(px["date"])
    px = px.loc[px["date"] >= START, ["date", "symbol", "close"]]

    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    basic["债券代码"] = basic["债券代码"].astype(str)
    basic["symbol"] = [to_symbol(c) for c in basic["债券代码"]]
    basic["正股代码"] = basic["正股代码"].astype(str).str.zfill(6)

    basic["conv_price"] = basic["转股价"]

    # 已退市的债没有「当前转股价」（东财那个字段是实时行情），
    # 用详情表里的「初始转股价」补——这是近似，报告里要声明
    info_path = ROOT / "data/raw/bond_info.parquet"
    if info_path.exists():
        info = pd.read_parquet(info_path)
        info["债券代码"] = info["债券代码"].astype(str)
        info["fix"] = info["当前转股价"].fillna(info["初始转股价"])
        basic["conv_price"] = basic["conv_price"].fillna(
            basic["债券代码"].map(dict(zip(info["债券代码"], info["fix"]))))
        print(f"   转股价可用 {basic['conv_price'].notna().sum()}/{len(basic)} 只"
              f"（退市债用初始转股价补）")
    else:
        print("   ⚠ 没有 data/raw/bond_info.parquet，退市债会被丢掉")
        print("     先跑：python data/download_bond_info.py")

    meta = basic[["symbol", "债券代码", "正股代码", "conv_price"]]
    return px.merge(meta, on="symbol", how="left")


def load_stock_panel() -> pd.DataFrame:
    """把 data/raw/stock/*.parquet 拼成 date/正股代码/stock_close 长表。"""
    stock_dir = ROOT / "data/raw/stock"
    files = sorted(stock_dir.glob("*.parquet"))
    if not files:
        raise SystemExit("data/raw/stock 里没有正股数据，先跑 data/download_stock.py")

    frames = []
    for f in files:
        d = pd.read_parquet(f)
        d["date"] = pd.to_datetime(d["date"])
        frames.append(d[["date", "code", "close"]].rename(
            columns={"code": "正股代码", "close": "stock_close"}))

    out = pd.concat(frames, ignore_index=True)
    print(f"正股 {len(files)} 只 / {len(out):,} 行")
    return out



def apply_adj_logs(panel: pd.DataFrame) -> pd.DataFrame:
    """把「一个常数」的转股价还原成「随时间变化的折线」。

    转股价在存续期内会变，两个机制：
      ① 分红/送转股 —— 自动调整，每年 1–3%，接口拿不到
      ② 下修 —— 股东会通过，幅度 10–50%+，接口拿得到（带生效日）

    实测 318 只在市债里只有 10% 真的没变过，中位数偏离 8.6%，
    四分之一偏离超过 36%。所以必须按生效日分段还原。

    参数
    ----
    panel : 含 date / 债券代码 / conv_price 的面板

    返回
    ----
    同结构面板，conv_price 已按当天有效的转股价替换
    """
    adj_path = ROOT / "data/raw/adj_logs.parquet"
    info_path = ROOT / "data/raw/bond_info.parquet"
    if not (adj_path.exists() and info_path.exists()):
        print("   ⚠ 缺少调整记录或转债详情，转股价仍用单一数值")
        return panel

    # 起点：每只债上市那天的初始转股价
    info = pd.read_parquet(info_path)
    info["债券代码"] = info["债券代码"].astype(str)
    info["初始转股价"] = pd.to_numeric(info["初始转股价"], errors="coerce")
    first_day = panel.groupby("债券代码")["date"].min()
    base = info.dropna(subset=["初始转股价"]).copy()
    base["date"] = base["债券代码"].map(first_day)
    base = base.dropna(subset=["date"])[["债券代码", "date", "初始转股价"]]
    base = base.rename(columns={"初始转股价": "price"})

    # 之后每一段：下修生效日 → 新的转股价
    adj = pd.read_parquet(adj_path)
    adj["债券代码"] = adj["债券代码"].astype(str)
    adj["date"] = pd.to_datetime(adj["新转股价生效日期"], errors="coerce")
    adj["price"] = pd.to_numeric(adj["下修后转股价"], errors="coerce")
    adj = adj.dropna(subset=["date", "price"])[["债券代码", "date", "price"]]

    steps = pd.concat([base, adj], ignore_index=True).sort_values(["date", "债券代码"])

    out = pd.merge_asof(
        panel.sort_values("date"),
        steps,
        on="date", by="债券代码",
        direction="backward",      # 取「不晚于当天」的最后一个生效值
        suffixes=("", "_step"),
    )
    # 没有调整记录的债，price 为空，保留原来的兜底值
    out["conv_price"] = out["price"].fillna(out["conv_price"])
    out = out.drop(columns=["price"])
    print(f"   转股价已按调整记录分段还原：{len(steps)} 个分段点，"
          f"{adj['债券代码'].nunique()} 只债有下修记录")
    return out

def main() -> None:
    print("=" * 60)
    print("① 拼面板")

    p = load_bond_panel()
    stock = load_stock_panel()
    p = p.merge(stock, on=["date", "正股代码"], how="left")
    p = apply_adj_logs(p)

    # 用最新转股价近似历史（数据源限制，报告里要声明）
    p = p.dropna(subset=["conv_price"])
    p = p[p["conv_price"] > 0]
    p = add_factors(p)

    valid = p["dblow"].notna().sum()
    print(f"   面板 {len(p):,} 行 | 双低值有效 {valid:,} 行 ({valid/len(p):.1%})")
    if valid < 10_000:
        raise SystemExit("有效因子太少，检查正股数据和转股价单位")

    p = p.dropna(subset=["dblow"])

    print("=" * 60)
    print("② 建可投池")
    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    basic["债券代码"] = basic["债券代码"].astype(str)
    # 只剔除「已公告强赎」，不是整张表 —— 那张表是全市场状态表
    redeem_codes = redeem_codes_from(pd.read_parquet(ROOT / "data/raw/redeem.parquet"))

    dates = sorted(p["date"].unique())
    uni = build_universe(dates, basic, redeem_codes)
    size = pd.Series({d: len(v) for d, v in uni.items()})
    print(f"   {dates[0].date()} 池子 {size.iloc[0]} 只 → "
          f"{dates[-1].date()} 池子 {size.iloc[-1]} 只")

    # 覆盖率体检：正股没下完时结果不可信，必须说清楚
    panel_syms = set(p["symbol"])
    uni_syms = set().union(*[set(v) for v in uni.values()])
    cover = len(panel_syms & uni_syms) / max(len(uni_syms), 1)
    print(f"   池子 {len(uni_syms)} 只 | 面板能匹配 {len(panel_syms & uni_syms)} 只 ({cover:.0%})")
    if cover < 0.8:
        print(f"   ⚠ 正股覆盖率只有 {cover:.0%}，下面的收益不可信")
        print("     先把正股下完：python data/download_stock.py")

    print("=" * 60)
    print("③ 回测")
    nav, weights = run(p, uni, n=N_HOLD, return_weights=True)
    nav.name = "nav"

    # 落盘，D5 的 compare_bench 靠它
    out_dir = ROOT / "data/clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    nav.to_frame().to_parquet(out_dir / "dblow_nav.parquet")
    weights.to_parquet(out_dir / "dblow_weights.parquet")
    # premium 必须一并落盘：D6 的「溢价率<30%」消融要读它；
    # 缺列时 run() 会静默跳过该过滤（曾因此误报「完全无效」）
    p[["date", "symbol", "close", "dblow", "premium"]].to_parquet(out_dir / "dblow_panel.parquet", index=False)
    print(f"   净值已存 data/clean/dblow_nav.parquet（{len(nav)} 个交易日）")
    print(f"   权重/面板已存，供 D5 归因使用")

    print("=" * 60)
    print("④ 绩效")
    for k, v in perf(nav).items():
        print(f"   {k:<10} {v}")

    # 出图
    import matplotlib.pyplot as plt
    import plot_style  # noqa: F401  统一中文字体、负号、配色

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    nav.plot(ax=ax)
    ax.set_title(f"双低策略净值（持仓 {N_HOLD} 只，月度调仓）")
    ax.set_ylabel("净值")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(reports / "dblow_nav.png", dpi=150)
    print("   图已存 reports/dblow_nav.png")


if __name__ == "__main__":
    main()
