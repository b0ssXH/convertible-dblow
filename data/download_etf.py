# =============================================================================
# ETF 日线下载（D2 玩具策略 + D8 动量轮动共用）
#
# 数据源：新浪 fund_etf_hist_sina
#   为什么不用东财：push2his.eastmoney.com 在我们这个网络下持续报
#   SSL record layer failure，curl 也一样 —— 是服务端/网络问题，不是代码问题。
#
# ⚠ 已知局限：新浪返回的是【不复权】价格（没有 adjust 参数）。
#   东财的 qfq 与之比值：2018 年 1.188、2020 年 1.134、2026 年 1.000，
#   说明 510300 这几年累计分红约 19%。红利 ETF（510880）分红更多。
#   影响：① 长期收益被低估 ② 分红当月的动量信号会被砸出缺口
#   对策：D2 只看框架不看收益，无所谓；D8 报告里要声明这一点。
#
# 运行：python data/download_etf.py
# =============================================================================
import sys
from pathlib import Path

import akshare as ak

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import download_many  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ETF_DIR = ROOT / "data/raw"

POOL = {
    "510300": "沪深300", "510500": "中证500", "512100": "中证1000",
    "159915": "创业板", "510880": "红利", "518880": "黄金",
    "511010": "国债", "513100": "纳指",
}


def to_symbol(code: str) -> str:
    # 沪市 ETF 5 开头，深市 1 开头
    return ("sh" if code.startswith("5") else "sz") + code


def fetch_one(code: str) -> bool:
    # 单次下载，异常交给 download_many 统一重试
    df = ak.fund_etf_hist_sina(symbol=to_symbol(code))
    if df is None or len(df) == 0:
        return False

    # 新浪已经是英文列名，只留需要的
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = df["date"].astype(str)
    df["symbol"] = code
    df.to_parquet(ETF_DIR / f"{code}.parquet", index=False)
    return True


def main() -> None:
    todo = [c for c in POOL if not (ETF_DIR / f"{c}.parquet").exists()]
    print(f"ETF 共 {len(POOL)} 只 | 已有 {len(POOL) - len(todo)} 只 | 待下载 {len(todo)} 只")
    if not todo:
        print("全部已存在，无需下载")
        return
    ok, fail = download_many(todo, fetch_one, desc="ETF日线", sleep=0.3)
    print(f"\n完成：成功 {len(ok)} / 失败 {len(fail)}")
    if fail:
        print("失败：", fail)


if __name__ == "__main__":
    main()
