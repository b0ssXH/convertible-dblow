# =============================================================================
# 正股日线下载（D4 用，算转股价值需要）
#
# 数据源：新浪 stock_zh_a_hist_sina
#   为什么不用东财：push2his.eastmoney.com 目前 TLS 层不稳定，curl/python
#   都会报 "record layer failure" / "decryption failed or bad record mac"，
#   和限流无关（限流是 Push2RateLimitError，另一回事）。
#   新浪接口实测稳定，而且和转债日线同源，口径一致。
#
# 运行：python data/download_stock.py
# 预计：约 966 只，每只 3–4 秒，总计 50–70 分钟。建议挂着跑。
# =============================================================================
import time
from pathlib import Path

import akshare as ak
import pandas as pd

from loader import download_many

ROOT = Path(__file__).resolve().parents[1]
STOCK_DIR = ROOT / "data/raw/stock"


def to_stock_symbol(code: str) -> str:
    """把 6 位股票代码补上交易所前缀。

    参数
    ----
    code : str
        6 位数字代码，如 "600000"。

    返回
    ----
    str
        "sh600000" / "sz000001" / "bj830799"。

    规则
    ----
    沪市：60 开头（主板）、68 开头（科创板）
    深市：00 开头（主板）、30 开头（创业板）
    北交所：4 / 8 / 92 开头（新浪可能没有数据，会返回空）
    """
    code = str(code).zfill(6)
    if code.startswith(("60", "68", "90")):
        return "sh" + code
    if code.startswith(("00", "30", "20")):
        return "sz" + code
    if code.startswith(("40", "42")):
        return None          # 400/420 = 老三板退市股，新浪确认没有数据
    return "bj" + code


def fetch_one(code: str) -> bool:
    """下载一只正股并落盘（单次尝试，异常交给调用方重试）。

    参数
    ----
    code : str
        6 位正股代码。

    返回
    ----
    bool
        True  = 已写入文件
        False = 返回空数据（北交所 / 新股 / 已退市），不必重试
    """
    symbol = to_stock_symbol(code)
    if symbol is None:
        return False         # 正股已退市到老三板，跳过不请求

    df = ak.stock_zh_a_hist_sina(
        symbol=symbol, period="daily",
        start_date="20180101", end_date="20261231", adjust="qfq")

    if df is None or len(df) == 0:
        return False

    # 新浪已经是英文列名，只需补齐缺失字段
    df = df[["date", "open", "high", "low", "close", "volume"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = code
    df.to_parquet(STOCK_DIR / f"{code}.parquet", index=False)
    return True


def main() -> None:
    STOCK_DIR.mkdir(parents=True, exist_ok=True)

    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    codes = basic["正股代码"].dropna().astype(str).drop_duplicates().tolist()

    # 先筛掉已下载的，进度条才反映真实工作量
    todo = [c for c in codes if not (STOCK_DIR / f"{c}.parquet").exists()]
    print(f"正股总数 {len(codes)} 只 | 已有 {len(codes) - len(todo)} 只 | 待下载 {len(todo)} 只")
    # 正股退市到老三板的（400/420 开头）新浪没有数据，直接排除
    dead = [c for c in todo if to_stock_symbol(c) is None]
    if dead:
        print(f"跳过 {len(dead)} 只：正股已在老三板（400/420），新浪无行情")
        todo = [c for c in todo if c not in set(dead)]

    print(f"按每只 3–4 秒估算，预计 {len(todo) * 3.5 / 60:.0f} 分钟")
    if not todo:
        print("全部已存在，无需下载")
        return

    # 新浪单次请求本身就要 3–4 秒，间隔不用太长
    ok, fail = download_many(todo, fetch_one, desc="正股日线", sleep=0.2)

    print(f"\n完成：成功 {len(ok)} / 失败 {len(fail)}")
    if fail:
        out = ROOT / "data/raw/stock_failed.csv"
        pd.Series(fail, name="code").to_csv(out, index=False)
        print(f"失败名单已存 {out}，重跑本脚本会自动补")


if __name__ == "__main__":
    main()
