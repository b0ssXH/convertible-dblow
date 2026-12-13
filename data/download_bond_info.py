# =============================================================================
# 转债详情下载：补齐「已退市债」的转股价
#
# 为什么需要这一步
# --------------
# cov_basic 里的「转股价」是东财拼接的实时行情字段，退市后就是空。
# 1068 只转债里有 749 只已经退市/到期，转股价全空，导致回测只能用到
# 当前存续的 319 只 —— 幸存者偏差从数据源这里又漏回来了。
#
# 解决：逐只调 bond_cb_info_em，它返回 72 个字段，其中
#   TRANSFER_PRICE         当前转股价（退市后为空）
#   INITIAL_TRANSFER_PRICE 初始转股价（退市后仍有值）
# 用「当前值优先，空则退回初始值」的方式把覆盖率拉满。
#
# 代价：用初始转股价近似历史，忽略了存续期内的分红调整和下修，
#       这一点必须在报告第五节声明。
#
# 运行：python data/download_bond_info.py
# 预计：1068 只 × 1–2 秒 ≈ 20–30 分钟
# =============================================================================
import time
from pathlib import Path

import akshare as ak
import pandas as pd

from loader import download_many

ROOT = Path(__file__).resolve().parents[1]
INFO_DIR = ROOT / "data/raw/bondinfo"

# 只保留用得上的字段，避免上千个小文件占满磁盘
KEEP = {
    "SECURITY_CODE": "债券代码",
    "TRANSFER_PRICE": "当前转股价",
    "INITIAL_TRANSFER_PRICE": "初始转股价",
    "EXPIRE_DATE": "到期日",
    "LISTING_DATE": "上市日",
    "RATING": "评级",
    "BOND_EXPIRE": "期限年",
}


def fetch_one(code: str) -> bool:
    """下载一只转债的详情（单次尝试，异常交给调用方重试）。

    参数
    ----
    code : str
        6 位债券代码，如 "113013"。

    返回
    ----
    bool
        成功写入返回 True；返回空数据返回 False（不必重试）。
    """
    df = ak.bond_cb_info_em(symbol=code)
    if df is None or len(df) == 0:
        return False

    keep = [c for c in KEEP if c in df.columns]
    df = df[keep].rename(columns=KEEP)

    # 到期日/上市日统一成 datetime，方便后面直接用
    for col in ("到期日", "上市日"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    df.to_parquet(INFO_DIR / f"{code}.parquet", index=False)
    return True


def main() -> None:
    INFO_DIR.mkdir(parents=True, exist_ok=True)

    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    codes = basic["债券代码"].astype(str).drop_duplicates().tolist()

    todo = [c for c in codes if not (INFO_DIR / f"{c}.parquet").exists()]
    print(f"转债总数 {len(codes)} 只 | 已有 {len(codes) - len(todo)} 只 | 待下载 {len(todo)} 只")
    print(f"按每只 1–2 秒估算，预计 {len(todo) * 1.5 / 60:.0f} 分钟")
    ok, fail = [], []
    if todo:
        ok, fail = download_many(todo, fetch_one, desc="转债详情", sleep=0.3)
        print(f"\n完成：成功 {len(ok)} / 失败 {len(fail)}")
    else:
        print("全部已存在，跳过下载，直接合并")

    if fail:
        out = ROOT / "data/raw/bondinfo_failed.csv"
        pd.Series(fail, name="code").to_csv(out, index=False)
        print(f"失败名单已存 {out}，重跑本脚本会自动补")

    # 顺手合并成一张总表，run_main.py 直接读它
    frames = []
    for f in INFO_DIR.glob("*.parquet"):
        frames.append(pd.read_parquet(f))
    if frames:
        allinfo = pd.concat(frames, ignore_index=True)
        # 接口用 "-" 表示空值，不转数字的话 to_parquet 会报 ArrowInvalid
        for col in ("当前转股价", "初始转股价"):
            if col in allinfo.columns:
                allinfo[col] = pd.to_numeric(allinfo[col], errors="coerce")
        allinfo.to_parquet(ROOT / "data/raw/bond_info.parquet", index=False)
        has = allinfo["当前转股价"].notna() | allinfo["初始转股价"].notna()
        print(f"合并表 data/raw/bond_info.parquet：{len(allinfo)} 只，"
              f"转股价可用 {has.sum()} 只 ({has.mean():.0%})")


if __name__ == "__main__":
    main()
