# =============================================================================
# 转股价调整记录下载（修正 D4 用初始转股价的偏差）
#
# 为什么需要：转股价在存续期内会变，不是常数。
#   ① 分红/送转股 —— 自动调整，每年一次，幅度小（1–3%/年）
#   ② 下修 —— 股东会通过后大幅下调，幅度可达 50%+
# 只用「初始转股价」回测，等于假装它从没变过 —— 实测 318 只在市债里
# 只有 10% 真的没变过，中位数偏离 8.6%，四分之一的债偏离超过 36%。
#
# 这个接口给的是①里最要命的那部分——下修记录（含生效日），
# 拿到之后就能把转股价还原成一条随时间变化的折线。
# 分红带来的小幅调整仍拿不到，但那部分每年只有 1–3%，
# 且方向已知（真实转股价更低 → 真实溢价率更低 → 我们的双低值偏高 → 偏保守）。
#
# 运行：python data/download_adj_logs.py
# 预计：1068 只 × 1.8 秒 ≈ 30 分钟
# =============================================================================
import sys
from pathlib import Path

import akshare as ak
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import download_many  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data/raw/adjlogs"


def fetch_one(code: str) -> bool:
    """下载一只债的转股价调整记录。

    返回 True 表示成功（包括「确实没有调整记录」这种合法情况），
    返回 False 表示接口异常、需要重试。
    """
    df = ak.bond_cb_adj_logs_jsl(symbol=code)
    if df is None:
        return False
    df["债券代码"] = code
    df.to_parquet(OUT_DIR / f"{code}.parquet", index=False)
    return True


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    basic = pd.read_parquet(ROOT / "data/raw/cov_basic.parquet")
    codes = basic["债券代码"].astype(str).drop_duplicates().tolist()

    todo = [c for c in codes if not (OUT_DIR / f"{c}.parquet").exists()]
    print(f"转债总数 {len(codes)} 只 | 已有 {len(codes) - len(todo)} 只 | 待下载 {len(todo)} 只")
    print(f"按每只 1.8 秒估算，预计 {len(todo) * 1.8 / 60:.0f} 分钟")
    if not todo:
        print("全部已存在，跳过下载，直接合并")
    else:
        ok, fail = download_many(todo, fetch_one, desc="转股价调整", sleep=0.3)
        print(f"\n完成：成功 {len(ok)} / 失败 {len(fail)}")
        if fail:
            pd.Series(fail, name="code").to_csv(
                ROOT / "data/raw/adjlogs_failed.csv", index=False)
            print("失败名单已存，重跑本脚本会自动补")

    # 合并成一张长表：每行一次调整
    frames = []
    for f in OUT_DIR.glob("*.parquet"):
        d = pd.read_parquet(f)
        if len(d):
            frames.append(d)

    if not frames:
        print("没有任何调整记录")
        return

    alladj = pd.concat(frames, ignore_index=True)
    alladj["新转股价生效日期"] = pd.to_datetime(alladj["新转股价生效日期"], errors="coerce")
    for col in ("下修前转股价", "下修后转股价"):
        alladj[col] = pd.to_numeric(alladj[col], errors="coerce")
    alladj = alladj.dropna(subset=["新转股价生效日期", "下修后转股价"])

    alladj.to_parquet(ROOT / "data/raw/adj_logs.parquet", index=False)
    print(f"\n合并表：{len(alladj)} 条调整记录，涉及 {alladj['债券代码'].nunique()} 只债")
    print(f"其中下修过的转债占比：{alladj['债券代码'].nunique() / len(codes):.0%}")


if __name__ == "__main__":
    main()
