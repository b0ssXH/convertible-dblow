# =============================================================================
# 全量下载：一次性任务，从零把 1068 只转债的日线拉全
# 已经有 cov_daily.parquet 时直接退出 —— 补数据请用 download_missing.py
# =============================================================================
import os
import time

import pandas as pd
from tqdm import tqdm

from loader import cov_basic, cov_daily, to_symbol

# 防误操作：跑第二次会把已下好的全删了重来，白等 30 分钟
if os.path.exists("data/raw/cov_daily.parquet"):
    raise SystemExit(
        "检测到已有 data/raw/cov_daily.parquet。\n"
        "全量下载是一次性任务；补数据请运行：python data/download_missing.py"
    )

# ---- 第 1 步：拿名单 --------------------------------------------------------
basic = cov_basic()                       # 内部有重试
basic.to_parquet("data/raw/cov_basic.parquet", index=False)
print(f"转债名单：{len(basic)} 只")

codes = basic["债券代码"].astype(str).tolist()
symbols = [to_symbol(c) for c in codes]

# ---- 第 2 步：先跑 5 只冒烟测试 ---------------------------------------------
frames = []
for s in tqdm(symbols[:5], desc="冒烟测试"):
    d = cov_daily(s)
    if len(d):
        frames.append(d)

sample = pd.concat(frames, ignore_index=True)
print(sample.head())
print("列名:", sample.columns.tolist())
print(f"成功 {len(sample)} 行 / {sample['symbol'].nunique()} 只")

# ---- 第 3 步：全量 ----------------------------------------------------------
frames, ok, fail = [], [], []
for s in tqdm(symbols, desc="全量下载"):
    d = cov_daily(s)
    if len(d):
        frames.append(d)
        ok.append(s)
    else:
        fail.append(s)
    time.sleep(0.3)                       # 限速，免费接口被限流会很麻烦

px = pd.concat(frames, ignore_index=True)
px["date"] = pd.to_datetime(px["date"])
px = px.drop_duplicates(["date", "symbol"]).sort_values(["date", "symbol"])
px.to_parquet("data/raw/cov_daily.parquet", index=False)

print(f"成功 {len(ok)} 只 / 失败 {len(fail)} 只 / 共 {len(px)} 行")
if fail:
    pd.Series(fail, name="symbol").to_csv("data/raw/failed.csv", index=False)
    print("失败名单已存 data/raw/failed.csv，补数用 download_missing.py")
