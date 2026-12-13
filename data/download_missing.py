# =============================================================================
# 增量补数：只下「本地还没有」的转债，已有的直接跳过
# 场景：全量下载跑完后发现 21 只失败 / 隔天想追加新债
# 用法：python data/download_missing.py
# =============================================================================
import os
import time

import pandas as pd
from tqdm import tqdm

from loader import cov_basic, cov_daily, to_symbol

CACHE = "data/raw/cov_daily.parquet"

# 1) 名单：有缓存，不会联网
basic = cov_basic()
symbols = [to_symbol(c) for c in basic["债券代码"]]

# 2) 读已有数据，算出还缺哪些
if os.path.exists(CACHE):
    px = pd.read_parquet(CACHE)
    done = set(px["symbol"])
    print(f"已有 {px['symbol'].nunique()} 只 / {len(px)} 行")
else:
    px, done = pd.DataFrame(), set()

todo = [s for s in symbols if s not in done]
print(f"待补 {len(todo)} 只")

# 3) 只下缺的那些
frames = []
for s in tqdm(todo, desc="补数"):
    d = cov_daily(s)
    if len(d):
        frames.append(d)
    time.sleep(0.5)          # 补数量小，间隔可以放长一点

# 4) 合并去重后再落盘（防止重复跑产生重复行）
if frames:
    new = pd.concat(frames, ignore_index=True)
    new["date"] = pd.to_datetime(new["date"])
    out = pd.concat([px, new], ignore_index=True) if len(px) else new
    out = out.drop_duplicates(["date", "symbol"]).sort_values(["date", "symbol"])
    out.to_parquet(CACHE, index=False)
    print(f"补完：{len(out)} 行 / {out['symbol'].nunique()} 只")
else:
    print("没有新增数据，不用落盘")
