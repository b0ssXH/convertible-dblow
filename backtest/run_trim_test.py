# =============================================================================
# §4.2.6 高波动机制检验：极端日裁剪
#
# 问题：44.7% 的年化波动是少数极端日造成的，还是弥漫性的？
# 方法：裁掉组合日收益两端各 0.5% 的极端值（约 21 个交易日），重算年化波动。
#   若波动大幅下降 → 偶然性（剔除极端标的即可）；
#   若几乎不变   → 结构性（选债端无法内生降低波动）。
#
# 运行：python backtest/run_trim_test.py
# 预期：44.7% → 40.5%（仅下降约 4 个百分点 → 结构性）
# =============================================================================
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backtest"))


def main() -> None:
    nav = pd.read_parquet(ROOT / "data/clean/dblow_nav.parquet")
    nav = nav.squeeze()
    ret = nav.pct_change().dropna()

    vol_full = ret.std() * np.sqrt(252)

    lo, hi = ret.quantile(0.005), ret.quantile(0.995)
    trimmed = ret[(ret > lo) & (ret < hi)]
    vol_trim = trimmed.std() * np.sqrt(252)

    print("=" * 62)
    print("§4.2.6 高波动机制检验：极端日裁剪")
    print(f"   原始年化波动   : {vol_full:.2%}")
    print(f"   裁剪两端各 0.5% : {vol_trim:.2%}（删除 {len(ret) - len(trimmed)} 个极端日）")
    print(f"   波动下降        : {vol_full - vol_trim:.2%}")
    print("=" * 62)
    if vol_full - vol_trim < 0.10:
        print("结论：极端日仅解释小部分波动 → 高波动是结构性特征，选债端无法内生降低。")


if __name__ == "__main__":
    main()
