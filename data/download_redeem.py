# =============================================================================
# 强赎状态表下载（D3 可投池要用）
#
# 重要：这张表是「全市场存续转债的强赎状态」，有 300 多条，不是「已强赎名单」。
# 取代码时必须过滤「强赎状态 == 已公告强赎」，否则会把几乎所有在市债删光。
# 具体封装在 factors/universe.py 的 redeem_codes_from()。
#
# 运行：python data/download_redeem.py
# 幂等：已有文件就直接读，不联网
# =============================================================================
import sys
from pathlib import Path

import akshare as ak

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import cached  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    path = ROOT / "data/raw/redeem.parquet"
    df = cached(str(path), ak.bond_cb_redeem_jsl)

    print(f"共 {len(df)} 条")
    if "强赎状态" in df.columns:
        print("\n强赎状态分布：")
        print(df["强赎状态"].fillna("(未标注)").value_counts().to_string())
        hit = df.loc[df["强赎状态"].astype(str).str.strip() == "已公告强赎", "代码"]
        print(f"\n真正要剔除的「已公告强赎」：{len(hit)} 只")
    else:
        print("⚠ 没有「强赎状态」列，接口可能改版了，检查一下")


if __name__ == "__main__":
    main()
