# =============================================================================
# 双低因子：把「价格」和「转股溢价率」合成一个排序指标
# 双低值越小 = 越便宜 = 越优先买
# =============================================================================
import pandas as pd


def build_panel(px: pd.DataFrame, conv_price: pd.DataFrame,
                stock_px: pd.DataFrame) -> pd.DataFrame:
    """把三份数据拼成一张长表面板。

    参数
    ----
    px : DataFrame
        转债日线，含 date / symbol / close 三列（close 是转债价格）。
    conv_price : DataFrame
        转债每日的转股价，含 date / symbol / conv_price 三列。
        注意：这个数据 akshare 没有现成的历史序列，需要自己从公告还原，
        或用最新值近似（这是个已知缺陷，写报告时要声明）。
    stock_px : DataFrame
        正股日线，含 date / symbol / stock_close 三列。

    返回
    ----
    DataFrame
        长表，列：date / symbol / close / conv_price / stock_close。
    """
    p = px[["date", "symbol", "close"]].copy()
    p = p.merge(conv_price, on=["date", "symbol"], how="left")
    p = p.merge(stock_px, on=["date", "symbol"], how="left")
    return p


def add_factors(p: pd.DataFrame) -> pd.DataFrame:
    """在面板上算出转股价值、溢价率、双低值。

    参数
    ----
    p : DataFrame
        build_panel() 的输出，必须有 close / conv_price / stock_close 三列。

    返回
    ----
    DataFrame，新增三列：
        conv_value  转股价值 = 100 / 转股价 × 正股价
        premium     转股溢价率 = 转债价格 / 转股价值 − 1
        dblow       双低值 = 转债价格 + 溢价率(%) × 100

    为什么用「溢价率 × 100」
    ----------------------
    溢价率是小数（0.15），乘以 100 变成 15，这样它和价格（约 110）
    处于同一量级，相加才有意义。否则溢价率的权重会被价格完全淹没。
    """
    p = p.copy()
    # 一张债面值 100 元，能转 100/转股价 股，每股值正股价
    p["conv_value"] = 100.0 / p["conv_price"] * p["stock_close"]
    p["premium"] = p["close"] / p["conv_value"] - 1
    p["dblow"] = p["close"] + p["premium"] * 100
    # 极端值处理：溢价率 > 200% 或 < −20%，基本都是数据错误（如转股价没更新），
    # 直接把双低值置空，让它不参与排序，比删掉整行更安全
    p.loc[(p["premium"] > 2) | (p["premium"] < -0.2), "dblow"] = None
    return p
