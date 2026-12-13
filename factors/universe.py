# =============================================================================
# 可投池：每一个交易日，市场上「可以被策略选中」的转债有哪些
# 这是整个回测最容易被做错的一步，错了后面全废
# =============================================================================
import pandas as pd

# 允许的评级。A+ 还有 163 只，想放宽就把它加进来（但信用风险会上升）
RATING_OK = {"AAA", "AA+", "AA", "AA-"}


def _to_symbol(code: str) -> str:
    # 6 位债券代码 -> 带交易所前缀的 symbol
    # 池子必须输出 symbol 而不是裸代码，否则和日线宽表的列名对不上，
    # 查不到数据，一个月都选不出股票（净值会恒等于 1）
    code = str(code)
    return ("sh" if code[:3] in ("110", "111", "113", "118") else "sz") + code


def redeem_codes_from(df: pd.DataFrame) -> set:
    # 从集思录「强赎」表里挑出「已公告强赎」的代码
    #
    # 这张表容易用错：它有 300 多条，覆盖的是「全市场存续转债的强赎状态」，
    # 不是「已强赎名单」。直接把整列「代码」都剔除，会把几乎所有还在交易的
    # 债删光，池子变空、净值恒等于 1，而且不会报错。
    if "强赎状态" not in df.columns:
        return set()
    hit = df.loc[df["强赎状态"].astype(str).str.strip() == "已公告强赎", "代码"]
    return set(hit.astype(str))


def clean_rating(s: pd.Series) -> pd.Series:
    """清洗评级字段里的脏值。

    参数
    ----
    s : Series
        原始「信用评级」列。

    返回
    ----
    Series
        去掉 "sti" 后缀并去空格后的干净评级，如 "AA+sti" -> "AA+"。

    为什么必须洗
    -----------
    东财会返回 "AA+sti" 这种带后缀的值（约 10 条）。不清洗的话，
    isin({"AA+", ...}) 会匹配失败，这些券会被悄悄漏掉。
    """
    return s.astype(str).str.replace("sti", "", regex=False).str.strip()


def maturity_table(basic: pd.DataFrame) -> pd.Series:
    """估算每只转债的到期日。

    参数
    ----
    basic : DataFrame
        必须含 债券代码、上市时间、申购日期 三列。

    返回
    ----
    Series
        index 是债券代码，值是估算的到期日（datetime）。

    说明
    ----
    新版 bond_cb_list_em 没有「到期日」字段，这里用「上市日 + 6 年」估算。
    绝大多数转债是 6 年期，少数 5 年，所以少数券会偏晚半年左右。

    想要精确值：对每只债调 ak.bond_cb_info_em(symbol=...)，取 EXPIRE_DATE。
    1068 只大约 15 分钟，可以放后台跑，结果存成 parquet 后替换本函数。
    """
    # 已上市的用上市日，还没上市的退回申购日
    start = pd.to_datetime(basic["上市时间"]).fillna(pd.to_datetime(basic["申购日期"]))
    est = start + pd.DateOffset(years=6)
    return pd.Series(est.values, index=basic["债券代码"].astype(str))


def build_universe(dates, basic: pd.DataFrame, redeem_codes=(),
                   min_size_yi: float = 2.0,
                   min_life_days: int = 180) -> dict:
    """逐日生成可投池。

    参数
    ----
    dates : 可迭代
        所有交易日。通常是 px["date"].unique()，可以是 datetime64 或 Timestamp。
    basic : DataFrame
        cov_basic() 的返回值。
    redeem_codes : 可迭代，默认 ()
        已公告强赎的转债代码集合。传入后会从池子里剔除。
        来源：ak.bond_cb_redeem_jsl() 的「代码」列（注意不叫「债券代码」）。
    min_size_yi : float，默认 2.0
        最小发行规模，单位「亿元」。低于 2 亿的券流动性太差，冲击成本高。
        注意：源数据单位就是亿元，不要写成 2e8。
    min_life_days : int，默认 180
        剩余期限下限（天）。离到期不到半年的券，价格会向面值收敛，
        双低逻辑失效，所以剔除。

    返回
    ----
    dict
        {交易日: [该日可投的债券代码, ...]}

    关键：为什么不能直接问「今天有哪些转债」
    --------------------------------------
    如果用今天的全市场名单去回测 2018 年，等于提前知道了「哪些债
    活到了今天」，已退市、已违约的券全被丢掉，收益会虚高一大截。
    这就是幸存者偏差。所以必须按「当日已上市且未到期」逐日生成。
    """
    b = basic.copy()
    b["债券代码"] = b["债券代码"].astype(str)
    b["上市时间"] = pd.to_datetime(b["上市时间"], errors="coerce")
    b["到期时间"] = maturity_table(b).values       # 估算值，见上方说明
    b["评级"] = clean_rating(b["信用评级"])
    # 没上市日期的（新债）无法判断何时可投，直接丢掉
    b = b.dropna(subset=["上市时间"]).set_index("债券代码")

    redeem = {str(c) for c in redeem_codes}

    uni = {}
    for dt in dates:
        # 条件一：当天已经上市
        # 条件二：当天离到期还有 min_life_days 天以上
        alive = b[(b["上市时间"] <= dt) &
                  (b["到期时间"] >= dt + pd.Timedelta(days=min_life_days))]
        alive = alive[~alive.index.isin(redeem)]                    # 剔除已强赎
        alive = alive[alive["发行规模"].fillna(0) >= min_size_yi]   # 单位：亿元
        alive = alive[alive["评级"].isin(RATING_OK)]
        # 输出 symbol（不是裸代码），key 统一成 Timestamp
        uni[pd.Timestamp(dt)] = [_to_symbol(c) for c in alive.index]
    return uni
