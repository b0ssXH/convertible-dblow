# =============================================================================
# 过滤条件消融实验：逐个打开，看每个条件到底值多少钱
#
# 消融实验（ablation）的做法是「每次只加一个条件」，这样才能回答
# 「哪个条件真正有用」，而不是「我全加上效果很好」。
# =============================================================================
import pandas as pd

from core import perf
from strategy import run


def run_switches(p, make_universe, n: int = 30) -> pd.DataFrame:
    """跑过滤条件消融，返回每个设置下的绩效表。

    参数
    ----
    p : DataFrame
        因子面板，需含 date / symbol / close / dblow / premium。
    make_universe : callable
        接受参数 ex_redeem（bool），返回可投池 dict。
        这样做是为了让「剔除强赎」这个开关能真正生效——
        可投池是预先算好的，必须重新生成才能对比。
    n : int
        持仓数量。

    返回
    ----
    DataFrame
        每行一个设置，列为绩效指标。
    """
    # 每个开关对应 run() 的不同参数；None 表示不启用
    # 消融对象 = §3.3 策略定义里的「可选过滤开关」：价格上限、溢价率上限。
    # 池子的五条规则（上市/期限/强赎/规模/评级）是「资格定义」，不属于可选开关，
    # 因此基线即包含全部池子规则，只开关这两个可选过滤。
    SWITCHES = {
        "基线（可选过滤全关）":  {},
        "价格 < 130":    {"max_price": 130},
        "溢价率 < 30%":  {"max_premium": 0.30},
        "全部打开":       {"max_price": 130, "max_premium": 0.30},
    }

    rows = []
    for name, cfg in SWITCHES.items():
        cfg = dict(cfg)
        universe = make_universe()      # 池子五规则始终生效
        nav = run(p, universe, n=n, **cfg)   # **cfg 把字典展开成关键字参数
        rows.append({"设置": name, **perf(nav)})

    return pd.DataFrame(rows)
