# =============================================================================
# 收益归因：把总收益拆到不同维度上，回答「钱到底从哪来」
# =============================================================================
import pandas as pd


def attr_by(p: pd.DataFrame, w: pd.DataFrame, ret: pd.DataFrame,
            key: str, bins=None, label=None) -> pd.DataFrame:
    """按某个维度拆分收益贡献。

    参数
    ----
    p : DataFrame
        因子面板，需含 date / symbol 以及用于分组的列（如 close、评级）。
    w : DataFrame
        权重矩阵，行是日期，列是代码。
    ret : DataFrame
        收益率矩阵，与 w 同形状。
    key : str
        用哪一列做分组，如 "close"（按价格分）或 "评级"。
    bins : list，可选
        分箱边界。传 None 表示 key 已经是离散值，直接用。
    label : list，可选
        分箱后的组名，长度应为 len(bins) − 1。

    返回
    ----
    DataFrame
        列：区间收益、占比。占比加起来为 1。

    原理
    ----
    每只债每天的贡献 = 权重 × 当日收益。
    把贡献按组求和再复利，就是这一组的累计贡献。
    """
    contrib = w.shift(1) * ret              # 和回测口径保持一致：次日生效
    meta = p.set_index(["date", "symbol"])[key]
    if bins is not None:
        # pd.cut 把连续值切成区间，如 105 元归到「<110」
        meta = pd.cut(meta, bins=bins, labels=label)

    df = contrib.stack().to_frame("c")
    df.index.names = ["date", "symbol"]
    df["g"] = meta.reindex(df.index)        # 把分组标签贴到每一条记录上
    out = df.groupby("g", observed=True)["c"].apply(lambda s: (1 + s).prod() - 1)
    return out.to_frame("区间收益").assign(占比=lambda d: d["区间收益"] / d["区间收益"].sum())


# 用法示例：按价格区间拆
# attr_by(p, w, ret, "close", bins=[0, 110, 130, 999], label=["<110", "110-130", ">130"])
