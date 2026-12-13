# =============================================================================
# 把网格结果画成热力图：横轴调仓频率、纵轴持仓数、颜色是 Calmar
# 图上一整片绿 = 参数稳健；只有一个绿格 = 过拟合
# =============================================================================
import matplotlib.pyplot as plt

try:
    import plot_style  # noqa: F401  统一字体和配色
except ImportError:
    pass


def draw_heatmap(pivot, out_path, metric: str = "Calmar"):
    """画参数敏感性热力图。

    参数
    ----
    pivot : DataFrame
        index = 持仓数，columns = 调仓频率，values = 绩效指标。
        由 grid_search 的结果 pivot 而来。
    out_path : str | Path
        图片保存路径。
    metric : str
        色标含义，写进标题和 colorbar。
    """
    # 兜底：即使调用方没 import plot_style，这里也保证中文能显示。
    # 不设的话 matplotlib 用 DejaVu Sans，中文全是方块并刷一屏 Glyph missing 警告
    import matplotlib
    matplotlib.rcParams["font.sans-serif"] = ["PingFang SC", "Microsoft YaHei", "SimHei"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(6.5, 4))

    # origin="lower"：让第一行画在底部，纵轴变成「值越大越靠上」，
    # 和普通折线图的习惯一致。默认是 "upper"（第一行在顶部），
    # 那样 10 只在上、30 只在下，读者看反。
    # aspect="auto" 让格子填满画布，不会被压成细条
    im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
                   origin="lower")

    # 刻度标签要用 pivot 自己的行列名，否则会显示 0,1,2
    ax.set_xticks(range(pivot.shape[1]), pivot.columns)
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    ax.set_xlabel("调仓频率")
    ax.set_ylabel("持仓数")

    # 在每个格子里写数值，方便直接读数
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if v == v:                      # 排除 NaN
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10)

    fig.colorbar(im, label=metric)
    ax.set_title(f"参数敏感性（{metric}）：好策略应该是一整片高原")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
