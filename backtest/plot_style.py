# =============================================================================
# 全局图表风格：所有脚本 import 一次，保证报告里所有图长得一样
# 运行：被其他脚本 import，不单独执行
# =============================================================================
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# 项目根：backtest/ 的上一级
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

mpl.rcParams.update({
    # 中文字体，从左到右找第一个装了的。不设这个，中文全是方块
    "font.sans-serif": ["PingFang SC", "Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,     # 负号显示，不设的话 −5% 会变方块
    "figure.dpi": 120,               # 屏幕预览清晰度
    "savefig.dpi": 200,              # 存图清晰度
    "figure.figsize": (9, 4.5),      # 默认画布尺寸（英寸）
    "axes.grid": True,
    "grid.alpha": 0.3,               # 网格线透明度，太深会抢主体
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})

# 语义化配色：全项目只用这三个，读者一眼知道哪条是策略、哪条是基准
C_MAIN = "#1F3864"      # 主色：策略净值
C_BENCH = "#BFBFBF"     # 灰色：基准
C_WARN = "#C00000"      # 红色：回撤、风险区间


def save(fig, name: str):
    """统一保存：自动紧凑排版 + 关图释放内存。

    参数
    ----
    fig : Figure
        要保存的画布。
    name : str
        文件名（不含扩展名），存到 reports/{name}.png。

    说明
    ----
    一定要 plt.close(fig)。循环画几十张不关，内存会一路涨到炸。
    """
    fig.tight_layout()
    fig.savefig(REPORTS / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
