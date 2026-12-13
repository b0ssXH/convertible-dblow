# 可转债双低策略研究：数据、代码与认知迭代

> A Study on the Double-Low Convertible Bond Strategy: Data, Code, and Iterative Understanding

本仓库是论文《可转债双低策略研究：数据、代码与认知迭代》的完整可复现代码，
覆盖 2018-01 至 2026-11 中国 A 股可转债市场的双低策略实证研究。

**本仓库为纯代码仓库**：数据（百度网盘备份）与产物（clean/、reports/）均不入库；
克隆后先恢复 `data/raw/`，**全部图表与表格数字即可由下方命令重新生成**。

## 论文结构 ↔ 复现命令

| 论文章节 | 内容 | 复现命令 |
|---|---|---|
| §3.1 / §3.5 | 面板构建 / 数据质量自检 | `make panel` → `python data/check.py` |
| §3.2 | 可投池构建（五条规则） | `make main`（run_main 内部重建池子） |
| §3.3 | 策略定义与回测框架 | 代码见 `backtest/strategy.py`、`backtest/core.py` |
| §4.1 | 主策略绩效（年化 23.16% 等） | `make main` → `python backtest/run_main.py` |
| §4.2.1 / §4.2.2 | 五分组 / Rank IC | `make groups` → `python backtest/run_factor_tests.py` |
| §4.2.3 / §4.2.4 | 参数网格 / 过滤消融 | `make grid` → `python backtest/run_grid_ablation.py` |
| §4.2.5 | 绩效归因 | `make attr` → `python backtest/run_attribution.py` |
| §4.2.6 | 高波动机制（极端日裁剪） | `make volm` → `python backtest/run_trim_test.py` |
| §5.2 | 下修事件研究 | `make event` → `python research/run_event_study.py` |
| §5.3 | 跨资产实验（动量 + 权重） | `make cross` → `python backtest/run_etf_momentum.py && python backtest/run_weight_compare.py` |
| 全部 | — | `make all` 或 `bash run_all.sh` |

## 快速开始

```bash
# 1. 环境（Python 3.11）
conda create -n quant python=3.11 -y
conda activate quant
pip install -r requirements.txt

# 2. 一键复现全部结果（约 20–40 分钟）
make all
```

## 目录结构

```
.
├── data/                 数据层（仓库只含脚本；raw 从备份恢复，clean 由 make 生成）
│   ├── raw/              ⚠ 不在仓库——从百度网盘备份下载后放回此目录：
│   │                     cov_daily、cov_basic、bondinfo/（1068 只详情）、
│   │                     adjlogs/（1068 只下修记录）、redeem、stock/、8 只 ETF
│   ├── clean/            ⚠ 代码产物，不入库——dblow_panel（965 只 × 2160 天 × 5 列）、
│   │                     dblow_nav、dblow_weights
│   ├── loader.py         数据加载工具
│   ├── check.py          数据覆盖率与产出新鲜度自检（§3.5）
│   └── download_*.py     下载脚本（备份数据不可用时可重新下载）
├── factors/              因子层（§3.1–3.2）
│   ├── dblow.py          双低值计算
│   ├── universe.py       可投池五条规则
│   └── ic.py / quintile.py  Rank IC / 五分组
├── backtest/             回测层（§3.3、§4、§5.3）
│   ├── core.py           绩效指标（Appendix E 口径）
│   ├── strategy.py      策略主体（信号 → 执行 → 净值）
│   ├── run_main.py         主策略回测（§4.1）
│   ├── run_attribution.py         分年 / 回撤 / 归因（§4.1.3、§4.2.5）
│   ├── run_grid_ablation.py         参数网格 + 消融（§4.2.3、§4.2.4）
│   ├── run_factor_tests.py         五分组 + Rank IC（§4.2.1、§4.2.2）
│   ├── run_trim_test.py      极端日裁剪（§4.2.6）
│   ├── run_etf_momentum.py / run_weight_compare.py  ETF 动量与权重对比（§5.3）
│   └── weights.py / abs_momentum.py / etf_momentum.py  三种权重与绝对过滤
├── research/             事件研究层（§5.2）
│   ├── event_study.py    AR / CAR / t 检验
│   └── run_event_study.py        下修事件研究
├── reports/              ⚠ 代码产物，不入库——make all 重新生成
├── run_all.sh            一键复现脚本
└── Makefile              按论文章节组织的复现入口
```

## 关键数字锚点（复现验收）

运行 `make all` 后，以下数字应与论文一致：

| 数字 | 值 | 出处 |
|---|---|---|
| 主策略年化 / 波动 / 回撤 | 23.16% / 44.72% / −66.72% | §4.1.2 |
| Sharpe / Calmar / 换手 | 0.484 / 0.347 / 68% | §4.1.2 |
| 五分组 Q1 / Q5 年化 | 14.33% / 7.77% | §4.2.1 |
| Rank IC 均值 / 日频 ICIR | −0.0191 / −0.137 | §4.2.2 |
| 下修事件样本 / 当天 CAR / t | 507 / +1.99% / 4.86 | §5.2 |
| ETF 等权 / 纯动量 / 动量+过滤 | 7.66% / 14.32% / 17.71% | §5.3 |

## 数据声明

- 全部数据来自公开数据源（东方财富、新浪财经、集思录，经 [akshare](https://akshare.akfamily.xyz) 封装）；
- **数据存放于百度网盘备份**（目录结构为 `data/raw/...`）：下载后解压/复制到仓库根目录，恢复为 `data/raw/` 即可；
- 数据获取时间：截至 2026-11-30 / 2026-12-01；
- ETF 为新浪不复权序列（论文口径声明见 §5.3）。

## 许可

MIT License
