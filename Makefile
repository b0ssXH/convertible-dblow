# 按论文章节组织的复现入口（Python 3.11，推荐 conda env quant）
PY = python

.PHONY: panel main groups grid attr volm event cross all

panel:   ## §3.1/§3.5 面板与数据自检
	$(PY) data/check.py

main:    ## §4.1 主策略绩效
	$(PY) backtest/run_main.py

groups:  ## §4.2.1/§4.2.2 五分组 + Rank IC
	$(PY) backtest/run_factor_tests.py

grid:    ## §4.2.3/§4.2.4 参数网格 + 过滤消融
	$(PY) backtest/run_grid_ablation.py

attr:    ## §4.1.3/§4.2.5 分年、回撤与归因
	$(PY) backtest/run_attribution.py

volm:    ## §4.2.6 高波动机制（极端日裁剪）
	$(PY) backtest/run_trim_test.py

event:   ## §5.2 下修事件研究
	$(PY) research/run_event_study.py

cross:   ## §5.3 跨资产实验
	$(PY) backtest/run_etf_momentum.py && $(PY) backtest/run_weight_compare.py

all: panel main groups grid attr volm event cross
	@echo "全部复现完成，图表见 reports/"
