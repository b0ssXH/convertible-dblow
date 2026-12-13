#!/usr/bin/env bash
# 一键复现论文全部结果（等价于 make all）
set -e
cd "$(dirname "$0")"
python data/check.py
python backtest/run_main.py
python backtest/run_factor_tests.py
python backtest/run_grid_ablation.py
python backtest/run_attribution.py
python backtest/run_trim_test.py
python research/run_event_study.py
python backtest/run_etf_momentum.py
python backtest/run_weight_compare.py
echo "全部复现完成，图表见 reports/"
