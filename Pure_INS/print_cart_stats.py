# -*- coding: utf-8 -*-
"""
从已生成的误差 CSV 打印纯惯导 vs 零速修正统计表（无需重新解算）。

用法（在 Pure_INS 目录下）：
    python print_cart_stats.py
"""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
os.chdir(THIS_DIR)

import config
from analysis import load_error_csv, print_error_stats, print_zupt_compare_stats


def main():
    off_path = os.path.join(config.OUTPUT_DIR, "cart_nozupt_err.csv")
    on_path = os.path.join(config.OUTPUT_DIR, "cart_zupt_err.csv")
    cart_path = os.path.join(config.OUTPUT_DIR, "cart_err.csv")

    if os.path.isfile(off_path) and os.path.isfile(on_path):
        err_off = load_error_csv(off_path)
        err_on = load_error_csv(on_path)
        print_zupt_compare_stats(err_off, on_path and err_on)
        return

    if os.path.isfile(cart_path):
        print_error_stats(load_error_csv(cart_path), title="cart 误差统计")
        return

    print("未找到 output/cart_nozupt_err.csv 与 cart_zupt_err.csv（或 cart_err.csv）")
    print("请先运行 main.py 的模式 2 或 3。")
    sys.exit(1)


if __name__ == "__main__":
    main()
