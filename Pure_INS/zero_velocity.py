# -*- coding: utf-8 -*-
"""
零速修正（讲义简化做法）

静止时段内，把惯导速度直接置为 0。
注意：这不是卡尔曼滤波形式的零速更新，也不修正姿态和位置。
静止区间在 config.py 的 ZERO_VELOCITY_INTERVALS 中填写。
"""

import numpy as np


def in_zero_velocity_interval(time_s, intervals):
    """判断当前时间是否落在某个静止区间 [t0, t1] 内。"""
    for t0, t1 in intervals:
        if t0 <= time_s <= t1:
            return True
    return False


def apply_zero_velocity(velocity_n, time_s, intervals, enable=True):
    """若启用且处于静止区间，则返回零速度；否则返回原速度的副本。"""
    if enable and in_zero_velocity_interval(time_s, intervals):
        return np.zeros(3, dtype=float)
    return np.asarray(velocity_n, dtype=float).copy()
