# -*- coding: utf-8 -*-
"""
零速修正（讲义要求的简化版）

原理：已知/设定静止时段内，将惯导速度直接置零。
注意：这不是完整的零速更新卡尔曼滤波。
"""

import numpy as np


def in_zero_velocity_interval(time_s, intervals):
    """
    判断当前时间是否落在任一静止区间内。

    输入：
        time_s: 当前时间 (s)
        intervals: [(t_start, t_end), ...]
    输出：
        True / False
    """
    for t0, t1 in intervals:
        if t0 <= time_s <= t1:
            return True
    return False


def apply_zero_velocity(velocity_n, time_s, intervals, enable=True):
    """
    若启用且处于静止区间，则速度置零。

    输入：
        velocity_n: 当前速度向量
        time_s, intervals, enable
    输出：
        修正后的速度向量（新数组）
    """
    if enable and in_zero_velocity_interval(time_s, intervals):
        return np.zeros(3, dtype=float)
    return np.asarray(velocity_n, dtype=float).copy()


def detect_static_segments(imu, gyro_th=1.0e-4, accl_std_th=0.05, win=50):
    """
    【辅助功能】根据 IMU 波动粗略检测可能的静止段。
    仅用于帮助你填写 ZERO_VELOCITY_INTERVALS，不替代手动指定。

    输入：
        imu: (N,7)
        gyro_th: 角增量模长阈值（与采样率有关，需自行调整）
        accl_std_th: 窗口内速度增量标准差阈值
        win: 滑动窗口长度
    输出：
        mask: (N,) bool，True 表示该历元可能静止
    """
    gyro = imu[:, 1:4]
    accl = imu[:, 4:7]
    gyro_norm = np.linalg.norm(gyro, axis=1)

    mask = np.zeros(len(imu), dtype=bool)
    half = win // 2
    for i in range(len(imu)):
        i0 = max(0, i - half)
        i1 = min(len(imu), i + half + 1)
        accl_std = np.std(accl[i0:i1], axis=0).mean()
        if gyro_norm[i] < gyro_th and accl_std < accl_std_th:
            mask[i] = True
    return mask
