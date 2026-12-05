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


def suggest_zupt_intervals_from_ref(ref, speed_th=0.05, min_duration_s=20.0):
    """
    根据参考真值速度，建议零速修正区间（辅助填 config，不是自动滤波）。

    输入：
        ref: (N,10)，列含 time, ..., vn, ve, vd, ...
        speed_th: 水平速度模长阈值 (m/s)
        min_duration_s: 最短静止时长 (s)
    输出：
        intervals: [(t0, t1), ...]
    """
    time = ref[:, 0]
    speed = np.sqrt(ref[:, 4] ** 2 + ref[:, 5] ** 2 + ref[:, 6] ** 2)
    static = speed < speed_th

    intervals = []
    i = 0
    n = len(time)
    while i < n:
        if not static[i]:
            i += 1
            continue
        j = i
        while j < n and static[j]:
            j += 1
        t0 = float(time[i])
        t1 = float(time[j - 1])
        if (t1 - t0) >= min_duration_s:
            intervals.append((t0, t1))
        i = j
    return intervals


def print_suggested_zupt_intervals(ref, speed_th=0.05, min_duration_s=20.0):
    """打印建议的 ZERO_VELOCITY_INTERVALS，方便复制到 config.py。"""
    intervals = suggest_zupt_intervals_from_ref(ref, speed_th, min_duration_s)
    print("==== 根据参考真值速度建议的静止区间 ====")
    print("判据: |v| < %.3f m/s, 且持续 >= %.1f s" % (speed_th, min_duration_s))
    if not intervals:
        print("未检测到满足条件的静止段，请降低 speed_th 或缩短 min_duration_s 再试。")
        return intervals
    print("ZERO_VELOCITY_INTERVALS = [")
    for t0, t1 in intervals:
        print("    (%.3f, %.3f),  # 时长 %.1f s" % (t0, t1, t1 - t0))
    print("]")
    return intervals
