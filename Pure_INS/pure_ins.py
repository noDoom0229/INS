# -*- coding: utf-8 -*-
"""
纯惯导机械编排主循环

更新顺序（已确认的方案 D4）：
1) 用上一历元位置/速度计算 ω_ie、ω_en，做姿态更新
2) 速度更新（使用更新前的 C_b^n 以及 ζ）
3) 位置更新（梯形积分，用旧速度和新速度）
4) 若启用零速修正且处于静止区间，速度置零
"""

import numpy as np
from attitude import euler_to_quaternion, quaternion_to_euler, update_attitude
from velocity import update_velocity
from position import update_position
from zero_velocity import apply_zero_velocity


def run_pure_ins(
    imu,
    init_si,
    use_two_sample=True,
    enable_zupt=False,
    zupt_intervals=None,
    output_stride=1,
):
    """
    对整段 IMU 做纯惯导解算。

    输入：
        imu: (N,7) 已完成轴系调整的 IMU 数据
        init_si: config.init_to_si() 的返回值
        use_two_sample: 是否启用双子样补偿
        enable_zupt: 是否启用零速修正
        zupt_intervals: 静止时间区间列表
        output_stride: 输出降采样步长
    输出：
        result: ndarray (M,10)
            列: time, lat_deg, lon_deg, h, vn, ve, vd, roll_deg, pitch_deg, heading_deg
    """
    if zupt_intervals is None:
        zupt_intervals = []

    # -------- 初始化 --------
    time = init_si["time"]
    lat = init_si["lat_rad"]
    lon = init_si["lon_rad"]
    height = init_si["height"]
    velocity = init_si["velocity_n"].astype(float).copy()
    q_bn = euler_to_quaternion(
        init_si["roll_rad"], init_si["pitch_rad"], init_si["heading_rad"]
    )

    # 找到第一个时间 >= 初始时间的 IMU 历元
    times = imu[:, 0]
    start_idx = int(np.searchsorted(times, time, side="left"))
    if start_idx >= len(imu):
        raise ValueError("IMU 时间全部早于初始时间，无法解算")

    # 若首个可用历元时间正好等于初值时间，先输出初值，再从下一点开始更新
    results = []
    results.append(_pack_nav(time, lat, lon, height, velocity, q_bn))

    dtheta_prev = None
    dv_prev = None
    prev_time = time

    # 如果 IMU[start_idx] 的时间 == 初值时间，该行增量通常对应“到达该时刻”的积分；
    # 初值已经是该时刻状态，因此从 start_idx+1 开始递推更合理。
    # 若 IMU 首时间 > 初值时间，则从 start_idx 开始，用该增量把状态推到该时刻。
    if abs(times[start_idx] - time) < 1.0e-9:
        loop_start = start_idx + 1
        # 仍然把该行增量作为“上一历元增量”缓存，供双子样使用
        dtheta_prev = imu[start_idx, 1:4].copy()
        dv_prev = imu[start_idx, 4:7].copy()
    else:
        loop_start = start_idx

    total = len(imu) - loop_start
    report_every = max(total // 10, 1)

    for k in range(loop_start, len(imu)):
        t_k = float(imu[k, 0])
        dt = t_k - prev_time
        if dt <= 0.0:
            # 时间异常则跳过（read_data 已做总体检查，这里做保护）
            continue

        dtheta_k = imu[k, 1:4]
        dv_k = imu[k, 4:7]

        # 1) 姿态更新
        q_bn, zeta, Cbn_old = update_attitude(
            q_bn=q_bn,
            dtheta_k=dtheta_k,
            dt=dt,
            lat_rad=lat,
            height=height,
            velocity_n=velocity,
            dtheta_prev=dtheta_prev,
            use_two_sample=use_two_sample,
        )

        # 2) 速度更新
        velocity_new = update_velocity(
            velocity_n=velocity,
            lat_rad=lat,
            lon_rad=lon,
            height=height,
            Cbn_old=Cbn_old,
            zeta=zeta,
            dv_k=dv_k,
            dtheta_k=dtheta_k,
            dt=dt,
            dv_prev=dv_prev,
            dtheta_prev=dtheta_prev,
            use_two_sample=use_two_sample,
        )

        # 3) 位置更新
        lat, lon, height = update_position(
            lat_rad=lat,
            lon_rad=lon,
            height=height,
            velocity_old=velocity,
            velocity_new=velocity_new,
            dt=dt,
        )

        velocity = velocity_new

        # 4) 零速修正（简化：速度重置为 0）
        velocity = apply_zero_velocity(
            velocity, t_k, zupt_intervals, enable=enable_zupt
        )

        # 保存
        if ((k - loop_start) % output_stride) == 0 or k == len(imu) - 1:
            results.append(_pack_nav(t_k, lat, lon, height, velocity, q_bn))

        # 缓存增量供下一历元双子样使用
        dtheta_prev = dtheta_k.copy()
        dv_prev = dv_k.copy()
        prev_time = t_k

        if ((k - loop_start + 1) % report_every) == 0:
            pct = 100.0 * (k - loop_start + 1) / max(total, 1)
            print("解算进度: %.1f%%  当前时间=%.3f s" % (pct, t_k))

    result = np.asarray(results, dtype=float)
    print("解算完成，输出历元数: %d" % result.shape[0])
    return result


def _pack_nav(time_s, lat_rad, lon_rad, height, velocity_n, q_bn):
    """把内部状态打包成与 PureINS.bin 相同的 10 列格式（角度为 deg）。"""
    roll, pitch, heading = quaternion_to_euler(q_bn)
    return [
        float(time_s),
        float(np.rad2deg(lat_rad)),
        float(np.rad2deg(lon_rad)),
        float(height),
        float(velocity_n[0]),
        float(velocity_n[1]),
        float(velocity_n[2]),
        float(np.rad2deg(roll)),
        float(np.rad2deg(pitch)),
        float(np.rad2deg(heading)),
    ]
