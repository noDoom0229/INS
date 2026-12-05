# -*- coding: utf-8 -*-
"""
速度更新（PPT 导航系速度算法）

v_k^n = v_{k-1}^n + Δv_f,k^n + Δv_g/cor,k^n
"""

import numpy as np
from coordinate import (
    earth_rotation_n,
    transport_rate_n,
    gravity_n,
    meridian_radius,
    prime_vertical_radius,
    skew,
)


def sculling_velocity_increment(dv_k, dtheta_k, dv_prev=None, dtheta_prev=None, use_two_sample=True):
    """
    b 系比力速度增量（含旋转补偿与划桨补偿）

    PPT 双子样：
        Δv_f^{b(k-1)} = Δv_k
                        + 1/2 Δθ_k × Δv_k
                        + 1/12 (Δθ_{k-1} × Δv_k + Δv_{k-1} × Δθ_k)

    单子样（无历史）：
        Δv_f^{b(k-1)} = Δv_k + 1/2 Δθ_k × Δv_k
    """
    dv_k = np.asarray(dv_k, dtype=float)
    dtheta_k = np.asarray(dtheta_k, dtype=float)

    rot_term = 0.5 * np.cross(dtheta_k, dv_k)

    if (not use_two_sample) or (dv_prev is None) or (dtheta_prev is None):
        return dv_k + rot_term

    dv_prev = np.asarray(dv_prev, dtype=float)
    dtheta_prev = np.asarray(dtheta_prev, dtype=float)
    scull_term = (1.0 / 12.0) * (
        np.cross(dtheta_prev, dv_k) + np.cross(dv_prev, dtheta_k)
    )
    return dv_k + rot_term + scull_term


def specific_force_increment_n(dv_f_b, Cbn_old, zeta):
    """
    把 b 系比力增量转换到 n 系

    PPT：
        Δv_f^n ≈ 1/2 (C_n(k-1)^{n(k)} + I) C_b(k-1)^{n(k-1)} Δv_f^{b(k-1)}

    其中 C_n(k-1)^{n(k)} 对应旋转矢量 -ζ 的一阶近似：
        C ≈ I - (ζ ×)   （与姿态更新中 q_nn 用 -ζ 一致）
    因此
        1/2 (C + I) ≈ I - 0.5 (ζ ×)
    """
    C_nn = np.eye(3) - skew(zeta)   # 一阶近似
    return 0.5 * (C_nn + np.eye(3)) @ (Cbn_old @ dv_f_b)


def gravity_coriolis_increment(lat_rad, height, velocity_n, dt):
    """
    重力/哥氏积分项（先按当前历元近似）

    Δv_g/cor ≈ [ g^n - (2 ω_ie^n + ω_en^n) × v^n ] * Δt
    """
    w_ie = earth_rotation_n(lat_rad)
    w_en = transport_rate_n(lat_rad, height, velocity_n)
    g_n = gravity_n(lat_rad, height)
    a_gc = g_n - np.cross(2.0 * w_ie + w_en, velocity_n)
    return a_gc * dt


def extrapolate_mid_state(lat_rad, lon_rad, height, velocity_n, dv_f_n, dv_gcor0, dt):
    """
    用一次外推得到中间时刻状态，供重力/哥氏项二次计算。
    """
    v_mid = velocity_n + 0.5 * (dv_f_n + dv_gcor0)
    h_mid = height - 0.5 * (velocity_n[2] + v_mid[2]) * dt

    rm = meridian_radius(lat_rad)
    rn = prime_vertical_radius(lat_rad)
    lat_mid = lat_rad + 0.5 * (velocity_n[0] + v_mid[0]) / (rm + height) * dt
    lon_mid = lon_rad + 0.5 * (velocity_n[1] + v_mid[1]) / ((rn + height) * np.cos(lat_rad)) * dt
    return lat_mid, lon_mid, h_mid, v_mid


def update_velocity(
    velocity_n,
    lat_rad,
    lon_rad,
    height,
    Cbn_old,
    zeta,
    dv_k,
    dtheta_k,
    dt,
    dv_prev=None,
    dtheta_prev=None,
    use_two_sample=True,
):
    """
    完整速度更新。

    输入：上一历元速度/位置/姿态，当前 IMU 增量，ζ_k
    输出：更新后的 velocity_n
    """
    # 比力项
    dv_f_b = sculling_velocity_increment(
        dv_k, dtheta_k, dv_prev, dtheta_prev, use_two_sample
    )
    dv_f_n = specific_force_increment_n(dv_f_b, Cbn_old, zeta)

    # 重力/哥氏：先用 k-1，再在中间时刻重算一次（PPT：可用中间时刻）
    dv_gcor0 = gravity_coriolis_increment(lat_rad, height, velocity_n, dt)
    lat_mid, _lon_mid, h_mid, v_mid = extrapolate_mid_state(
        lat_rad, lon_rad, height, velocity_n, dv_f_n, dv_gcor0, dt
    )
    dv_gcor = gravity_coriolis_increment(lat_mid, h_mid, v_mid, dt)

    return velocity_n + dv_f_n + dv_gcor
