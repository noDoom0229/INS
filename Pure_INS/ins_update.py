# -*- coding: utf-8 -*-
"""
姿态、速度、位置更新（对应 PPT 机械编排）

约定：
- 四元数 q_b^n = [q0, q1, q2, q3]，q0 为标量
- C_b^n：b 系向量变换到 n 系（NED）
- 欧拉角单位：rad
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


# ========================= 姿态 =========================

def normalize_quaternion(q):
    n = np.linalg.norm(q)
    if n <= 0.0:
        raise ValueError("四元数模长为 0")
    return q / n


def euler_to_quaternion(roll, pitch, heading):
    """欧拉角 (rad) -> 四元数 q_b^n"""
    phi2, theta2, psi2 = 0.5 * roll, 0.5 * pitch, 0.5 * heading
    cphi, sphi = np.cos(phi2), np.sin(phi2)
    cth, sth = np.cos(theta2), np.sin(theta2)
    cpsi, spsi = np.cos(psi2), np.sin(psi2)
    q0 = cphi * cth * cpsi + sphi * sth * spsi
    q1 = sphi * cth * cpsi - cphi * sth * spsi
    q2 = cphi * sth * cpsi + sphi * cth * spsi
    q3 = cphi * cth * spsi - sphi * sth * cpsi
    return normalize_quaternion(np.array([q0, q1, q2, q3], dtype=float))


def quaternion_to_dcm(q):
    """四元数 -> C_b^n"""
    q = normalize_quaternion(np.asarray(q, dtype=float))
    q0, q1, q2, q3 = q
    return np.array(
        [
            [q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
            [2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)],
            [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3],
        ],
        dtype=float,
    )


def dcm_to_euler(Cbn):
    """C_b^n -> roll, pitch, heading (rad)"""
    pitch = np.arctan2(-Cbn[2, 0], np.sqrt(Cbn[2, 1] ** 2 + Cbn[2, 2] ** 2))
    roll = np.arctan2(Cbn[2, 1], Cbn[2, 2])
    heading = np.arctan2(Cbn[1, 0], Cbn[0, 0])
    return float(roll), float(pitch), float(heading)


def quaternion_to_euler(q):
    return dcm_to_euler(quaternion_to_dcm(q))


def quaternion_multiply(p, q):
    """r = p ∘ q（先 q 后 p）"""
    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    return np.array(
        [
            p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3,
            p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2,
            p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1,
            p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0,
        ],
        dtype=float,
    )


def rotation_vector_to_quaternion(phi):
    """等效旋转矢量 -> 增量四元数"""
    phi = np.asarray(phi, dtype=float)
    half = 0.5 * phi
    norm_half = np.linalg.norm(half)
    if norm_half < 1.0e-12:
        return np.array([1.0, half[0], half[1], half[2]], dtype=float)
    s = np.sin(norm_half) / norm_half
    return np.array([np.cos(norm_half), s * half[0], s * half[1], s * half[2]], dtype=float)


def coning_rotation_vector(dtheta_k, dtheta_prev=None, use_two_sample=True):
    """载体系等效旋转矢量；双子样: φ ≈ Δθ_k + (1/12) Δθ_{k-1} × Δθ_k"""
    dtheta_k = np.asarray(dtheta_k, dtype=float)
    if (not use_two_sample) or (dtheta_prev is None):
        return dtheta_k.copy()
    return dtheta_k + (1.0 / 12.0) * np.cross(np.asarray(dtheta_prev, dtype=float), dtheta_k)


def update_attitude(q_bn, dtheta_k, dt, lat_rad, height, velocity_n, dtheta_prev=None, use_two_sample=True):
    """
    姿态更新：
    1) b 系圆锥补偿得 φ，再得 q_bb
    2) n 系 ζ = (ω_ie + ω_en) Δt，q_nn 用 -ζ
    3) q_new = q_nn ∘ q_bn ∘ q_bb，再归一化
    返回：新四元数, ζ, 更新前的 C_b^n
    """
    Cbn_old = quaternion_to_dcm(q_bn)
    phi = coning_rotation_vector(dtheta_k, dtheta_prev, use_two_sample)
    q_bb = rotation_vector_to_quaternion(phi)

    zeta = (earth_rotation_n(lat_rad) + transport_rate_n(lat_rad, height, velocity_n)) * dt
    q_nn = rotation_vector_to_quaternion(-zeta)

    q_new = normalize_quaternion(quaternion_multiply(q_nn, quaternion_multiply(q_bn, q_bb)))
    return q_new, zeta, Cbn_old


# ========================= 速度 =========================

def sculling_velocity_increment(dv_k, dtheta_k, dv_prev=None, dtheta_prev=None, use_two_sample=True):
    """b 系比力速度增量（旋转 + 划桨补偿）"""
    dv_k = np.asarray(dv_k, dtype=float)
    dtheta_k = np.asarray(dtheta_k, dtype=float)
    rot_term = 0.5 * np.cross(dtheta_k, dv_k)
    if (not use_two_sample) or (dv_prev is None) or (dtheta_prev is None):
        return dv_k + rot_term
    scull_term = (1.0 / 12.0) * (
        np.cross(np.asarray(dtheta_prev, dtype=float), dv_k)
        + np.cross(np.asarray(dv_prev, dtype=float), dtheta_k)
    )
    return dv_k + rot_term + scull_term


def specific_force_increment_n(dv_f_b, Cbn_old, zeta):
    """比力增量从 b 系转到 n 系"""
    C_nn = np.eye(3) - skew(zeta)
    return 0.5 * (C_nn + np.eye(3)) @ (Cbn_old @ dv_f_b)


def gravity_coriolis_increment(lat_rad, height, velocity_n, dt):
    """重力/哥氏项: [g^n - (2ω_ie + ω_en) × v] Δt"""
    w_ie = earth_rotation_n(lat_rad)
    w_en = transport_rate_n(lat_rad, height, velocity_n)
    return (gravity_n(lat_rad, height) - np.cross(2.0 * w_ie + w_en, velocity_n)) * dt


def extrapolate_mid_state(lat_rad, lon_rad, height, velocity_n, dv_f_n, dv_gcor0, dt):
    """外推中间时刻，用于重力/哥氏二次计算"""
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
    """速度更新: v_k = v_{k-1} + Δv_f^n + Δv_g/cor"""
    dv_f_b = sculling_velocity_increment(dv_k, dtheta_k, dv_prev, dtheta_prev, use_two_sample)
    dv_f_n = specific_force_increment_n(dv_f_b, Cbn_old, zeta)
    dv_gcor0 = gravity_coriolis_increment(lat_rad, height, velocity_n, dt)
    lat_mid, _lon_mid, h_mid, v_mid = extrapolate_mid_state(
        lat_rad, lon_rad, height, velocity_n, dv_f_n, dv_gcor0, dt
    )
    dv_gcor = gravity_coriolis_increment(lat_mid, h_mid, v_mid, dt)
    return velocity_n + dv_f_n + dv_gcor


# ========================= 位置 =========================

def update_position(lat_rad, lon_rad, height, velocity_old, velocity_new, dt):
    """
    位置梯形积分：
    h_dot = -v_D
    φ_dot = v_N / (R_M + h)
    λ_dot = v_E / ((R_N + h) cos φ)
    """
    vn0, ve0, vd0 = velocity_old
    vn1, ve1, vd1 = velocity_new

    height_new = height - 0.5 * (vd0 + vd1) * dt
    h_bar = 0.5 * (height + height_new)
    rm = meridian_radius(lat_rad)

    lat_new = lat_rad + 0.5 * (vn0 + vn1) / (rm + h_bar) * dt
    lat_bar = 0.5 * (lat_rad + lat_new)
    rn_mid = prime_vertical_radius(lat_bar)
    lon_new = lon_rad + 0.5 * (ve0 + ve1) / ((rn_mid + h_bar) * np.cos(lat_bar)) * dt
    return float(lat_new), float(lon_new), float(height_new)
