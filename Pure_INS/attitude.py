# -*- coding: utf-8 -*-
"""
姿态相关：欧拉角 / 四元数 / DCM 转换，以及姿态更新。

约定（与 PPT 附录一致）：
- 四元数 q_b^n = [q0, q1, q2, q3]，q0 为标量部分
- DCM C_b^n：把 b 系向量变换到 n 系
- 欧拉角：roll(φ), pitch(θ), heading(ψ)，单位 rad
"""

import numpy as np
from coordinate import earth_rotation_n, transport_rate_n, skew


def normalize_quaternion(q):
    """四元数归一化。输入输出均为长度 4 的数组。"""
    n = np.linalg.norm(q)
    if n <= 0.0:
        raise ValueError("四元数模长为 0，无法归一化")
    return q / n


def euler_to_quaternion(roll, pitch, heading):
    """
    欧拉角 -> 四元数 q_b^n
    公式：PPT 附录1

    输入：roll, pitch, heading (rad)
    输出：q (4,)
    """
    phi2 = 0.5 * roll
    theta2 = 0.5 * pitch
    psi2 = 0.5 * heading

    cphi, sphi = np.cos(phi2), np.sin(phi2)
    cth, sth = np.cos(theta2), np.sin(theta2)
    cpsi, spsi = np.cos(psi2), np.sin(psi2)

    q0 = cphi * cth * cpsi + sphi * sth * spsi
    q1 = sphi * cth * cpsi - cphi * sth * spsi
    q2 = cphi * sth * cpsi + sphi * cth * spsi
    q3 = cphi * cth * spsi - sphi * sth * cpsi
    return normalize_quaternion(np.array([q0, q1, q2, q3], dtype=float))


def quaternion_to_dcm(q):
    """
    四元数 -> DCM C_b^n
    公式：PPT 附录1
    """
    q = normalize_quaternion(np.asarray(q, dtype=float))
    q0, q1, q2, q3 = q

    c00 = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3
    c01 = 2.0 * (q1 * q2 - q0 * q3)
    c02 = 2.0 * (q1 * q3 + q0 * q2)

    c10 = 2.0 * (q1 * q2 + q0 * q3)
    c11 = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3
    c12 = 2.0 * (q2 * q3 - q0 * q1)

    c20 = 2.0 * (q1 * q3 - q0 * q2)
    c21 = 2.0 * (q2 * q3 + q0 * q1)
    c22 = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3

    return np.array(
        [
            [c00, c01, c02],
            [c10, c11, c12],
            [c20, c21, c22],
        ],
        dtype=float,
    )


def dcm_to_euler(Cbn):
    """
    DCM C_b^n -> 欧拉角 (roll, pitch, heading)
    公式：PPT 附录1
    使用 atan2 保证航向/横滚跨越 ±180° 时正确。
    """
    # pitch: θ = atan2(-C31, sqrt(C32^2 + C33^2))
    pitch = np.arctan2(-Cbn[2, 0], np.sqrt(Cbn[2, 1] ** 2 + Cbn[2, 2] ** 2))
    # roll:  φ = atan2(C32, C33)
    roll = np.arctan2(Cbn[2, 1], Cbn[2, 2])
    # heading: ψ = atan2(C21, C11)
    heading = np.arctan2(Cbn[1, 0], Cbn[0, 0])
    return float(roll), float(pitch), float(heading)


def quaternion_to_euler(q):
    """四元数 -> 欧拉角 (roll, pitch, heading)，单位 rad。"""
    return dcm_to_euler(quaternion_to_dcm(q))


def quaternion_multiply(p, q):
    """
    四元数乘法 r = p ∘ q
    对应旋转：先 q 后 p（与 PPT 姿态连乘一致）
    """
    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    r0 = p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3
    r1 = p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2
    r2 = p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1
    r3 = p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0
    return np.array([r0, r1, r2, r3], dtype=float)


def rotation_vector_to_quaternion(phi):
    """
    等效旋转矢量 -> 增量四元数
    q = [cos(|0.5φ|),  sin(|0.5φ|)/|0.5φ| * 0.5φ ]
    当 |φ| 很小时用一阶近似，避免除零。
    """
    phi = np.asarray(phi, dtype=float)
    half = 0.5 * phi
    norm_half = np.linalg.norm(half)
    if norm_half < 1.0e-12:
        # 小角度：q ≈ [1, 0.5φ]
        return np.array([1.0, half[0], half[1], half[2]], dtype=float)
    s = np.sin(norm_half) / norm_half
    q0 = np.cos(norm_half)
    return np.array([q0, s * half[0], s * half[1], s * half[2]], dtype=float)


def coning_rotation_vector(dtheta_k, dtheta_prev=None, use_two_sample=True):
    """
    载体系等效旋转矢量（含圆锥补偿）

    PPT：
        φ_k ≈ Δθ_k + (1/12) Δθ_{k-1} × Δθ_k

    无上一历元时退化为单子样：φ_k = Δθ_k
    """
    dtheta_k = np.asarray(dtheta_k, dtype=float)
    if (not use_two_sample) or (dtheta_prev is None):
        return dtheta_k.copy()
    dtheta_prev = np.asarray(dtheta_prev, dtype=float)
    return dtheta_k + (1.0 / 12.0) * np.cross(dtheta_prev, dtheta_k)


def update_attitude(
    q_bn,
    dtheta_k,
    dt,
    lat_rad,
    height,
    velocity_n,
    dtheta_prev=None,
    use_two_sample=True,
):
    """
    姿态更新（PPT p60-p61，四元数形式）

    步骤：
    1) b 系：φ_k（双子样圆锥补偿）-> q_b(k)^{b(k-1)}
    2) n 系：ζ_k ≈ (ω_ie^n + ω_en^n) Δt -> q_n(k-1)^{n(k)}（矢量部分带负号）
    3) q_b(k)^{n(k)} = q_n(k-1)^{n(k)} ∘ q_b(k-1)^{n(k-1)} ∘ q_b(k)^{b(k-1)}
    4) 归一化

    输入：
        q_bn: 上一历元姿态四元数
        dtheta_k: 当前角增量 (rad)
        dt: 时间间隔 (s)
        lat_rad, height, velocity_n: 用于计算 ω_ie、ω_en（取上一历元）
        dtheta_prev: 上一历元角增量，可为 None
    输出：
        q_bn_new: 更新后四元数
        zeta: n 系等效旋转矢量 ζ_k（速度更新会用到）
        Cbn_old: 更新前的 C_b^n（速度更新会用到）
    """
    Cbn_old = quaternion_to_dcm(q_bn)

    # STEP1: b 系更新
    phi = coning_rotation_vector(dtheta_k, dtheta_prev, use_two_sample)
    q_bb = rotation_vector_to_quaternion(phi)

    # STEP2: n 系更新
    w_ie = earth_rotation_n(lat_rad)
    w_en = transport_rate_n(lat_rad, height, velocity_n)
    zeta = (w_ie + w_en) * dt
    # PPT：q_n(k-1)^{n(k)} 的矢量部分相对 ζ 取负号
    q_nn = rotation_vector_to_quaternion(-zeta)

    # STEP3 + STEP4
    q_tmp = quaternion_multiply(q_bn, q_bb)
    q_new = quaternion_multiply(q_nn, q_tmp)
    q_new = normalize_quaternion(q_new)

    return q_new, zeta, Cbn_old
