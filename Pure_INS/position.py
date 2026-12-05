# -*- coding: utf-8 -*-
"""
位置更新（PPT p83-p84）

微分方程：
    φ_dot = v_N / (RM + h)
    λ_dot = v_E / ((RN + h) cosφ)
    h_dot = -v_D

离散化采用梯形积分（平均速度）。
"""

import numpy as np
from coordinate import meridian_radius, prime_vertical_radius


def update_position(lat_rad, lon_rad, height, velocity_old, velocity_new, dt):
    """
    位置更新

    输入：
        lat_rad, lon_rad, height: 上一历元位置（rad, rad, m）
        velocity_old: 上一历元速度 [vn, ve, vd]
        velocity_new: 当前历元速度 [vn, ve, vd]
        dt: 时间间隔 (s)
    输出：
        lat_new, lon_new, height_new
    """
    vn0, ve0, vd0 = velocity_old
    vn1, ve1, vd1 = velocity_new

    # STEP1: 高程（先算，后面平均高程要用）
    # h_k ≈ h_{k-1} - 0.5 (vD_{k-1} + vD_k) Δt
    height_new = height - 0.5 * (vd0 + vd1) * dt
    h_bar = 0.5 * (height + height_new)

    # 曲率半径：积分周期内 RM 取常值（上一历元纬度）
    rm = meridian_radius(lat_rad)
    rn = prime_vertical_radius(lat_rad)

    # STEP2: 纬度
    # φ_k = φ_{k-1} + 0.5(vn_k + vn_{k-1}) / (RM + h_bar) * Δt
    lat_new = lat_rad + 0.5 * (vn0 + vn1) / (rm + h_bar) * dt

    # STEP3: 经度（用平均纬度）
    lat_bar = 0.5 * (lat_rad + lat_new)
    # 讲义/PPT：RN 也可用中间纬度；这里用平均纬度更稳一点
    rn_mid = prime_vertical_radius(lat_bar)
    lon_new = lon_rad + 0.5 * (ve0 + ve1) / ((rn_mid + h_bar) * np.cos(lat_bar)) * dt

    return float(lat_new), float(lon_new), float(height_new)
