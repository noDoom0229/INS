# -*- coding: utf-8 -*-
"""
地球椭球、曲率半径、地球自转/运输角速度、正常重力、站心坐标。

公式来源：
- RM, RN: 讲义 (38)(39) / PPT 附录2
- 正常重力: 讲义 (34)(35)，GRS80
- ω_ie^n, ω_en^n: PPT 姿态/速度更新页
- 站心 NE: 讲义 (36)(37)
"""

import numpy as np
from config import EARTH


def meridian_radius(lat_rad, earth=None):
    """
    子午圈曲率半径 RM

    输入：lat_rad 纬度(rad)
    输出：RM (m)
    公式：RM = a(1-e^2) / (1-e^2 sin^2 φ)^(3/2)
    """
    if earth is None:
        earth = EARTH
    a = earth["a"]
    e2 = earth["e2"]
    s = np.sin(lat_rad)
    return a * (1.0 - e2) / (1.0 - e2 * s * s) ** 1.5


def prime_vertical_radius(lat_rad, earth=None):
    """
    卯酉圈曲率半径 RN

    输入：lat_rad 纬度(rad)
    输出：RN (m)
    公式：RN = a / sqrt(1-e^2 sin^2 φ)
    """
    if earth is None:
        earth = EARTH
    a = earth["a"]
    e2 = earth["e2"]
    s = np.sin(lat_rad)
    return a / np.sqrt(1.0 - e2 * s * s)


def earth_rotation_n(lat_rad, earth=None):
    """
    地球自转角速度在 n 系投影 ω_ie^n

    输入：lat_rad (rad)
    输出：长度 3 的 ndarray [北, 东, 地]
    公式：ω_ie^n = [ω_e cosφ, 0, -ω_e sinφ]^T
    """
    if earth is None:
        earth = EARTH
    we = earth["omega_e"]
    return np.array([we * np.cos(lat_rad), 0.0, -we * np.sin(lat_rad)], dtype=float)


def transport_rate_n(lat_rad, height, velocity_n, earth=None):
    """
    导航系相对地球的运输角速度 ω_en^n

    输入：
        lat_rad: 纬度(rad)
        height: 高程(m)
        velocity_n: [vn, ve, vd] (m/s)
    输出：ω_en^n (3,)
    公式：
        ω_en^n = [ ve/(RN+h),  -vn/(RM+h),  -ve*tanφ/(RN+h) ]^T
    """
    if earth is None:
        earth = EARTH
    vn, ve, _vd = velocity_n
    rm = meridian_radius(lat_rad, earth)
    rn = prime_vertical_radius(lat_rad, earth)
    return np.array(
        [
            ve / (rn + height),
            -vn / (rm + height),
            -ve * np.tan(lat_rad) / (rn + height),
        ],
        dtype=float,
    )


def normal_gravity(lat_rad, height):
    """
    GRS80 正常重力标量 g(φ,h)，单位 m/s^2

    讲义公式 (34)(35)：
        g0 = 9.7803267715 * (1 + 0.0052790414*sin^2φ + 0.0000232718*sin^4φ)
        g  = g0 - (3.087691089e-6 - 4.397731e-9*sin^2φ)*h + 0.721e-12*h^2

    注意：φ 必须是弧度，h 单位米。
    """
    s2 = np.sin(lat_rad) ** 2
    s4 = s2 * s2
    g0 = 9.7803267715 * (1.0 + 0.0052790414 * s2 + 0.0000232718 * s4)
    g = g0 - (3.087691089e-6 - 4.397731e-9 * s2) * height + 0.721e-12 * (height ** 2)
    return float(g)


def gravity_n(lat_rad, height):
    """
    NED 导航系下的重力向量 g^n = [0, 0, g]^T
    （地向为正，与讲义/PPT NED 定义一致）
    """
    g = normal_gravity(lat_rad, height)
    return np.array([0.0, 0.0, g], dtype=float)


def blh_to_ne(lat_rad, lon_rad, height, lat0_rad, lon0_rad, height0=None, earth=None):
    """
    经纬度转站心北东坐标（小范围近似，讲义 36/37）

    N = (φ - φ0) * (RM + h)
    E = (λ - λ0) * (RN + h) * cosφ

    输入单位：rad / m
    输出：N, E (m)
    """
    if earth is None:
        earth = EARTH
    if height0 is None:
        # 讲义公式用当前点高程 h；小范围内用当前 h 或平均 h 均可
        h_use = height
    else:
        h_use = 0.5 * (height + height0)

    rm = meridian_radius(lat0_rad, earth)
    rn = prime_vertical_radius(lat0_rad, earth)
    n = (lat_rad - lat0_rad) * (rm + h_use)
    e = (lon_rad - lon0_rad) * (rn + h_use) * np.cos(lat_rad)
    return float(n), float(e)


def skew(v):
    """
    反对称矩阵 (v×)

    输入：长度 3 向量
    输出：3x3 矩阵
    """
    x, y, z = v
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=float,
    )
