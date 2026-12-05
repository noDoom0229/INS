# -*- coding: utf-8 -*-
"""基础单元测试：不依赖课程真实数据。"""

import os
import sys
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, ROOT)

from attitude import (
    euler_to_quaternion,
    quaternion_to_euler,
    quaternion_to_dcm,
    normalize_quaternion,
    update_attitude,
)
from coordinate import normal_gravity, gravity_n, meridian_radius, prime_vertical_radius
from velocity import sculling_velocity_increment
from position import update_position
from pure_ins import run_pure_ins


def test_euler_quat_roundtrip():
    roll, pitch, yaw = np.deg2rad([12.3, -4.5, 167.8])
    q = euler_to_quaternion(roll, pitch, yaw)
    r2, p2, y2 = quaternion_to_euler(q)
    assert abs(r2 - roll) < 1e-10
    assert abs(p2 - pitch) < 1e-10
    assert abs(y2 - yaw) < 1e-10


def test_dcm_orthonormal():
    q = euler_to_quaternion(*np.deg2rad([5.0, 10.0, -20.0]))
    C = quaternion_to_dcm(q)
    assert abs(np.linalg.det(C) - 1.0) < 1e-10
    assert np.allclose(C @ C.T, np.eye(3), atol=1e-10)


def test_gravity_positive():
    g = normal_gravity(np.deg2rad(30.0), 0.0)
    assert 9.7 < g < 9.9
    gn = gravity_n(np.deg2rad(30.0), 0.0)
    assert gn[0] == 0 and gn[1] == 0 and gn[2] > 0


def test_radii():
    lat = np.deg2rad(40.0)
    rm = meridian_radius(lat)
    rn = prime_vertical_radius(lat)
    assert 6.3e6 < rm < 6.5e6
    assert 6.3e6 < rn < 6.5e6


def test_sculling_single_sample():
    dv = np.array([0.01, 0.0, 0.0])
    dth = np.array([0.0, 0.02, 0.0])
    out = sculling_velocity_increment(dv, dth, use_two_sample=False)
    expect = dv + 0.5 * np.cross(dth, dv)
    assert np.allclose(out, expect)


def test_position_update_north():
    lat0 = np.deg2rad(30.0)
    lon0 = np.deg2rad(114.0)
    h0 = 10.0
    v0 = np.array([10.0, 0.0, 0.0])
    v1 = np.array([10.0, 0.0, 0.0])
    dt = 1.0
    lat1, lon1, h1 = update_position(lat0, lon0, h0, v0, v1, dt)
    assert lat1 > lat0
    assert abs(lon1 - lon0) < 1e-15
    assert abs(h1 - h0) < 1e-12


def test_static_short_ins():
    from coordinate import earth_rotation_n
    from attitude import quaternion_to_dcm, euler_to_quaternion

    dt = 0.01
    n = 200
    lat = np.deg2rad(30.0)
    lon = np.deg2rad(114.0)
    h = 20.0
    g = normal_gravity(lat, h)
    Cbn = quaternion_to_dcm(euler_to_quaternion(0.0, 0.0, 0.0))
    w_ib_b = Cbn.T @ earth_rotation_n(lat)
    t0 = 100.0
    imu = np.zeros((n, 7))
    imu[:, 0] = t0 + np.arange(n) * dt
    imu[:, 1:4] = w_ib_b * dt
    imu[:, 6] = -g * dt
    init = {
        "time": t0,
        "lat_rad": lat,
        "lon_rad": lon,
        "height": h,
        "velocity_n": np.zeros(3),
        "roll_rad": 0.0,
        "pitch_rad": 0.0,
        "heading_rad": 0.0,
    }
    nav = run_pure_ins(imu, init, use_two_sample=True)
    assert nav.shape[1] == 10
    assert np.linalg.norm(nav[-1, 4:7]) < 1e-3


def test_quat_norm_after_update():
    q = euler_to_quaternion(0.01, -0.02, 0.3)
    dth = np.array([1e-4, -2e-4, 5e-5])
    q2, zeta, C = update_attitude(
        q, dth, 0.01, np.deg2rad(30.0), 10.0, np.zeros(3), dtheta_prev=None
    )
    assert abs(np.linalg.norm(q2) - 1.0) < 1e-12


def test_rawimux_asc_parse():
    from read_data import read_imu_rawimux_asc
    import tempfile

    sample = """#RAWIMUXA,COM1,0,50.0,FINESTEERING,2442,100615.822,02000000,0dc5,17139;04,26,2442,100615.822043,33ba0000,-2453580,-51978,26661,2449,1285,-289*ceeaf04c
#RAWIMUXA,COM1,0,50.0,FINESTEERING,2442,100615.827,02000000,0dc5,17139;04,26,2442,100615.827043,33ba0000,-2447403,-51455,23019,5997,506,-248*9edd7c92
"""
    path = tempfile.mktemp(suffix=".ASC")
    with open(path, "w", encoding="utf-8") as f:
        f.write(sample)
    imu = read_imu_rawimux_asc(path)
    assert imu.shape == (2, 7)
    assert abs(imu[0, 0] - 100615.822043) < 1e-9
    # ISA100C: Zacc=-2453580 * 2e-8
    assert abs(imu[0, 6] - (-2453580 * 2.0e-8)) < 1e-15
    # Xgyro=-289 * 1e-9
    assert abs(imu[0, 1] - (-289 * 1.0e-9)) < 1e-18


if __name__ == "__main__":
    test_euler_quat_roundtrip()
    test_dcm_orthonormal()
    test_gravity_positive()
    test_radii()
    test_sculling_single_sample()
    test_position_update_north()
    test_quat_norm_after_update()
    test_static_short_ins()
    test_rawimux_asc_parse()
    print("全部基础测试通过。")
