# -*- coding: utf-8 -*-
"""实验三配置：路径、初值、地球参数、零速区间。角度在本文件用 deg，程序内部转 rad。"""

import os
import numpy as np

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

EXAMPLE_IMU_FILE = os.path.join(DATA_DIR, "IMU.bin")
EXAMPLE_REF_FILE = os.path.join(DATA_DIR, "PureINS.bin")
CART_IMU_FILE = os.path.join(DATA_DIR, "ReceivedTofile-COM6-2026_10_26_11-56-40.ASC")
CART_IMU_CONVERTED_BIN = os.path.join(DATA_DIR, "cart_IMU_increment.bin")
CART_REF_FILE = os.path.join(DATA_DIR, "cart_ref.txt")

# GRS80
EARTH = {
    "a": 6378137.0,
    "b": 6356752.3141,
    "f": 1.0 / 298.257222101,
    "e2": None,
    "omega_e": 7.292115e-5,
}
EARTH["e2"] = EARTH["f"] * (2.0 - EARTH["f"])

# 示例初值（讲义，deg）
EXAMPLE_INIT = {
    "time_s": 91620.0,
    "lat_deg": 23.1373950708,
    "lon_deg": 113.3713651222,
    "height_m": 2.175,
    "vn_mps": 0.0,
    "ve_mps": 0.0,
    "vd_mps": 0.0,
    "roll_deg": 0.0107951084511778,
    "pitch_deg": -2.14251290749072,
    "heading_deg": -75.7498049314083,
}

# 小推车初值；from_ref 时位置/姿态从 cart_ref.txt 读取，速度仍为 0
CART_INIT = {
    "time_s": 100617.012,
    "lat_deg": None,
    "lon_deg": None,
    "height_m": None,
    "vn_mps": 0.0,
    "ve_mps": 0.0,
    "vd_mps": 0.0,
    "roll_deg": None,
    "pitch_deg": None,
    "heading_deg": None,
    "attitude_source": "from_ref",
}

# 调整后应为前-右-下；当前数据已是前右下，恒等映射
AXIS_MAP_EXAMPLE = {"x": (0, 1), "y": (1, 1), "z": (2, 1)}
AXIS_MAP_CART = {"x": (0, 1), "y": (1, 1), "z": (2, 1)}

ENABLE_ZUPT = False
ZERO_VELOCITY_INTERVALS = [
    (100617.012, 100947.259),
    (101194.109, 101256.266),
    (101500.511, 101570.048),
    (101814.038, 101879.000),
    (102119.370, 102180.766),
    (102420.541, 102743.998),
]

USE_TWO_SAMPLE = True
OUTPUT_STRIDE = 1


def init_to_si(init_dict):
    """把 deg 初值转为内部用的 rad / SI。"""
    required = ["time_s", "lat_deg", "lon_deg", "height_m"]
    for key in required:
        if init_dict.get(key) is None:
            raise ValueError("初始条件缺少: %s" % key)
    for key in ["roll_deg", "pitch_deg", "heading_deg"]:
        if init_dict.get(key) is None:
            raise ValueError("初始姿态缺少: %s" % key)

    return {
        "time": float(init_dict["time_s"]),
        "lat_rad": np.deg2rad(float(init_dict["lat_deg"])),
        "lon_rad": np.deg2rad(float(init_dict["lon_deg"])),
        "height": float(init_dict["height_m"]),
        "velocity_n": np.array(
            [init_dict["vn_mps"], init_dict["ve_mps"], init_dict["vd_mps"]],
            dtype=float,
        ),
        "roll_rad": np.deg2rad(float(init_dict["roll_deg"])),
        "pitch_rad": np.deg2rad(float(init_dict["pitch_deg"])),
        "heading_rad": np.deg2rad(float(init_dict["heading_deg"])),
    }
