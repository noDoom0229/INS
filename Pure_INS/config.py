# -*- coding: utf-8 -*-
"""
实验三：纯惯导程序配置文件

使用方法：
1. 把数据文件放到 data/ 目录
2. 按需要修改示例数据 / 小推车初值、零速区间等
3. 在 main.py 中选择运行模式

单位约定（计算过程）：
- 经纬度、姿态角：内部一律用弧度 (rad)
- 本文件中“初始姿态/位置”按讲义习惯用“度 (deg)”填写，程序读取后再转换
"""

import os
import numpy as np

# ------------------------------------------------------------
# 路径
# ------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
OUTPUT_DIR = os.path.join(ROOT_DIR, "output")

# 示例数据（讲义给定）
EXAMPLE_IMU_FILE = os.path.join(DATA_DIR, "IMU.bin")
EXAMPLE_REF_FILE = os.path.join(DATA_DIR, "PureINS.bin")

# 小推车实测数据（请按实际文件名修改）
# 推荐直接使用 NovAtel 导出的 ASCII（含 #RAWIMUXA），不要用 NovAtelConvert 得到的协议 bin
CART_IMU_FILE = os.path.join(
    DATA_DIR, "ReceivedTofile-COM6-2026_10_26_11-56-40.ASC"
)
# 首次解析 ASC 后可自动另存下面这个 bin，下次想加快可读它（7列float64）
CART_IMU_CONVERTED_BIN = os.path.join(DATA_DIR, "cart_IMU_increment.bin")
# 助教参考真值：支持 .bin（10列double）或迈普/GINS 导出的 .txt
CART_REF_FILE = os.path.join(DATA_DIR, "cart_ref.txt")

# ------------------------------------------------------------
# 地球椭球：GRS80（讲义：参考结果采用 GRS80）
# 参数参考 PPT 附录2
# ------------------------------------------------------------
EARTH = {
    "a": 6378137.0,                 # 长半轴 (m)
    "b": 6356752.3141,              # 短半轴 (m)
    "f": 1.0 / 298.257222101,       # 扁率
    "e2": None,                     # 第一偏心率平方，下面自动算
    "omega_e": 7.292115e-5,         # 地球自转角速度 (rad/s)
}
EARTH["e2"] = EARTH["f"] * (2.0 - EARTH["f"])

# ------------------------------------------------------------
# 示例数据初始条件（讲义原样，角度单位：deg）
# ------------------------------------------------------------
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

# ------------------------------------------------------------
# 小推车实测初始条件（请按你的实验填写，不要套用示例初值）
#
# 你的参考真值是 100C + 迈普松组合结果，惯导精度不足以可靠自寻北，
# 因此推荐 attitude_source = "from_ref"：
#   程序会在 CART_REF_FILE 中找与 time_s 最近的一行，读取位置和姿态。
# 速度仍强制设为 0（静止起步假设）。
#
# time_s 怎么选：
#   - 至少填参考真值开始附近的时间，例如你文件第一行 GPSTime ≈ 100617.012
#   - 更好：填“初始静止结束、开始推行”的时刻（实验记录 / 看速度开始变大）
# ------------------------------------------------------------
CART_INIT = {
    "time_s": 100617.012,    # GPS周内秒；可改成你真正开始推行的时刻
    "lat_deg": None,         # from_ref 时可不填
    "lon_deg": None,
    "height_m": None,
    "vn_mps": 0.0,
    "ve_mps": 0.0,
    "vd_mps": 0.0,
    "roll_deg": None,        # from_ref 时可不填
    "pitch_deg": None,
    "heading_deg": None,
    "attitude_source": "from_ref",
}

# ------------------------------------------------------------
# IMU 轴系调整
# 约定：调整后应为前-右-下 (Forward-Right-Down)
# 你已确认小推车原始数据已是 xyz=前右下，因此默认不做变换
#
# 映射含义：adjusted = sign * raw[axis_index]
# 例如实验二示例公式(33)：x<-y, y<-x, z<-(-z)
#   AXIS_MAP_CART = {"x": (1, 1), "y": (0, 1), "z": (2, -1)}
# ------------------------------------------------------------
AXIS_MAP_EXAMPLE = {
    "x": (0, 1),
    "y": (1, 1),
    "z": (2, 1),
}
AXIS_MAP_CART = {
    "x": (0, 1),
    "y": (1, 1),
    "z": (2, 1),
}

# ------------------------------------------------------------
# 零速修正（ZUPT）
# 仅在小推车模式使用；示例数据默认关闭
# 区间单位：与 IMU 时间戳相同的秒
# 请根据实验记录填写，不要凭空假设
# ------------------------------------------------------------
ENABLE_ZUPT = False
# 由模式 6) suggest_zupt 根据 cart_ref.txt 速度自动建议（可按实验记录微调）
ZERO_VELOCITY_INTERVALS = [
    (100617.012, 100947.259),  # 初始静止约 5.5 min
    (101194.109, 101256.266),  # 中间静止约 1 min
    (101500.511, 101570.048),
    (101814.038, 101879.000),
    (102119.370, 102180.766),
    (102420.541, 102743.998),  # 结束静止约 5.4 min
]

# ------------------------------------------------------------
# 算法选项
# ------------------------------------------------------------
# True: 按 PPT 使用双子样圆锥/划桨补偿（需缓存上一历元增量）
# 第一个历元无历史时自动退化为单子样
USE_TWO_SAMPLE = True

# 输出降采样：每隔多少个历元保存一次结果（1=全部保存）
# 完整示例数据很长时，可先设为 10 加快绘图；最终报告建议用 1
OUTPUT_STRIDE = 1


def init_to_si(init_dict):
    """
    把配置里的初始条件转换为程序内部 SI / 弧度单位。

    输入：含 deg 的字典
    输出：字典
        time, lat_rad, lon_rad, height,
        velocity_n (3,),
        roll_rad, pitch_rad, heading_rad
    """
    required = ["time_s", "lat_deg", "lon_deg", "height_m"]
    for key in required:
        if init_dict.get(key) is None:
            raise ValueError("初始条件缺少必要字段: %s，请在 config.py 中填写" % key)

    for key in ["roll_deg", "pitch_deg", "heading_deg"]:
        if init_dict.get(key) is None:
            raise ValueError("初始姿态缺少字段: %s，请填写或改用 from_ref" % key)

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
