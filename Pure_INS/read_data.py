# -*- coding: utf-8 -*-
"""
读取二进制 IMU / 参考结果，并做基本检查。
"""

import os
import numpy as np


def read_imu_bin(filepath):
    """
    读取 IMU.bin

    输入：
        filepath: 二进制文件路径
    输出：
        imu: ndarray, 形状 (N, 7)
             列含义: time, dtheta_x, dtheta_y, dtheta_z, dv_x, dv_y, dv_z
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError("找不到 IMU 文件: %s" % filepath)

    raw = np.fromfile(filepath, dtype=np.float64)
    if raw.size == 0:
        raise ValueError("IMU 文件为空: %s" % filepath)
    if raw.size % 7 != 0:
        raise ValueError(
            "IMU 文件长度不能被 7 整除: 元素数=%d, 文件=%s" % (raw.size, filepath)
        )

    imu = raw.reshape((-1, 7))
    _check_array(imu, name="IMU")
    return imu


def read_ref_bin(filepath):
    """
    读取 PureINS.bin / 参考真值

    输入：
        filepath: 二进制文件路径
    输出：
        ref: ndarray, 形状 (N, 10)
             列含义: time, lat_deg, lon_deg, h, vn, ve, vd, roll_deg, pitch_deg, heading_deg
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError("找不到参考结果文件: %s" % filepath)

    raw = np.fromfile(filepath, dtype=np.float64)
    if raw.size == 0:
        raise ValueError("参考结果文件为空: %s" % filepath)
    if raw.size % 10 != 0:
        raise ValueError(
            "参考结果长度不能被 10 整除: 元素数=%d, 文件=%s" % (raw.size, filepath)
        )

    ref = raw.reshape((-1, 10))
    _check_array(ref, name="REF")
    return ref


def _check_array(data, name="DATA"):
    """检查 NaN/Inf、时间是否总体递增。"""
    if not np.isfinite(data).all():
        bad = np.where(~np.isfinite(data))
        raise ValueError("%s 存在 NaN 或 Inf，首个位置: 行=%d 列=%d" % (name, bad[0][0], bad[1][0]))

    time = data[:, 0]
    dt = np.diff(time)
    if np.any(dt < 0):
        idx = int(np.where(dt < 0)[0][0])
        raise ValueError("%s 时间非递增，首次出现在第 %d 与 %d 行之间" % (name, idx, idx + 1))


def summarize_imu(imu):
    """
    打印 IMU 数据摘要。

    输入：imu (N,7)
    输出：dict 摘要信息
    """
    time = imu[:, 0]
    dt = np.diff(time)
    info = {
        "rows": imu.shape[0],
        "t_start": float(time[0]),
        "t_end": float(time[-1]),
        "duration_s": float(time[-1] - time[0]),
        "dt_mean": float(np.mean(dt)) if dt.size else float("nan"),
        "dt_median": float(np.median(dt)) if dt.size else float("nan"),
        "dt_min": float(np.min(dt)) if dt.size else float("nan"),
        "dt_max": float(np.max(dt)) if dt.size else float("nan"),
    }
    print("==== IMU 数据摘要 ====")
    print("行数: %d" % info["rows"])
    print("时间范围: %.6f ~ %.6f s (时长 %.3f s)" % (info["t_start"], info["t_end"], info["duration_s"]))
    print("采样间隔: 平均=%.6f s, 中位数=%.6f s, 最小=%.6f s, 最大=%.6f s"
          % (info["dt_mean"], info["dt_median"], info["dt_min"], info["dt_max"]))
    return info


def summarize_ref(ref):
    """打印参考结果摘要。"""
    time = ref[:, 0]
    info = {
        "rows": ref.shape[0],
        "t_start": float(time[0]),
        "t_end": float(time[-1]),
        "duration_s": float(time[-1] - time[0]),
    }
    print("==== 参考结果摘要 ====")
    print("行数: %d" % info["rows"])
    print("时间范围: %.6f ~ %.6f s (时长 %.3f s)" % (info["t_start"], info["t_end"], info["duration_s"]))
    return info


def apply_axis_map(imu, axis_map):
    """
    按配置对陀螺角增量和加速度速度增量做轴系调整。

    输入：
        imu: (N,7) 原始数据
        axis_map: {"x": (idx, sign), "y": (idx, sign), "z": (idx, sign)}
    输出：
        imu_adj: (N,7) 调整后的数据（不修改原始数组）
    """
    imu_adj = imu.copy()
    gyro = imu[:, 1:4]
    accl = imu[:, 4:7]

    gyro_new = np.zeros_like(gyro)
    accl_new = np.zeros_like(accl)
    for out_i, axis in enumerate(["x", "y", "z"]):
        src_i, sign = axis_map[axis]
        gyro_new[:, out_i] = sign * gyro[:, src_i]
        accl_new[:, out_i] = sign * accl[:, src_i]

    imu_adj[:, 1:4] = gyro_new
    imu_adj[:, 4:7] = accl_new
    return imu_adj
