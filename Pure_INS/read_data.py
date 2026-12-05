# -*- coding: utf-8 -*-
"""
读取二进制 IMU / 参考结果，并做基本检查。
"""

import os
import numpy as np


def diagnose_imu_file(filepath):
    """
    打印 IMU 文件的基本二进制信息，帮助判断格式。
    不修改文件，只做诊断。
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError("找不到文件: %s" % filepath)

    size = os.path.getsize(filepath)
    print("==== IMU 文件诊断 ====")
    print("路径: %s" % filepath)
    print("字节数: %d" % size)
    print("若按 float64: 元素数=%d, 能否整除7: %s"
          % (size // 8, "是" if (size // 8) % 7 == 0 and size % 8 == 0 else "否"))
    print("若按 float32: 元素数=%d, 能否整除7: %s"
          % (size // 4, "是" if (size // 4) % 7 == 0 and size % 4 == 0 else "否"))

    with open(filepath, "rb") as f:
        head = f.read(64)
    print("文件头(hex前64字节):")
    print(" ".join("%02X" % b for b in head))

    # 粗略判断：示例 IMU.bin 通常是“很像随机浮点”的二进制；
    # 串口原始包常出现较多可打印控制/固定帧头。
    printable = sum(1 for b in head if 32 <= b <= 126)
    zero_ratio = head.count(0) / max(len(head), 1)
    print("文件头可打印ASCII比例: %.2f, 零字节比例: %.2f" % (printable / max(len(head), 1), zero_ratio))
    if size % 8 != 0 or (size // 8) % 7 != 0:
        print("结论: 这不是讲义示例那种【每历元7个float64】的纯增量文件。")
        print("常见原因: 放进了串口原始录包(.DAT/.BIN)，而不是格式转换后的增量IMU。")
        print("请寻找助教/课程提供的转换后数据，例如 .imd 或转换脚本输出的7列bin/txt。")


def read_imu_bin(filepath):
    """
    读取 IMU.bin（讲义格式）

    输入：
        filepath: 二进制文件路径
    输出：
        imu: ndarray, 形状 (N, 7)
             列含义: time, dtheta_x, dtheta_y, dtheta_z, dv_x, dv_y, dv_z
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError("找不到 IMU 文件: %s" % filepath)

    size = os.path.getsize(filepath)
    raw = np.fromfile(filepath, dtype=np.float64)
    if raw.size == 0:
        raise ValueError("IMU 文件为空: %s" % filepath)
    if raw.size % 7 != 0:
        diagnose_imu_file(filepath)
        raise ValueError(
            "IMU 文件不是讲义7列float64格式。\n"
            "字节数=%d, float64元素数=%d (不能被7整除)。\n"
            "文件=%s\n"
            "请不要用串口原始包；请换成与示例 IMU.bin 相同格式的增量数据，"
            "或提供转换后的文本/二进制格式说明。"
            % (size, raw.size, filepath)
        )

    imu = raw.reshape((-1, 7))
    _check_array(imu, name="IMU")
    return imu


def read_ref_bin(filepath):
    """
    读取 PureINS.bin / 二进制参考真值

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


def read_ref_txt(filepath):
    """
    读取助教/迈普时空等软件导出的文本参考真值。

    支持带长文件头的格式，数据行典型列为：
        Week  GPSTime  Latitude  Longitude  H-Ell  Vel-N  Vel-E  Vel-D
        Roll  Pitch  Heading  ...（后面零偏列可忽略）

    输出统一为 (N,10)：
        time(=GPSTime), lat_deg, lon_deg, h, vn, ve, vd, roll_deg, pitch_deg, heading_deg
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError("找不到参考结果文件: %s" % filepath)

    rows = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 跳过表头/说明行
            if line.startswith("+") or line.startswith("-") or line.startswith("----"):
                continue
            if "Week" in line and "GPSTime" in line:
                continue
            if line.startswith("(Wk)") or "END OF HEADER" in line:
                continue

            parts = line.split()
            # 至少要有: Week, GPSTime, Lat, Lon, H, Vn, Ve, Vd, Roll, Pitch, Heading
            if len(parts) < 11:
                continue
            try:
                # parts[0]=Week, parts[1]=GPSTime, ...
                vals = [float(x) for x in parts[1:11]]
            except ValueError:
                continue
            rows.append(vals)

    if not rows:
        raise ValueError("未能从文本参考真值中解析出任何数据行: %s" % filepath)

    ref = np.asarray(rows, dtype=float)
    _check_array(ref, name="REF_TXT")
    print("已读取文本参考真值: %d 行  (%s)" % (ref.shape[0], filepath))
    return ref


def read_ref_auto(filepath):
    """
    自动识别参考真值格式：
    - .bin / 无扩展名按二进制 10 列 double
    - .txt / .nav / .ref 等文本按 read_ref_txt
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext in [".txt", ".nav", ".ref", ".out", ".asc"]:
        return read_ref_txt(filepath)
    if ext == ".bin" or ext == "":
        return read_ref_bin(filepath)
    # 先尝试文本，失败再试二进制
    try:
        return read_ref_txt(filepath)
    except Exception:
        return read_ref_bin(filepath)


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
