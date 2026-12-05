# -*- coding: utf-8 -*-
"""
误差计算与正确性检查。
"""

import os
import numpy as np
from coordinate import blh_to_ne, meridian_radius, prime_vertical_radius


def angle_diff_deg(a_deg, b_deg):
    """
    角度差 (a-b)，结果折叠到 (-180, 180] 度。
    用于航向等跨越 ±180° 的情况。
    """
    d = np.asarray(a_deg, dtype=float) - np.asarray(b_deg, dtype=float)
    d = (d + 180.0) % 360.0 - 180.0
    return d


def align_by_time(nav, ref, max_dt=1.0e-3):
    """
    按时间戳对齐导航结果与参考结果。

    输入：
        nav, ref: (N,10) / (M,10)，第 0 列为 time
        max_dt: 允许的最大时间差 (s)
    输出：
        nav_a, ref_a: 对齐后的数组
    """
    t_nav = nav[:, 0]
    t_ref = ref[:, 0]

    # 参考时间在导航结果中找最近邻
    idx = np.searchsorted(t_nav, t_ref)
    idx = np.clip(idx, 1, len(t_nav) - 1)

    # 在 idx-1 与 idx 中选更近者
    left = idx - 1
    choose_right = np.abs(t_nav[idx] - t_ref) < np.abs(t_nav[left] - t_ref)
    idx = np.where(choose_right, idx, left)

    dt = np.abs(t_nav[idx] - t_ref)
    ok = dt <= max_dt
    if not np.any(ok):
        raise ValueError("无法对齐时间戳：请检查 IMU/参考结果时间范围是否一致")

    print("时间对齐: 参考 %d 点中成功匹配 %d 点 (阈值 %.3e s)" % (len(t_ref), np.sum(ok), max_dt))
    return nav[idx[ok]], ref[ok]


def compute_errors(nav_aligned, ref_aligned):
    """
    计算位置/速度/姿态误差。

    输出字典，每个值为长度 M 的一维数组：
        time,
        dlat_deg, dlon_deg, dh,
        dN_m, dE_m,   # 站心近似米制误差
        dvn, dve, dvd,
        droll_deg, dpitch_deg, dheading_deg
    """
    time = ref_aligned[:, 0]

    dlat = nav_aligned[:, 1] - ref_aligned[:, 1]
    dlon = nav_aligned[:, 2] - ref_aligned[:, 2]
    dh = nav_aligned[:, 3] - ref_aligned[:, 3]

    # 米制水平误差：以参考轨迹起点为站心原点
    lat0 = np.deg2rad(ref_aligned[0, 1])
    lon0 = np.deg2rad(ref_aligned[0, 2])
    dN = np.zeros(len(time))
    dE = np.zeros(len(time))
    for i in range(len(time)):
        n_nav, e_nav = blh_to_ne(
            np.deg2rad(nav_aligned[i, 1]),
            np.deg2rad(nav_aligned[i, 2]),
            nav_aligned[i, 3],
            lat0,
            lon0,
        )
        n_ref, e_ref = blh_to_ne(
            np.deg2rad(ref_aligned[i, 1]),
            np.deg2rad(ref_aligned[i, 2]),
            ref_aligned[i, 3],
            lat0,
            lon0,
        )
        dN[i] = n_nav - n_ref
        dE[i] = e_nav - e_ref

    err = {
        "time": time,
        "dlat_deg": dlat,
        "dlon_deg": dlon,
        "dh": dh,
        "dN_m": dN,
        "dE_m": dE,
        "dvn": nav_aligned[:, 4] - ref_aligned[:, 4],
        "dve": nav_aligned[:, 5] - ref_aligned[:, 5],
        "dvd": nav_aligned[:, 6] - ref_aligned[:, 6],
        "droll_deg": angle_diff_deg(nav_aligned[:, 7], ref_aligned[:, 7]),
        "dpitch_deg": angle_diff_deg(nav_aligned[:, 8], ref_aligned[:, 8]),
        "dheading_deg": angle_diff_deg(nav_aligned[:, 9], ref_aligned[:, 9]),
    }
    return err


def check_example_accuracy(err):
    """
    按讲义指标检查示例数据正确性，并打印统计。

    讲义要求（量级参考）：
        经纬度差 ~ 1e-7 deg
        高程差 <= 2 m
        速度差 ~ 1e-5 ~ 1e-4 m/s
        姿态差 ~ 1e-7 deg
    """
    def _stats(name, arr, soft_limit=None, hard_limit=None):
        abs_arr = np.abs(arr)
        rms = float(np.sqrt(np.mean(arr ** 2)))
        mx = float(np.max(abs_arr))
        mean = float(np.mean(arr))
        print("%-14s mean=%+.3e  rms=%.3e  max| |=%.3e" % (name, mean, rms, mx))
        ok = True
        if hard_limit is not None and mx > hard_limit:
            ok = False
            print("  -> 未满足硬指标 (<= %.3e)" % hard_limit)
        elif soft_limit is not None and mx > soft_limit * 50:
            # 软指标：允许一定余量；若大很多则提示
            print("  -> 提示：明显大于讲义量级 (~%.1e)，请按排查清单检查算法" % soft_limit)
            ok = False
        return ok

    print("==== 与参考结果差异统计 ====")
    ok = True
    ok &= _stats("dlat(deg)", err["dlat_deg"], soft_limit=1.0e-7)
    ok &= _stats("dlon(deg)", err["dlon_deg"], soft_limit=1.0e-7)
    ok &= _stats("dh(m)", err["dh"], hard_limit=2.0)
    ok &= _stats("dvn(m/s)", err["dvn"], soft_limit=1.0e-4)
    ok &= _stats("dve(m/s)", err["dve"], soft_limit=1.0e-4)
    ok &= _stats("dvd(m/s)", err["dvd"], soft_limit=1.0e-4)
    ok &= _stats("droll(deg)", err["droll_deg"], soft_limit=1.0e-7)
    ok &= _stats("dpitch(deg)", err["dpitch_deg"], soft_limit=1.0e-7)
    ok &= _stats("dheading(deg)", err["dheading_deg"], soft_limit=1.0e-7)

    if ok:
        print("结论：差异大致落在讲义要求量级附近（或高程硬指标满足）。")
    else:
        print("结论：存在未达标项。请按 README / 讲义排查顺序检查，不要人为改结果。")
    return ok


def error_stats_rows(err, name=""):
    """
    计算误差统计行：[(名称, 对比项, max| |, RMS, 末端值), ...]
    """
    items = [
        ("北向位置/m", "dN_m"),
        ("东向位置/m", "dE_m"),
        ("高程/m", "dh"),
        ("北向速度/(m/s)", "dvn"),
        ("东向速度/(m/s)", "dve"),
        ("地向速度/(m/s)", "dvd"),
        ("横滚/(°)", "droll_deg"),
        ("俯仰/(°)", "dpitch_deg"),
        ("航向/(°)", "dheading_deg"),
    ]
    rows = []
    for lab, key in items:
        if key not in err:
            continue
        e = np.asarray(err[key], dtype=float)
        mx = float(np.max(np.abs(e)))
        rms = float(np.sqrt(np.mean(e ** 2)))
        end = float(e[-1])
        rows.append((name, lab, mx, rms, end))
    return rows


def print_error_stats(err, title="误差统计"):
    """打印单组误差的 max| | / RMS / 末端值。"""
    rows = error_stats_rows(err, name="")
    print("==== %s ====" % title)
    print("%-16s %12s %12s %12s" % ("对比项", "最大差", "RMS", "末端"))
    for _nm, lab, mx, rms, end in rows:
        print("%-16s %12.4g %12.4g %12.4g" % (lab, mx, rms, end))


def print_zupt_compare_stats(err_off, err_on):
    """打印纯惯导 vs 零速修正对照表。"""
    if err_off is None or err_on is None:
        print("无误差数据，跳过统计表。")
        return
    rows_off = error_stats_rows(err_off, "纯惯导")
    rows_on = error_stats_rows(err_on, "零速修正")
    print("==== 纯惯导 vs 零速修正 误差统计 ====")
    print("%-8s %-16s %12s %12s %12s" % ("方案", "对比项", "最大差", "RMS", "末端"))
    for r in rows_off + rows_on:
        print("%-8s %-16s %12.4g %12.4g %12.4g" % r)
    # 水平位置辅助量
    h_off = np.hypot(err_off["dN_m"], err_off["dE_m"])
    h_on = np.hypot(err_on["dN_m"], err_on["dE_m"])
    print(
        "%-8s %-16s %12.4g %12.4g %12.4g"
        % ("纯惯导", "水平位置/m", float(np.max(h_off)), float(np.sqrt(np.mean(h_off ** 2))), float(h_off[-1]))
    )
    print(
        "%-8s %-16s %12.4g %12.4g %12.4g"
        % ("零速修正", "水平位置/m", float(np.max(h_on)), float(np.sqrt(np.mean(h_on ** 2))), float(h_on[-1]))
    )


def load_error_csv(filepath):
    """读取 save_error_csv 写出的误差文件。"""
    data = np.genfromtxt(filepath, delimiter=",", names=True)
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def save_nav_csv(nav, filepath):
    """保存导航结果为 CSV。"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    header = "time,lat_deg,lon_deg,height,vn,ve,vd,roll_deg,pitch_deg,heading_deg"
    np.savetxt(filepath, nav, delimiter=",", header=header, comments="")
    print("已保存导航结果: %s" % filepath)


def save_error_csv(err, filepath):
    """保存误差为 CSV。"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    keys = [
        "time",
        "dlat_deg",
        "dlon_deg",
        "dh",
        "dN_m",
        "dE_m",
        "dvn",
        "dve",
        "dvd",
        "droll_deg",
        "dpitch_deg",
        "dheading_deg",
    ]
    data = np.column_stack([err[k] for k in keys])
    np.savetxt(filepath, data, delimiter=",", header=",".join(keys), comments="")
    print("已保存误差结果: %s" % filepath)


def nav_to_ne_trajectory(nav):
    """
    把导航结果转为以起点为原点的站心 NE 轨迹。

    输出：
        time, N, E, h
    """
    lat0 = np.deg2rad(nav[0, 1])
    lon0 = np.deg2rad(nav[0, 2])
    n_list = []
    e_list = []
    for i in range(len(nav)):
        n, e = blh_to_ne(
            np.deg2rad(nav[i, 1]),
            np.deg2rad(nav[i, 2]),
            nav[i, 3],
            lat0,
            lon0,
        )
        n_list.append(n)
        e_list.append(e)
    return nav[:, 0], np.asarray(n_list), np.asarray(e_list), nav[:, 3]
