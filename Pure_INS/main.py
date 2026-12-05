# -*- coding: utf-8 -*-
"""
实验三主程序：纯惯导动态导航定位

运行方式（在 Pure_INS 目录下）：
    python main.py                  # 交互选择模式
    python main.py example          # 示例数据验证
    python main.py cart             # 小推车（默认不开 ZUPT）
    python main.py cart_zupt        # 小推车：无ZUPT vs 有ZUPT 对比
    python main.py selftest         # 不依赖真实数据的合成自检

数据文件请放在 data/ 目录，详见 README.md
"""

import os
import sys

# 保证从任意工作目录启动都能找到本目录模块
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
os.chdir(THIS_DIR)

import numpy as np

import config
from config import init_to_si
from read_data import (
    read_imu_bin,
    read_imu_auto,
    read_ref_bin,
    read_ref_auto,
    summarize_imu,
    summarize_ref,
    apply_axis_map,
)
from pure_ins import run_pure_ins
from analysis import (
    align_by_time,
    compute_errors,
    check_example_accuracy,
    save_nav_csv,
    save_error_csv,
    print_error_stats,
    print_zupt_compare_stats,
)
from plot_result import (
    plot_example_errors,
    plot_cart_results,
    plot_cart_errors,
    plot_zupt_compare,
)


def ensure_output_dir():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)


def load_init_from_ref(ref, time_s):
    """
    从参考真值中读取与初始时刻最近的位置/姿态。
    速度按静止起步设为 0。
    """
    idx = int(np.argmin(np.abs(ref[:, 0] - time_s)))
    row = ref[idx]
    print("从参考真值取初值: 最近时间=%.6f (目标 %.6f), 行号=%d" % (row[0], time_s, idx))
    init = dict(config.CART_INIT)
    init["time_s"] = float(time_s)
    init["lat_deg"] = float(row[1])
    init["lon_deg"] = float(row[2])
    init["height_m"] = float(row[3])
    init["vn_mps"] = 0.0
    init["ve_mps"] = 0.0
    init["vd_mps"] = 0.0
    init["roll_deg"] = float(row[7])
    init["pitch_deg"] = float(row[8])
    init["heading_deg"] = float(row[9])
    return init


def run_example():
    """第一部分：示例数据处理与正确性验证。"""
    print("\n======== 模式: 示例数据 ========")
    ensure_output_dir()

    if not os.path.isfile(config.EXAMPLE_IMU_FILE):
        print("缺少文件: %s" % config.EXAMPLE_IMU_FILE)
        print("请把课程提供的 IMU.bin 放到 Pure_INS/data/ 后重试。")
        return False
    if not os.path.isfile(config.EXAMPLE_REF_FILE):
        print("缺少文件: %s" % config.EXAMPLE_REF_FILE)
        print("请把课程提供的 PureINS.bin 放到 Pure_INS/data/ 后重试。")
        return False

    imu_raw = read_imu_bin(config.EXAMPLE_IMU_FILE)
    ref = read_ref_bin(config.EXAMPLE_REF_FILE)
    summarize_imu(imu_raw)
    summarize_ref(ref)

    # 示例数据讲义已说明 b 系为前-右-下，默认恒等映射
    imu = apply_axis_map(imu_raw, config.AXIS_MAP_EXAMPLE)

    init_si = init_to_si(config.EXAMPLE_INIT)
    nav = run_pure_ins(
        imu=imu,
        init_si=init_si,
        use_two_sample=config.USE_TWO_SAMPLE,
        enable_zupt=False,
        output_stride=config.OUTPUT_STRIDE,
    )

    out_nav = os.path.join(config.OUTPUT_DIR, "example_nav.csv")
    save_nav_csv(nav, out_nav)

    nav_a, ref_a = align_by_time(nav, ref, max_dt=1.0e-2)
    err = compute_errors(nav_a, ref_a)
    out_err = os.path.join(config.OUTPUT_DIR, "example_err.csv")
    save_error_csv(err, out_err)
    ok = check_example_accuracy(err)

    plot_example_errors(err, config.OUTPUT_DIR)
    return ok


def _prepare_cart_imu_and_init():
    """读取小推车 IMU，并准备初始条件。"""
    if not os.path.isfile(config.CART_IMU_FILE):
        print("缺少文件: %s" % config.CART_IMU_FILE)
        print("请把实测 IMU 放到该路径，或在 config.py 中修改 CART_IMU_FILE。")
        return None, None

    # 优先读 ASC(RAWIMUX)；若已有转换后的增量 bin 且 ASC 不存在，可读 bin
    imu_path = config.CART_IMU_FILE
    if (not os.path.isfile(imu_path)) and os.path.isfile(config.CART_IMU_CONVERTED_BIN):
        imu_path = config.CART_IMU_CONVERTED_BIN
        print("未找到 ASC，改用已转换增量 bin: %s" % imu_path)

    save_bin = None
    if imu_path.lower().endswith((".asc", ".txt", ".log")):
        save_bin = config.CART_IMU_CONVERTED_BIN

    imu_raw = read_imu_auto(imu_path, save_converted_bin=save_bin)
    summarize_imu(imu_raw)
    imu = apply_axis_map(imu_raw, config.AXIS_MAP_CART)

    init_cfg = dict(config.CART_INIT)
    if init_cfg.get("attitude_source") == "from_ref":
        if not os.path.isfile(config.CART_REF_FILE):
            raise FileNotFoundError(
                "attitude_source=from_ref，但找不到参考真值: %s" % config.CART_REF_FILE
            )
        ref = read_ref_auto(config.CART_REF_FILE)
        summarize_ref(ref)
        if init_cfg.get("time_s") is None:
            init_cfg["time_s"] = float(ref[0, 0])
        init_cfg = load_init_from_ref(ref, init_cfg["time_s"])
        print(
            "已设置小推车初值: t=%.3f  lat=%.10f  lon=%.10f  h=%.3f  "
            "roll=%.6f  pitch=%.6f  heading=%.6f"
            % (
                init_cfg["time_s"],
                init_cfg["lat_deg"],
                init_cfg["lon_deg"],
                init_cfg["height_m"],
                init_cfg["roll_deg"],
                init_cfg["pitch_deg"],
                init_cfg["heading_deg"],
            )
        )
    else:
        missing = [
            k
            for k in [
                "time_s",
                "lat_deg",
                "lon_deg",
                "height_m",
                "roll_deg",
                "pitch_deg",
                "heading_deg",
            ]
            if init_cfg.get(k) is None
        ]
        if missing:
            raise ValueError(
                "小推车初始条件未填写完整: %s\n请编辑 config.py 中的 CART_INIT。"
                % (", ".join(missing))
            )

    init_si = init_to_si(init_cfg)
    return imu, init_si


def run_cart(enable_zupt=False, tag=None):
    """第二部分：小推车实测数据处理。"""
    mode_name = "小推车(ZUPT开)" if enable_zupt else "小推车(ZUPT关)"
    print("\n======== 模式: %s ========" % mode_name)
    ensure_output_dir()

    imu, init_si = _prepare_cart_imu_and_init()
    if imu is None:
        return None

    if enable_zupt and len(config.ZERO_VELOCITY_INTERVALS) == 0:
        print("警告: 已启用零速修正，但 ZERO_VELOCITY_INTERVALS 为空。")
        print("请在 config.py 中按实验记录填写静止区间。")

    nav = run_pure_ins(
        imu=imu,
        init_si=init_si,
        use_two_sample=config.USE_TWO_SAMPLE,
        enable_zupt=enable_zupt,
        zupt_intervals=config.ZERO_VELOCITY_INTERVALS,
        output_stride=config.OUTPUT_STRIDE,
    )

    if tag is None:
        tag = "cart_zupt" if enable_zupt else "cart"
    out_nav = os.path.join(config.OUTPUT_DIR, "%s_nav.csv" % tag)
    save_nav_csv(nav, out_nav)

    ref = None
    err = None
    if os.path.isfile(config.CART_REF_FILE):
        ref = read_ref_auto(config.CART_REF_FILE)
        summarize_ref(ref)
        # 文本真值采样率可能很高，对齐阈值略放宽
        nav_a, ref_a = align_by_time(nav, ref, max_dt=2.0e-2)
        err = compute_errors(nav_a, ref_a)
        save_error_csv(err, os.path.join(config.OUTPUT_DIR, "%s_err.csv" % tag))
        print_error_stats(err, title="%s 误差统计" % tag)
        plot_cart_errors(err, config.OUTPUT_DIR, prefix=tag)
    else:
        print("未找到小推车参考真值，跳过误差曲线（仅输出导航结果与轨迹）。")

    plot_cart_results(nav, config.OUTPUT_DIR, prefix=tag, ref=ref)
    return {"nav": nav, "err": err, "ref": ref}


def run_cart_zupt_compare():
    """第三部分：零速修正对比。"""
    print("\n======== 模式: 零速修正对比 ========")
    off = run_cart(enable_zupt=False, tag="cart_nozupt")
    if off is None:
        return False
    on = run_cart(enable_zupt=True, tag="cart_zupt")
    if on is None:
        return False
    plot_zupt_compare(
        off["nav"],
        on["nav"],
        config.OUTPUT_DIR,
        err_off=off["err"],
        err_on=on["err"],
        ref=off["ref"] if off["ref"] is not None else on["ref"],
    )
    print_zupt_compare_stats(off["err"], on["err"])
    print("零速修正对比图已输出到 output/")
    return True


def run_selftest():
    """
    不依赖真实课程数据的合成自检。
    目的：检查模块能否跑通、四元数模长、静止时速度是否大致抵消重力。
    """
    print("\n======== 模式: 合成自检 ========")
    ensure_output_dir()

    from attitude import euler_to_quaternion, quaternion_to_euler, quaternion_to_dcm
    from coordinate import normal_gravity

    roll0, pitch0, yaw0 = np.deg2rad([10.0, -20.0, 30.0])
    q = euler_to_quaternion(roll0, pitch0, yaw0)
    r2, p2, y2 = quaternion_to_euler(q)
    assert abs(r2 - roll0) < 1e-10
    assert abs(p2 - pitch0) < 1e-10
    assert abs(y2 - yaw0) < 1e-10
    print("[通过] 欧拉角 <-> 四元数 往返一致")

    C = quaternion_to_dcm(q)
    assert abs(np.linalg.det(C) - 1.0) < 1e-10
    assert np.allclose(C @ C.T, np.eye(3), atol=1e-10)
    print("[通过] DCM 正交且行列式约为 1")

    from coordinate import earth_rotation_n
    from attitude import quaternion_to_dcm

    dt = 0.01
    n = 500
    lat = np.deg2rad(30.0)
    lon = np.deg2rad(114.0)
    h = 50.0
    g = normal_gravity(lat, h)

    # 水平、航向 0：静止时
    #   f^b ≈ [0,0,-g]
    #   ω_ib^b ≈ C_n^b * ω_ie^n  （陀螺能感受到地球自转）
    q0 = euler_to_quaternion(0.0, 0.0, 0.0)
    Cbn0 = quaternion_to_dcm(q0)
    w_ib_b = Cbn0.T @ earth_rotation_n(lat)

    t0 = 1000.0
    imu = np.zeros((n, 7))
    imu[:, 0] = t0 + np.arange(n) * dt
    imu[:, 1:4] = w_ib_b * dt
    imu[:, 4:7] = np.array([0.0, 0.0, -g * dt])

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
    nav = run_pure_ins(imu, init, use_two_sample=True, enable_zupt=False)

    v_end = nav[-1, 4:7]
    print("静止自检末端速度 (m/s):", v_end)
    if np.linalg.norm(v_end) < 1.0e-3:
        print("[通过] 静止短时速度未明显发散（重力/地球自转补偿基本正确）")
    else:
        print("[注意] 静止速度偏大，请检查重力符号/姿态投影")

    save_nav_csv(nav, os.path.join(config.OUTPUT_DIR, "selftest_nav.csv"))
    print("合成自检完成。")
    return True


def main():
    mode = None
    if len(sys.argv) >= 2:
        mode = sys.argv[1].strip().lower()
    else:
        print("请选择运行模式:")
        print("  1) example     示例数据验证")
        print("  2) cart        小推车（不开零速修正）")
        print("  3) cart_zupt   小推车零速修正对比")
        print("  4) selftest    合成数据自检（无需课程数据）")
        print("  5) diagnose    诊断 data/cart_IMU.bin 格式")
        print("  6) suggest_zupt 根据参考真值速度建议静止区间")
        choice = input("输入序号或模式名: ").strip().lower()
        mapping = {
            "1": "example",
            "2": "cart",
            "3": "cart_zupt",
            "4": "selftest",
            "5": "diagnose",
            "6": "suggest_zupt",
        }
        mode = mapping.get(choice, choice)

    if mode == "example":
        run_example()
    elif mode == "cart":
        run_cart(enable_zupt=False)
    elif mode == "cart_zupt":
        run_cart_zupt_compare()
    elif mode == "selftest":
        run_selftest()
    elif mode == "diagnose":
        from read_data import diagnose_imu_file
        diagnose_imu_file(config.CART_IMU_FILE)
    elif mode == "suggest_zupt":
        if not os.path.isfile(config.CART_REF_FILE):
            print("找不到参考真值: %s" % config.CART_REF_FILE)
            sys.exit(1)
        ref = read_ref_auto(config.CART_REF_FILE)
        from zero_velocity import print_suggested_zupt_intervals
        print_suggested_zupt_intervals(ref)
    else:
        print("未知模式: %s" % mode)
        print("可用: example / cart / cart_zupt / selftest / diagnose / suggest_zupt")
        sys.exit(1)


if __name__ == "__main__":
    main()
