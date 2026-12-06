# -*- coding: utf-8 -*-
"""
实验三主程序：纯惯导动态导航定位

运行方式（在 Pure_INS 目录下）：
    python main.py            # 交互选择
    python main.py example    # 示例数据验证
    python main.py cart       # 小推车（不开零速修正）
    python main.py cart_zupt  # 小推车：有/无零速修正对比

数据放在 data/，说明见 README.md
"""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
os.chdir(THIS_DIR)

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
    """从参考真值中取与初始时刻最近的一行，作为位置和姿态初值；速度设为 0。"""
    import numpy as np

    idx = int(np.argmin(np.abs(ref[:, 0] - time_s)))
    row = ref[idx]
    print("从参考真值取初值: 最近时间=%.6f (目标 %.6f)" % (row[0], time_s))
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
    """1) 读示例 IMU → 纯惯导解算 → 与 PureINS 对比 → 出图。"""
    print("\n======== 模式: 示例数据 ========")
    ensure_output_dir()

    if not os.path.isfile(config.EXAMPLE_IMU_FILE):
        print("缺少文件: %s" % config.EXAMPLE_IMU_FILE)
        return False
    if not os.path.isfile(config.EXAMPLE_REF_FILE):
        print("缺少文件: %s" % config.EXAMPLE_REF_FILE)
        return False

    # 1. 读数据
    imu_raw = read_imu_bin(config.EXAMPLE_IMU_FILE)
    ref = read_ref_bin(config.EXAMPLE_REF_FILE)
    summarize_imu(imu_raw)
    summarize_ref(ref)
    imu = apply_axis_map(imu_raw, config.AXIS_MAP_EXAMPLE)

    # 2. 初值并解算
    init_si = init_to_si(config.EXAMPLE_INIT)
    nav = run_pure_ins(
        imu=imu,
        init_si=init_si,
        use_two_sample=config.USE_TWO_SAMPLE,
        enable_zupt=False,
        output_stride=config.OUTPUT_STRIDE,
    )

    # 3. 保存、对比、绘图
    save_nav_csv(nav, os.path.join(config.OUTPUT_DIR, "example_nav.csv"))
    nav_a, ref_a = align_by_time(nav, ref, max_dt=1.0e-2)
    err = compute_errors(nav_a, ref_a)
    save_error_csv(err, os.path.join(config.OUTPUT_DIR, "example_err.csv"))
    ok = check_example_accuracy(err)
    plot_example_errors(err, config.OUTPUT_DIR)
    return ok


def _prepare_cart_imu_and_init():
    """读取小推车 IMU，并准备初始条件。"""
    if not os.path.isfile(config.CART_IMU_FILE):
        # 若 ASC 不在，可尝试已转换的增量 bin
        if not os.path.isfile(config.CART_IMU_CONVERTED_BIN):
            print("缺少文件: %s" % config.CART_IMU_FILE)
            return None, None
        imu_path = config.CART_IMU_CONVERTED_BIN
        print("未找到 ASC，改用增量 bin: %s" % imu_path)
    else:
        imu_path = config.CART_IMU_FILE

    save_bin = None
    if imu_path.lower().endswith((".asc", ".txt", ".log")):
        save_bin = config.CART_IMU_CONVERTED_BIN

    imu_raw = read_imu_auto(imu_path, save_converted_bin=save_bin)
    summarize_imu(imu_raw)
    imu = apply_axis_map(imu_raw, config.AXIS_MAP_CART)

    init_cfg = dict(config.CART_INIT)
    if init_cfg.get("attitude_source") == "from_ref":
        if not os.path.isfile(config.CART_REF_FILE):
            raise FileNotFoundError("找不到参考真值: %s" % config.CART_REF_FILE)
        ref = read_ref_auto(config.CART_REF_FILE)
        summarize_ref(ref)
        if init_cfg.get("time_s") is None:
            init_cfg["time_s"] = float(ref[0, 0])
        init_cfg = load_init_from_ref(ref, init_cfg["time_s"])
        print(
            "小推车初值: t=%.3f  lat=%.8f  lon=%.8f  h=%.3f  "
            "roll=%.4f  pitch=%.4f  heading=%.4f"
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
            raise ValueError("请在 config.py 的 CART_INIT 中填写: %s" % ", ".join(missing))

    return imu, init_to_si(init_cfg)


def run_cart(enable_zupt=False, tag=None):
    """2) 小推车解算；可选零速修正。"""
    print("\n======== 模式: 小推车(%s) ========" % ("ZUPT开" if enable_zupt else "ZUPT关"))
    ensure_output_dir()

    imu, init_si = _prepare_cart_imu_and_init()
    if imu is None:
        return None

    if enable_zupt and len(config.ZERO_VELOCITY_INTERVALS) == 0:
        print("警告: ZERO_VELOCITY_INTERVALS 为空，零速修正不会生效。")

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
    save_nav_csv(nav, os.path.join(config.OUTPUT_DIR, "%s_nav.csv" % tag))

    ref = None
    err = None
    if os.path.isfile(config.CART_REF_FILE):
        ref = read_ref_auto(config.CART_REF_FILE)
        summarize_ref(ref)
        nav_a, ref_a = align_by_time(nav, ref, max_dt=2.0e-2)
        err = compute_errors(nav_a, ref_a)
        save_error_csv(err, os.path.join(config.OUTPUT_DIR, "%s_err.csv" % tag))
        print_error_stats(err, title="%s 误差统计" % tag)
        plot_cart_errors(err, config.OUTPUT_DIR, prefix=tag)
    else:
        print("未找到参考真值，只输出导航结果与轨迹。")

    plot_cart_results(nav, config.OUTPUT_DIR, prefix=tag, ref=ref)
    return {"nav": nav, "err": err, "ref": ref}


def run_cart_zupt_compare():
    """3) 先无零速、再有零速，对比速度误差、水平误差和轨迹。"""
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
    print("对比图已保存到 output/")
    return True


def main():
    if len(sys.argv) >= 2:
        mode = sys.argv[1].strip().lower()
    else:
        print("请选择运行模式:")
        print("  1) example    示例数据验证")
        print("  2) cart       小推车（不开零速修正）")
        print("  3) cart_zupt  小推车零速修正对比")
        choice = input("输入序号或模式名: ").strip().lower()
        mode = {"1": "example", "2": "cart", "3": "cart_zupt"}.get(choice, choice)

    if mode == "example":
        run_example()
    elif mode == "cart":
        run_cart(enable_zupt=False)
    elif mode == "cart_zupt":
        run_cart_zupt_compare()
    else:
        print("未知模式: %s" % mode)
        print("可用: example / cart / cart_zupt")
        sys.exit(1)


if __name__ == "__main__":
    main()
