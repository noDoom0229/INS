# -*- coding: utf-8 -*-
"""实验三主程序。运行: python main.py example | cart | cart_zupt"""

import os
import sys
import numpy as np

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


def load_init_from_ref(ref, time_s):
    """用参考真值中最近历元的位置、姿态作初值；速度置 0。"""
    idx = int(np.argmin(np.abs(ref[:, 0] - time_s)))
    row = ref[idx]
    init = dict(config.CART_INIT)
    init.update(
        {
            "time_s": float(time_s),
            "lat_deg": float(row[1]),
            "lon_deg": float(row[2]),
            "height_m": float(row[3]),
            "vn_mps": 0.0,
            "ve_mps": 0.0,
            "vd_mps": 0.0,
            "roll_deg": float(row[7]),
            "pitch_deg": float(row[8]),
            "heading_deg": float(row[9]),
        }
    )
    return init


def run_example():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    imu = apply_axis_map(read_imu_bin(config.EXAMPLE_IMU_FILE), config.AXIS_MAP_EXAMPLE)
    ref = read_ref_bin(config.EXAMPLE_REF_FILE)
    nav = run_pure_ins(
        imu,
        init_to_si(config.EXAMPLE_INIT),
        use_two_sample=config.USE_TWO_SAMPLE,
        enable_zupt=False,
        output_stride=config.OUTPUT_STRIDE,
    )
    save_nav_csv(nav, os.path.join(config.OUTPUT_DIR, "example_nav.csv"))
    nav_a, ref_a = align_by_time(nav, ref, max_dt=1.0e-2)
    err = compute_errors(nav_a, ref_a)
    save_error_csv(err, os.path.join(config.OUTPUT_DIR, "example_err.csv"))
    check_example_accuracy(err)
    plot_example_errors(err, config.OUTPUT_DIR)


def prepare_cart():
    """读小推车 IMU 与初值；返回 imu, init_si, ref(可为 None)。"""
    if os.path.isfile(config.CART_IMU_FILE):
        imu_path = config.CART_IMU_FILE
    elif os.path.isfile(config.CART_IMU_CONVERTED_BIN):
        imu_path = config.CART_IMU_CONVERTED_BIN
    else:
        raise FileNotFoundError("找不到小推车 IMU: %s" % config.CART_IMU_FILE)

    save_bin = config.CART_IMU_CONVERTED_BIN if imu_path.lower().endswith((".asc", ".txt", ".log")) else None
    imu = apply_axis_map(
        read_imu_auto(imu_path, save_converted_bin=save_bin),
        config.AXIS_MAP_CART,
    )

    init_cfg = dict(config.CART_INIT)
    ref = None
    if init_cfg.get("attitude_source") == "from_ref":
        ref = read_ref_auto(config.CART_REF_FILE)
        if init_cfg.get("time_s") is None:
            init_cfg["time_s"] = float(ref[0, 0])
        init_cfg = load_init_from_ref(ref, init_cfg["time_s"])
    else:
        for k in ["time_s", "lat_deg", "lon_deg", "height_m", "roll_deg", "pitch_deg", "heading_deg"]:
            if init_cfg.get(k) is None:
                raise ValueError("CART_INIT 缺少: %s" % k)

    if ref is None and os.path.isfile(config.CART_REF_FILE):
        ref = read_ref_auto(config.CART_REF_FILE)

    return imu, init_to_si(init_cfg), ref


def run_cart(enable_zupt=False, tag=None):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    imu, init_si, ref = prepare_cart()
    if tag is None:
        tag = "cart_zupt" if enable_zupt else "cart"

    nav = run_pure_ins(
        imu,
        init_si,
        use_two_sample=config.USE_TWO_SAMPLE,
        enable_zupt=enable_zupt,
        zupt_intervals=config.ZERO_VELOCITY_INTERVALS,
        output_stride=config.OUTPUT_STRIDE,
    )
    save_nav_csv(nav, os.path.join(config.OUTPUT_DIR, "%s_nav.csv" % tag))

    err = None
    if ref is not None:
        nav_a, ref_a = align_by_time(nav, ref, max_dt=2.0e-2)
        err = compute_errors(nav_a, ref_a)
        save_error_csv(err, os.path.join(config.OUTPUT_DIR, "%s_err.csv" % tag))
        print_error_stats(err, title=tag)
        plot_cart_errors(err, config.OUTPUT_DIR, prefix=tag)

    plot_cart_results(nav, config.OUTPUT_DIR, prefix=tag, ref=ref)
    return {"nav": nav, "err": err, "ref": ref}


def run_cart_zupt_compare():
    off = run_cart(enable_zupt=False, tag="cart_nozupt")
    on = run_cart(enable_zupt=True, tag="cart_zupt")
    plot_zupt_compare(
        off["nav"],
        on["nav"],
        config.OUTPUT_DIR,
        err_off=off["err"],
        err_on=on["err"],
        ref=off["ref"] or on["ref"],
    )
    print_zupt_compare_stats(off["err"], on["err"])


def main():
    if len(sys.argv) >= 2:
        mode = sys.argv[1].strip().lower()
    else:
        print("1) example  2) cart  3) cart_zupt")
        choice = input("选择: ").strip().lower()
        mode = {"1": "example", "2": "cart", "3": "cart_zupt"}.get(choice, choice)

    if mode == "example":
        run_example()
    elif mode == "cart":
        run_cart(enable_zupt=False)
    elif mode == "cart_zupt":
        run_cart_zupt_compare()
    else:
        raise SystemExit("未知模式，可用: example / cart / cart_zupt")


if __name__ == "__main__":
    main()
