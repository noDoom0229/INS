# -*- coding: utf-8 -*-
"""
绘制实验结果并保存到 output/。
"""

import os
import matplotlib.pyplot as plt
from analysis import nav_to_ne_trajectory


def setup_matplotlib_chinese():
    """
    尝试设置中文字体；若系统没有中文字体，则退回默认字体并提示。
    你在本地 Windows/macOS 一般可正常显示中文。
    """
    candidates = [
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
        "Arial Unicode MS",
    ]
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    print("警告: 未找到常用中文字体，图中中文可能显示为方框。")
    print("可在本地安装中文字体，或在 matplotlib 中指定字体路径。")
    plt.rcParams["axes.unicode_minus"] = False
    return None


def _save(fig, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    # 给总标题留一点上边距，避免与子图重叠
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(filepath, dpi=150)
    plt.close(fig)
    print("已保存图像: %s" % filepath)


def plot_example_errors(err, out_dir):
    """示例数据：位置/速度/姿态误差曲线。"""
    setup_matplotlib_chinese()
    t0 = err["time"][0]
    t = err["time"] - t0

    # 1) 纬度误差
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, err["dlat_deg"])
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("纬度误差 (deg)")
    ax.set_title("纬度误差随时间变化")
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "example_err_lat.png"))

    # 2) 经度误差
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, err["dlon_deg"])
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("经度误差 (deg)")
    ax.set_title("经度误差随时间变化")
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "example_err_lon.png"))

    # 3) 高程误差
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, err["dh"])
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("高程误差 (m)")
    ax.set_title("高程误差随时间变化")
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "example_err_height.png"))

    # 4) 速度误差：三行子图，画幅 16:12
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(16, 12))
    fig.suptitle("示例数据解算结果与 PureINS 参考解的速度差异", fontsize=16)
    vel_items = [
        (err["dvn"], "北向速度差 / (m/s)", "#1f77b4"),
        (err["dve"], "东向速度差 / (m/s)", "#ff7f0e"),
        (err["dvd"], "地向速度差 / (m/s)", "#2ca02c"),
    ]
    for ax, (y, ylabel, color) in zip(axes, vel_items):
        ax.plot(t, y, color=color, linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="-", alpha=0.5)
    axes[-1].set_xlabel("时间 / s")
    _save(fig, os.path.join(out_dir, "example_err_vel.png"))

    # 5) 姿态误差：三行子图，画幅 16:12
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(16, 12))
    fig.suptitle("示例数据解算结果与 PureINS 参考解的姿态差异", fontsize=16)
    att_items = [
        (err["droll_deg"], "横滚差 / (°)", "#d62728"),
        (err["dpitch_deg"], "俯仰差 / (°)", "#9467bd"),
        (err["dheading_deg"], "航向差 / (°)", "#8c564b"),
    ]
    for ax, (y, ylabel, color) in zip(axes, att_items):
        ax.plot(t, y, color=color, linewidth=0.8)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="-", alpha=0.5)
    axes[-1].set_xlabel("时间 / s")
    _save(fig, os.path.join(out_dir, "example_err_att.png"))


def plot_cart_results(nav, out_dir, prefix="cart"):
    """小推车：轨迹、高程、速度、姿态。"""
    setup_matplotlib_chinese()
    time, n, e, h = nav_to_ne_trajectory(nav)
    t = time - time[0]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(e, n, linewidth=1)
    ax.plot(e[0], n[0], "go", label="起点")
    ax.plot(e[-1], n[-1], "ro", label="终点")
    ax.set_xlabel("东向 E (m)")
    ax.set_ylabel("北向 N (m)")
    ax.set_title("平面运动轨迹")
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    _save(fig, os.path.join(out_dir, "%s_traj_ne.png" % prefix))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, h)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("高程 (m)")
    ax.set_title("高程随时间变化")
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "%s_height.png" % prefix))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, nav[:, 4], label="北向")
    ax.plot(t, nav[:, 5], label="东向")
    ax.plot(t, nav[:, 6], label="地向")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("速度 (m/s)")
    ax.set_title("速度随时间变化")
    ax.legend()
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "%s_vel.png" % prefix))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, nav[:, 7], label="横滚")
    ax.plot(t, nav[:, 8], label="俯仰")
    ax.plot(t, nav[:, 9], label="航向")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("姿态角 (deg)")
    ax.set_title("姿态随时间变化")
    ax.legend()
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "%s_att.png" % prefix))


def plot_cart_errors(err, out_dir, prefix="cart"):
    """小推车：有参考真值时的误差图。"""
    setup_matplotlib_chinese()
    t = err["time"] - err["time"][0]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, err["dN_m"], label="北向误差")
    ax.plot(t, err["dE_m"], label="东向误差")
    ax.plot(t, err["dh"], label="高程误差")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("位置误差 (m)")
    ax.set_title("位置误差随时间变化")
    ax.legend()
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "%s_err_pos.png" % prefix))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, err["dvn"], label="北向")
    ax.plot(t, err["dve"], label="东向")
    ax.plot(t, err["dvd"], label="地向")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("速度误差 (m/s)")
    ax.set_title("速度误差随时间变化")
    ax.legend()
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "%s_err_vel.png" % prefix))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, err["droll_deg"], label="横滚")
    ax.plot(t, err["dpitch_deg"], label="俯仰")
    ax.plot(t, err["dheading_deg"], label="航向")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("姿态误差 (deg)")
    ax.set_title("姿态误差随时间变化")
    ax.legend()
    ax.grid(True)
    _save(fig, os.path.join(out_dir, "%s_err_att.png" % prefix))


def plot_zupt_compare(nav_off, nav_on, out_dir):
    """零速修正前后对比图。"""
    setup_matplotlib_chinese()
    t0 = nav_off[0, 0]
    t_off = nav_off[:, 0] - t0
    t_on = nav_on[:, 0] - nav_on[0, 0]

    for i, name, ylabel, fname in [
        (4, "北向速度", "速度 (m/s)", "zupt_vn.png"),
        (5, "东向速度", "速度 (m/s)", "zupt_ve.png"),
        (6, "地向速度", "速度 (m/s)", "zupt_vd.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(t_off, nav_off[:, i], label="未零速修正")
        ax.plot(t_on, nav_on[:, i], label="零速修正", alpha=0.85)
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel(ylabel)
        ax.set_title("%s对比" % name)
        ax.legend()
        ax.grid(True)
        _save(fig, os.path.join(out_dir, fname))

    _, n0, e0, _ = nav_to_ne_trajectory(nav_off)
    _, n1, e1, _ = nav_to_ne_trajectory(nav_on)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(e0, n0, label="未零速修正")
    ax.plot(e1, n1, label="零速修正", alpha=0.85)
    ax.set_xlabel("东向 E (m)")
    ax.set_ylabel("北向 N (m)")
    ax.set_title("平面轨迹对比")
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    _save(fig, os.path.join(out_dir, "zupt_traj_ne.png"))
