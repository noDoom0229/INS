# -*- coding: utf-8 -*-
"""
绘制实验常用结果图，保存到 output/。

常用图：
  示例：位置/速度/姿态差异
  小推车：位置/速度/姿态误差，平面轨迹，高程对比
  零速修正：速度误差对比，水平位置误差对比，轨迹对比
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from analysis import nav_to_ne_trajectory
from coordinate import blh_to_ne

COLOR_POS = "#1f77b4"
COLOR_VEL = "#d62728"
COLOR_ATT = "#2ca02c"
COLOR_ZUPT = "#1f77b4"
COLOR_REF = "k"


def setup_matplotlib_chinese():
    """尽量选用系统中文字体，避免图中中文变成方框。"""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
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
    plt.rcParams["axes.unicode_minus"] = False
    return None


def _save(fig, filepath):
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(filepath, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("已保存图像: %s" % filepath)


def _plot_three_row(t, series, ylabels, title, color, filepath, figsize=(13, 4.5)):
    """三行共享时间轴的曲线图。"""
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    for ax, y, lab in zip(axes, series, ylabels):
        ax.plot(t, y, lw=1.0, color=color)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("时间 / s")
    axes[0].set_title(title, fontsize=10)
    _save(fig, filepath)


def blh_arrays_to_ne(lat_deg, lon_deg, h, lat0_rad, lon0_rad):
    """纬经高数组 → 同一站心原点下的北/东向（米）。"""
    n = np.empty(len(lat_deg), dtype=float)
    e = np.empty(len(lon_deg), dtype=float)
    for i in range(len(lat_deg)):
        n[i], e[i] = blh_to_ne(
            np.deg2rad(lat_deg[i]),
            np.deg2rad(lon_deg[i]),
            h[i],
            lat0_rad,
            lon0_rad,
        )
    return n, e


def nav_and_ref_ne(nav, ref):
    """以参考真值起点为站心原点，得到导航解与真值的平面轨迹和高程。"""
    lat0 = np.deg2rad(ref[0, 1])
    lon0 = np.deg2rad(ref[0, 2])
    n, e = blh_arrays_to_ne(nav[:, 1], nav[:, 2], nav[:, 3], lat0, lon0)
    tn, te = blh_arrays_to_ne(ref[:, 1], ref[:, 2], ref[:, 3], lat0, lon0)
    t0 = nav[0, 0]
    return {
        "t": nav[:, 0] - t0,
        "n": n,
        "e": e,
        "h": nav[:, 3],
        "tn": tn,
        "te": te,
        "th": ref[:, 3],
        "t_ref": ref[:, 0] - t0,
    }


def plot_example_errors(err, out_dir):
    """示例数据：与 PureINS 的位置/速度/姿态差异。"""
    setup_matplotlib_chinese()
    t = err["time"] - err["time"][0]

    _plot_three_row(
        t,
        [err["dlat_deg"], err["dlon_deg"], err["dh"]],
        ["纬度差 / (°)", "经度差 / (°)", "高程差 / m"],
        "图1  示例数据与 PureINS 参考解的位置差异",
        COLOR_POS,
        os.path.join(out_dir, "example_err_pos.png"),
    )
    _plot_three_row(
        t,
        [err["dvn"], err["dve"], err["dvd"]],
        ["北向速度差 / (m/s)", "东向速度差 / (m/s)", "地向速度差 / (m/s)"],
        "图2  示例数据与 PureINS 参考解的速度差异",
        COLOR_VEL,
        os.path.join(out_dir, "example_err_vel.png"),
    )
    _plot_three_row(
        t,
        [err["droll_deg"], err["dpitch_deg"], err["dheading_deg"]],
        ["横滚差 / (°)", "俯仰差 / (°)", "航向差 / (°)"],
        "图3  示例数据与 PureINS 参考解的姿态差异",
        COLOR_ATT,
        os.path.join(out_dir, "example_err_att.png"),
    )


def plot_cart_results(nav, out_dir, prefix="cart", ref=None):
    """小推车：平面轨迹与高程（有真值时画对比）。"""
    setup_matplotlib_chinese()
    is_zupt = ("zupt" in prefix) and ("nozupt" not in prefix)
    sol_label = "零速修正" if is_zupt else "纯惯导"
    sol_color = COLOR_ZUPT if is_zupt else COLOR_VEL

    if ref is not None and len(ref) > 0:
        tr = nav_and_ref_ne(nav, ref)

        # 平面轨迹：全时段 + 前 6 分钟细节
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
        ax = axes[0]
        ax.plot(tr["te"], tr["tn"], "-", color=COLOR_REF, lw=1.4, label="参考真值")
        ax.plot(tr["e"], tr["n"], "-", color=sol_color, lw=1.0, label=sol_label)
        ax.set_xlabel("东向 / m")
        ax.set_ylabel("北向 / m")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("(a) 全时段", fontsize=10)

        ax = axes[1]
        m_nav = tr["t"] < 360.0
        m_ref = tr["t_ref"] < 360.0
        ax.plot(tr["te"][m_ref], tr["tn"][m_ref], "-", color=COLOR_REF, lw=1.4, label="参考真值")
        ax.plot(tr["e"][m_nav], tr["n"][m_nav], "-", color=sol_color, lw=1.0, label=sol_label)
        ax.set_xlabel("东向 / m")
        ax.set_ylabel("北向 / m")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("(b) 前 6 min", fontsize=10)
        fig.suptitle("图7  小推车平面轨迹对比", fontsize=10)
        _save(fig, os.path.join(out_dir, "%s_traj_ne.png" % prefix))

        # 高程对比
        fig, ax = plt.subplots(figsize=(6.8, 3.4))
        ax.plot(tr["t_ref"], tr["th"], "-", color=COLOR_REF, lw=1.4, label="参考真值")
        ax.plot(tr["t"], tr["h"], "-", color=sol_color, lw=1.0, label=sol_label)
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("高程 / m")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title("图8  小推车高程曲线对比", fontsize=10)
        _save(fig, os.path.join(out_dir, "%s_height.png" % prefix))
    else:
        time, n, e, h = nav_to_ne_trajectory(nav)
        t = time - time[0]
        fig, ax = plt.subplots(figsize=(6.8, 5.5))
        ax.plot(e, n, "-", color=sol_color, lw=1.0)
        ax.plot(e[0], n[0], "go", label="起点")
        ax.plot(e[-1], n[-1], "ro", label="终点")
        ax.set_xlabel("东向 / m")
        ax.set_ylabel("北向 / m")
        ax.set_title("平面运动轨迹")
        ax.axis("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        _save(fig, os.path.join(out_dir, "%s_traj_ne.png" % prefix))

        fig, ax = plt.subplots(figsize=(6.8, 3.4))
        ax.plot(t, h, "-", color=COLOR_POS, lw=1.0)
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("高程 / m")
        ax.set_title("高程随时间变化")
        ax.grid(alpha=0.3)
        _save(fig, os.path.join(out_dir, "%s_height.png" % prefix))


def plot_cart_errors(err, out_dir, prefix="cart"):
    """小推车：位置/速度/姿态误差。"""
    setup_matplotlib_chinese()
    t = err["time"] - err["time"][0]
    title_tag = "零速修正" if ("zupt" in prefix and "nozupt" not in prefix) else "纯惯导"

    _plot_three_row(
        t,
        [err["dN_m"], err["dE_m"], err["dh"]],
        ["北向位置误差 / m", "东向位置误差 / m", "高程误差 / m"],
        "图4  小推车%s解算的位置误差" % title_tag,
        COLOR_POS,
        os.path.join(out_dir, "%s_err_pos.png" % prefix),
        figsize=(13, 5.5),
    )
    _plot_three_row(
        t,
        [err["dvn"], err["dve"], err["dvd"]],
        ["北向速度误差 / (m/s)", "东向速度误差 / (m/s)", "地向速度误差 / (m/s)"],
        "图5  小推车%s解算的速度误差" % title_tag,
        COLOR_VEL,
        os.path.join(out_dir, "%s_err_vel.png" % prefix),
        figsize=(13, 5.5),
    )
    _plot_three_row(
        t,
        [err["droll_deg"], err["dpitch_deg"], err["dheading_deg"]],
        ["横滚误差 / (°)", "俯仰误差 / (°)", "航向误差 / (°)"],
        "图6  小推车%s解算的姿态误差" % title_tag,
        COLOR_ATT,
        os.path.join(out_dir, "%s_err_att.png" % prefix),
        figsize=(13, 5.5),
    )


def plot_zupt_compare(nav_off, nav_on, out_dir, err_off=None, err_on=None, ref=None):
    """零速修正前后：速度误差、水平位置误差、平面轨迹。"""
    setup_matplotlib_chinese()

    if err_off is not None and err_on is not None:
        t_p = err_off["time"] - err_off["time"][0]
        t_z = err_on["time"] - err_on["time"][0]

        fig, axes = plt.subplots(3, 1, figsize=(13, 6.6), sharex=True)
        for ax, k, lab in zip(
            axes,
            ["dvn", "dve", "dvd"],
            ["北向速度误差 / (m/s)", "东向速度误差 / (m/s)", "地向速度误差 / (m/s)"],
        ):
            ax.plot(t_z, err_on[k], lw=1.2, color=COLOR_ZUPT, label="加入零速修正")
            ax.plot(t_p, err_off[k], lw=0.9, color=COLOR_VEL, alpha=0.8, label="纯惯导")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        axes[-1].set_xlabel("时间 / s")
        axes[0].set_title("图9  零速修正前后速度误差对比", fontsize=10)
        _save(fig, os.path.join(out_dir, "zupt_err_vel.png"))

        h_p = np.hypot(err_off["dN_m"], err_off["dE_m"])
        h_z = np.hypot(err_on["dN_m"], err_on["dE_m"])
        fig, ax = plt.subplots(figsize=(13, 5.5))
        ax.semilogy(t_p, np.maximum(h_p, 1e-2), color=COLOR_VEL, lw=0.9, label="纯惯导")
        ax.semilogy(t_z, np.maximum(h_z, 1e-2), color=COLOR_ZUPT, lw=1.1, label="零速修正")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("水平位置误差 / m（对数）")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
        ax.set_title("图10  零速修正前后水平位置误差对比", fontsize=10)
        _save(fig, os.path.join(out_dir, "zupt_err_pos.png"))

    # 平面轨迹对比（有真值时三线；纯惯导若发散很大，坐标轴会被拉开）
    fig, ax = plt.subplots(figsize=(13, 5.5))
    if ref is not None and len(ref) > 0:
        tr_off = nav_and_ref_ne(nav_off, ref)
        tr_on = nav_and_ref_ne(nav_on, ref)
        ax.plot(tr_off["te"], tr_off["tn"], "-", color=COLOR_REF, lw=1.4, label="参考真值")
        ax.plot(tr_on["e"], tr_on["n"], "-", color=COLOR_ZUPT, lw=1.0, label="零速修正")
        ax.plot(tr_off["e"], tr_off["n"], "-", color=COLOR_VEL, lw=0.8, alpha=0.7, label="纯惯导")
    else:
        _, n0, e0, _ = nav_to_ne_trajectory(nav_off)
        _, n1, e1, _ = nav_to_ne_trajectory(nav_on)
        ax.plot(e0, n0, "-", color=COLOR_VEL, lw=0.9, label="纯惯导")
        ax.plot(e1, n1, "-", color=COLOR_ZUPT, lw=1.0, label="零速修正")
    ax.set_xlabel("东向 / m")
    ax.set_ylabel("北向 / m")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("图11  零速修正与纯惯导平面轨迹对比", fontsize=10)
    _save(fig, os.path.join(out_dir, "zupt_traj_ne.png"))
