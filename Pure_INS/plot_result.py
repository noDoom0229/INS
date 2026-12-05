# -*- coding: utf-8 -*-
"""
绘制实验三报告风格图件并保存到 output/。

风格对齐报告脚本：三行子图、统一配色、图题编号、轨迹/高程对比、零速修正对比。
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from analysis import nav_to_ne_trajectory
from coordinate import blh_to_ne


# 报告风格配色
COLOR_POS = "#1f77b4"      # 蓝：位置
COLOR_VEL = "#d62728"      # 红：速度 / 纯惯导
COLOR_ATT = "#2ca02c"      # 绿：姿态
COLOR_ZUPT = "#1f77b4"     # 蓝：零速修正
COLOR_REF = "k"            # 黑：参考真值


def setup_matplotlib_chinese():
    """
    尝试设置中文字体；若系统没有中文字体，则退回默认字体并提示。
    你在本地 Windows/macOS 一般可正常显示中文。
    """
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
    print("可在本地安装中文字体，或在 matplotlib 中指定字体路径。")
    plt.rcParams["axes.unicode_minus"] = False
    return None


def _apply_report_rc():
    """统一报告图件分辨率与边距习惯。"""
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.bbox"] = "tight"
    plt.rcParams["axes.unicode_minus"] = False


def _save(fig, filepath):
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(filepath, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("已保存图像: %s" % filepath)


def _plot_three_row(t, series, ylabels, title, color, filepath, figsize=(13, 4.5)):
    """三行共享横轴时间序列图。"""
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    for ax, y, lab in zip(axes, series, ylabels):
        ax.plot(t, y, lw=1.0, color=color)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("时间 / s")
    axes[0].set_title(title, fontsize=10)
    _save(fig, filepath)


def blh_arrays_to_ne(lat_deg, lon_deg, h, lat0_rad, lon0_rad):
    """把纬经高数组转到同一站心原点下的北/东向。"""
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
    """
    以参考真值起点为站心原点，返回导航解与真值的 NE 轨迹。

    输出字典：
        t, n, e, h, tn, te, th
        （t 相对 nav[0,0] 归零）
    """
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
    """图1–图3：示例数据位置/速度/姿态差异（三行子图）。"""
    setup_matplotlib_chinese()
    _apply_report_rc()
    t = err["time"] - err["time"][0]

    _plot_three_row(
        t,
        [err["dlat_deg"], err["dlon_deg"], err["dh"]],
        ["纬度差 / (°)", "经度差 / (°)", "高程差 / m"],
        "图1  示例数据解算结果与 PureINS 参考解的位置差异",
        COLOR_POS,
        os.path.join(out_dir, "example_err_pos.png"),
        figsize=(13, 4.5),
    )
    # 兼容旧文件名：同时保留 lat/lon/height 单图不再生成，改由三行总图替代

    _plot_three_row(
        t,
        [err["dvn"], err["dve"], err["dvd"]],
        ["北向速度差 / (m/s)", "东向速度差 / (m/s)", "地向速度差 / (m/s)"],
        "图2  示例数据解算结果与 PureINS 参考解的速度差异",
        COLOR_VEL,
        os.path.join(out_dir, "example_err_vel.png"),
        figsize=(13, 4.5),
    )

    _plot_three_row(
        t,
        [err["droll_deg"], err["dpitch_deg"], err["dheading_deg"]],
        ["横滚差 / (°)", "俯仰差 / (°)", "航向差 / (°)"],
        "图3  示例数据解算结果与 PureINS 参考解的姿态差异",
        COLOR_ATT,
        os.path.join(out_dir, "example_err_att.png"),
        figsize=(13, 4.5),
    )


def plot_cart_results(nav, out_dir, prefix="cart", ref=None):
    """
    小推车导航结果图。

    - 无真值：仅输出平面轨迹与高程
    - 有真值：输出图7风格轨迹对比（全时段 + 前 360 s）与图8高程对比
    """
    setup_matplotlib_chinese()
    _apply_report_rc()

    is_zupt = ("zupt" in prefix) and ("nozupt" not in prefix)
    sol_label = "零速修正" if is_zupt else "纯惯导"
    sol_color = COLOR_ZUPT if is_zupt else COLOR_VEL

    if ref is not None and len(ref) > 0:
        tr = nav_and_ref_ne(nav, ref)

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
        ax.set_title("(b) 前 6 min 细节", fontsize=10)
        fig.suptitle("图7  小推车平面轨迹对比", fontsize=10)
        _save(fig, os.path.join(out_dir, "%s_traj_ne.png" % prefix))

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
        ax.plot(e, n, "-", color=COLOR_VEL, lw=1.0)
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

    # 速度 / 姿态时间序列（辅助看机动段，报告可选用）
    t = nav[:, 0] - nav[0, 0]
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(t, nav[:, 4], lw=1.0, label="北向")
    ax.plot(t, nav[:, 5], lw=1.0, label="东向")
    ax.plot(t, nav[:, 6], lw=1.0, label="地向")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("速度 / (m/s)")
    ax.set_title("速度随时间变化")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, os.path.join(out_dir, "%s_vel.png" % prefix))

    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(t, nav[:, 7], lw=1.0, label="横滚")
    ax.plot(t, nav[:, 8], lw=1.0, label="俯仰")
    ax.plot(t, nav[:, 9], lw=1.0, label="航向")
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("姿态角 / (°)")
    ax.set_title("姿态随时间变化")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, os.path.join(out_dir, "%s_att.png" % prefix))


def plot_cart_errors(err, out_dir, prefix="cart"):
    """图4–图6：小推车位置/速度/姿态误差（三行子图）。"""
    setup_matplotlib_chinese()
    _apply_report_rc()
    t = err["time"] - err["time"][0]

    title_tag = "零速修正" if "zupt" in prefix and "nozupt" not in prefix else "纯惯导"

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
    """图9–图11：零速修正前后速度误差、水平位置误差、平面轨迹对比。"""
    setup_matplotlib_chinese()
    _apply_report_rc()

    # —— 图9：速度误差对比（有误差时画误差；否则画速度本身）——
    if err_off is not None and err_on is not None:
        t_p = err_off["time"] - err_off["time"][0]
        t_z = err_on["time"] - err_on["time"][0]
        fig, axes = plt.subplots(3, 1, figsize=(13, 6.6), sharex=True)
        items = [
            ("dvn", "北向速度误差 / (m/s)"),
            ("dve", "东向速度误差 / (m/s)"),
            ("dvd", "地向速度误差 / (m/s)"),
        ]
        for ax, (k, lab) in zip(axes, items):
            ax.plot(t_z, err_on[k], lw=1.2, color=COLOR_ZUPT, label="加入零速修正")
            ax.plot(t_p, err_off[k], lw=0.9, color=COLOR_VEL, alpha=0.8, label="纯惯导")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        axes[-1].set_xlabel("时间 / s")
        axes[0].set_title("图9  零速修正前后速度误差对比", fontsize=10)
        _save(fig, os.path.join(out_dir, "zupt_err_vel.png"))

        # —— 图10：水平位置误差（对数）——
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
    else:
        # 无真值时退化为速度本身对比
        t0 = nav_off[0, 0]
        t_off = nav_off[:, 0] - t0
        t_on = nav_on[:, 0] - nav_on[0, 0]
        fig, axes = plt.subplots(3, 1, figsize=(13, 6.6), sharex=True)
        for ax, i, lab in zip(
            axes,
            [4, 5, 6],
            ["北向速度 / (m/s)", "东向速度 / (m/s)", "地向速度 / (m/s)"],
        ):
            ax.plot(t_on, nav_on[:, i], lw=1.2, color=COLOR_ZUPT, label="加入零速修正")
            ax.plot(t_off, nav_off[:, i], lw=0.9, color=COLOR_VEL, alpha=0.8, label="纯惯导")
            ax.set_ylabel(lab)
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        axes[-1].set_xlabel("时间 / s")
        axes[0].set_title("图9  零速修正前后速度对比", fontsize=10)
        _save(fig, os.path.join(out_dir, "zupt_err_vel.png"))

    # —— 图11：平面轨迹对比 ——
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
    ax.set_title("图11  零速修正与纯惯导平面轨迹对比（站心系）", fontsize=10)
    _save(fig, os.path.join(out_dir, "zupt_traj_ne.png"))

    # 兼容旧文件名：单轴速度对比仍输出一份精简版
    t0 = nav_off[0, 0]
    t_off = nav_off[:, 0] - t0
    t_on = nav_on[:, 0] - nav_on[0, 0]
    for i, name, fname in [
        (4, "北向速度", "zupt_vn.png"),
        (5, "东向速度", "zupt_ve.png"),
        (6, "地向速度", "zupt_vd.png"),
    ]:
        fig, ax = plt.subplots(figsize=(13, 3.6))
        ax.plot(t_on, nav_on[:, i], lw=1.2, color=COLOR_ZUPT, label="加入零速修正")
        ax.plot(t_off, nav_off[:, i], lw=0.9, color=COLOR_VEL, alpha=0.8, label="纯惯导")
        ax.set_xlabel("时间 / s")
        ax.set_ylabel("%s / (m/s)" % name)
        ax.set_title("%s对比" % name)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        _save(fig, os.path.join(out_dir, fname))
