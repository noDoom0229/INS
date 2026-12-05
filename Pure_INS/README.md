# 实验三：纯惯导动态导航定位（Python）

本程序按《惯性导航实验指导书》实验三与《惯性导航原理》第 2 部分 PPT 实现纯惯导机械编排，适合初学者阅读和修改。

## 实现内容

1. 示例数据 `IMU.bin` 纯惯导解算，并与 `PureINS.bin` 对比  
2. 小推车实测数据处理（轴系默认前-右-下，不做额外翻转）  
3. 简化零速修正（静止段速度置零）及有/无 ZUPT 对比  
4. 误差统计与 Matplotlib 出图  

## 文件夹结构

```text
Pure_INS/
├── main.py              # 主程序入口
├── config.py            # 初值、路径、ZUPT、轴系配置
├── read_data.py         # 二进制数据读取与检查
├── coordinate.py        # 椭球、重力、ωie/ωen、站心NE
├── attitude.py          # 姿态转换与姿态更新
├── velocity.py          # 速度更新
├── position.py          # 位置更新
├── pure_ins.py          # 机械编排主循环
├── zero_velocity.py     # 零速修正
├── analysis.py          # 误差分析
├── plot_result.py       # 绘图
├── requirements.txt
├── data/                # 放置数据文件
├── output/              # 结果 CSV 与图片
└── tests/test_basic.py  # 不依赖课程数据的基础测试
```

## 数据放哪里

把文件放到 `Pure_INS/data/`：

| 文件 | 说明 |
|---|---|
| `IMU.bin` | 示例 IMU（每历元 7 个 double） |
| `PureINS.bin` | 示例纯惯导参考结果（每历元 10 个 double） |
| `cart_IMU.bin` | 小推车实测 IMU（文件名可在 config.py 改） |
| `cart_ref.bin` | 小推车参考真值（可选） |

本仓库**不包含**这些大文件。请使用你本地的课程数据。

## 环境安装

```bash
cd Pure_INS
```

Windows PowerShell 推荐用下面任一命令（不要直接敲 `pip`，容易不在 PATH 里）：

```powershell
py -m pip install -r requirements.txt
# 或
python -m pip install -r requirements.txt
```

若 `py` / `python` 也都找不到：先安装 [Python 3](https://www.python.org/downloads/)，安装时勾选 **Add python.exe to PATH**，然后重新打开终端。

Linux / macOS：

```bash
python3 -m pip install -r requirements.txt
```

依赖：`numpy`、`matplotlib`。

## 如何修改初始条件

编辑 `config.py`：

- **示例数据**：`EXAMPLE_INIT`（已按讲义填好，一般不用改）
- **小推车**：`CART_INIT`
  - `attitude_source = "manual"`：自己填 roll/pitch/heading
  - `attitude_source = "from_ref"`：从 `cart_ref.bin` 读姿态和位置
- **轴系**：`AXIS_MAP_CART`（你已确认 xyz=前右下，默认恒等）
- **零速区间**：`ZERO_VELOCITY_INTERVALS = [(t0, t1), ...]`
- **是否双子样**：`USE_TWO_SAMPLE = True`

## 如何运行

在 `Pure_INS` 目录下（Windows 可用 `py` 代替 `python`）：

```powershell
# 1) 无需课程数据的合成自检（建议先跑）
py main.py selftest

# 2) 示例数据验证（需 data/IMU.bin 与 data/PureINS.bin）
py main.py example

# 3) 小推车（需先在 config.py 填好 CART_INIT，并放入实测 IMU）
py main.py cart

# 4) 零速修正对比（需填写 ZERO_VELOCITY_INTERVALS）
py main.py cart_zupt
```

也可直接 `py main.py` 后按提示选择。

基础单元测试：

```powershell
py tests/test_basic.py
```

## 查看结果

输出都在 `Pure_INS/output/`：

- `example_nav.csv` / `example_err.csv`：示例解算与误差  
- `example_err_pos/vel/att.png`：示例与 PureINS 参考解的位置/速度/姿态差异（三行子图）  
- `cart*_err_pos/vel/att.png`：小推车误差（三行子图）  
- `cart*_traj_ne.png` / `cart*_height.png`：有真值时为对比图（全时段+前6min / 高程）  
- `zupt_err_vel.png` / `zupt_err_pos.png` / `zupt_traj_ne.png`：零速修正前后对比  
- 图件风格：`figsize≈13×4.5/5.5`、统一配色、图题编号，便于直接贴入实验报告

## 算法要点（与资料对应）

- 坐标系：b=前右下，n=NED，姿态矩阵为 \(\mathbf{C}_b^n\)
- 重力：讲义 GRS80 公式 (34)(35)
- 姿态：PPT 四元数更新 + 双子样圆锥补偿  
- 速度：比力项（旋转+划桨）+ 重力/哥氏项  
- 位置：梯形积分更新纬经高  
- 零速修正：静止段 `velocity = 0`（讲义简化做法）

## 示例数据达不到讲义指标时

按此顺序排查（不要人为改结果去“凑数”）：

1. IMU 列顺序与单位（角增量 / 速度增量）  
2. 初始条件是否与讲义一致  
3. 姿态矩阵方向、四元数 \(q_0\) 位置  
4. 重力方向（NED 下 \(g^n=[0,0,g]\)）  
5. 地球自转与运输角速度  
6. 双子样缓存是否正确  
7. 时间对齐是否成功  

## 说明

云端环境没有你的本地大文件，因此**示例/实测的最终精度需要你在本地跑 `python main.py example` 验证**。云端可运行 `selftest` 与 `tests/test_basic.py` 确认程序可执行。
