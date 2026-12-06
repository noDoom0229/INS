# 实验三：纯惯导动态导航定位

按实验指导书完成：示例验证、小推车解算、零速修正（速度置零）对比。

## 结构

| 文件 | 作用 |
|------|------|
| `main.py` | 入口（example / cart / cart_zupt） |
| `config.py` | 路径、初值、地球参数、零速区间 |
| `read_data.py` | 读 IMU.bin / RAWIMUX ASC / 参考结果 |
| `coordinate.py` | 曲率半径、重力、ω_ie、ω_en、站心 NE |
| `attitude.py` | 四元数与姿态更新 |
| `velocity.py` | 速度更新 |
| `position.py` | 位置更新 |
| `pure_ins.py` | 机械编排主循环 |
| `zero_velocity.py` | 静止段速度置零 |
| `analysis.py` | 误差、存 CSV、统计 |
| `plot_result.py` | 报告常用图 |

## 数据（放在 `data/`）

- 示例：`IMU.bin`、`PureINS.bin`
- 小推车：含 `#RAWIMUXA` 的 ASC、`cart_ref.txt`
- 不要把 NovAtelConvert 协议 bin 当成讲义增量文件

## 运行

```powershell
cd Pure_INS
python main.py example
python main.py cart
python main.py cart_zupt
```

依赖：已安装 `numpy`、`matplotlib` 即可（如 PyCharm 的 gnss 环境）。

初值与零速区间在 `config.py`。结果在 `output/`。

## 常用输出图

- `example_err_pos/vel/att.png`
- `cart*_err_pos/vel/att.png`、`cart*_traj_ne.png`、`cart*_height.png`
- `zupt_err_vel.png`、`zupt_err_pos.png`、`zupt_traj_ne.png`
