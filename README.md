# INS — 实验三纯惯导动态导航定位

本仓库实现武汉大学惯性导航课程 **实验三：纯惯导动态导航定位** 的 Python 程序。

详细说明、运行方法与配置方式见：

**[Pure_INS/README.md](Pure_INS/README.md)**

快速开始：

```bash
cd Pure_INS
pip install -r requirements.txt
python main.py selftest          # 无需课程数据
python main.py example           # 需自行放入 data/IMU.bin 与 PureINS.bin
```

算法依据：

- `docs/惯性导航实验指导书_实验三.pdf`
- `docs/惯性导航原理_第2部分.pdf`
