# INS — 实验三纯惯导动态导航定位

Python 实现课程实验三：纯惯导机械编排、示例验证、小推车解算与零速修正对比。

说明见 **[Pure_INS/README.md](Pure_INS/README.md)**，代码整理说明见 **[Pure_INS/代码整理说明.md](Pure_INS/代码整理说明.md)**。

```bash
cd Pure_INS
python -m pip install -r requirements.txt
python main.py example     # 需 data/IMU.bin、PureINS.bin
python main.py cart
python main.py cart_zupt
```

资料：`docs/惯性导航实验指导书_实验三.pdf`、`docs/惯性导航原理_第2部分.pdf`
