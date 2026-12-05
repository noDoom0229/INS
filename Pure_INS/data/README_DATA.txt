请把课程数据文件放在本目录：

示例数据（必须，用于验证程序）：
  IMU.bin
  PureINS.bin

小推车实测数据（示例验证通过后再放）：
  cart_IMU.bin          # 可在 config.py 中改名
  cart_ref.bin          # 助教参考真值（可选，没有则只输出导航结果）

注意：
1. 不要编造数据。
2. 小推车初值请在 config.py 的 CART_INIT 中填写。
3. 零速修正区间请在 config.py 的 ZERO_VELOCITY_INTERVALS 中填写。
