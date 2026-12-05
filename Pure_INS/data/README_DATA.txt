请把课程数据文件放在本目录：

示例数据（必须，用于验证程序）：
  IMU.bin
  PureINS.bin

小推车实测数据（示例验证通过后再放）：
  cart_IMU.bin          # 可在 config.py 中改名
  cart_ref.txt          # 助教参考真值（迈普/GINS 文本导出也可）

文本参考真值格式示例（有文件头也可）：
  Week GPSTime Latitude Longitude H-Ell Vel-N Vel-E Vel-D Roll Pitch Heading ...

注意：
1. 不要编造数据。
2. 小推车初值可用 attitude_source="from_ref" 自动从 cart_ref.txt 读取。
3. 零速修正区间请在 config.py 的 ZERO_VELOCITY_INTERVALS 中填写。
