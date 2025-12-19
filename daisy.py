import numpy as np
import matplotlib.pyplot as plt

# 参数（与JCMT文档中类似）
r0 = 240  # 角秒
Omega = 2*np.pi / 60  # 慢速旋转，周期60秒
omega = 4 * Omega     # 快速径向振荡，ω/Ω=4
total_time = 25       # 仿真25秒
dt = 0.1              # 时间步长0.1秒

# 生成时间序列
t = np.arange(0, total_time, dt)

# 经典Daisy公式
x = r0 * np.sin(omega * t) * np.cos(Omega * t)
y = r0 * np.sin(omega * t) * np.sin(Omega * t)

# 计算速度（数值微分）
vx = np.gradient(x, dt)
vy = np.gradient(y, dt)
speed = np.sqrt(vx**2 + vy**2)

# 计算加速度
ax = np.gradient(vx, dt)
ay = np.gradient(vy, dt)
acceleration = np.sqrt(ax**2 + ay**2)

# 绘图
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. 轨迹
axes[0].plot(x, y, linewidth=0.5)
axes[0].set_aspect('equal')
axes[0].set_title('Daisy Scan Trajectory')
axes[0].set_xlabel('X offset (arcsec)')
axes[0].set_ylabel('Y offset (arcsec)')
axes[0].grid(True)

# 2. 速度随时间变化
axes[1].plot(t, speed)
axes[1].set_title('Scan Speed vs Time')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Speed (arcsec/s)')
axes[1].grid(True)
axes[1].set_ylim(0, 1.2*np.max(speed))

# 3. 加速度随时间变化
axes[2].plot(t, acceleration)
axes[2].set_title('Acceleration vs Time')
axes[2].set_xlabel('Time (s)')
axes[2].set_ylabel('Acceleration (arcsec/s²)')
axes[2].grid(True)
axes[2].set_ylim(0, 1.2*np.max(acceleration))

plt.tight_layout()
plt.show()

# 输出关键统计数据
print(f"最大速度: {np.max(speed):.1f} arcsec/s")
print(f"最大加速度: {np.max(acceleration):.1f} arcsec/s²")
print(f"速度波动范围: {np.min(speed):.1f} 到 {np.max(speed):.1f} arcsec/s")