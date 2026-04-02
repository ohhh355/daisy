"""
射电望远镜菊花扫描(Daisy Scan)仿真系统
基于专利: 射电望远镜扫描观测方法及系统
适用于天马65米射电望远镜等大型全可动射电望远镜
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation
from scipy import signal
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class DaisyScanSimulator:
    """
    菊花扫描仿真器
    实现专利中描述的菊花轨迹扫描方法
    """
    
    def __init__(self, telescope_name="天马65米"):
        """
        初始化仿真器
        
        参数:
        telescope_name: 望远镜名称
        """
        self.telescope_name = telescope_name
        self.scan_params = None
        self.trajectory_data = None
        self.coverage_data = None
        
        # 天马望远镜约束条件（根据专利说明）
        self.constraints = {
            'velocity_limit_az': 30.0,      # 方位速度限制 (角分/秒)
            'velocity_limit_el': 15.0,      # 仰角速度限制 (角分/秒)
            'acceleration_limit': 5.0,      # 加速度限制 (角分/秒²)
            'resonance_freq': [0.3, 0.5, 1.2],  # 机械共振频率 (Hz)
            'calibration_period': (10, 60)  # 校准周期范围 (秒)
        }
        
    def calculate_optimal_params(self, 
                                  target_freq_band='Q',
                                  science_goal='imaging',
                                  optimization_method='grid_search'):
        """
        计算最优扫描参数（对应专利步骤S200）
        
        参数:
        target_freq_band: 观测频段 ('K', 'Q', 或其他)
        science_goal: 科学目标 ('imaging', 'spectroscopy', 'mapping')
        optimization_method: 优化方法
        
        返回:
        optimal_params: 最优参数组合 (r0, omega, Omega)
        """
        print("\n" + "="*60)
        print(f"步骤S200: 确定扫描参数最优值")
        print(f"望远镜: {self.telescope_name}")
        print(f"观测频段: {target_freq_band}-band")
        print(f"科学目标: {science_goal}")
        print("="*60)
        
        # 根据频段设置基础参数范围
        if target_freq_band == 'Q':
            # Q波段 (约40GHz) - 专利示例
            r0_range = np.linspace(0.5, 3.0, 10)      # 角分
            tau_range = np.linspace(5, 20, 10)        # 径向周期 (秒)
            # 确保 ω/Ω = π (无理数) 实现非重复覆盖
            omega_Omega_ratio = np.pi
        elif target_freq_band == 'K':
            # K波段 (约22GHz)
            r0_range = np.linspace(1.0, 6.0, 10)
            tau_range = np.linspace(8, 30, 10)
            omega_Omega_ratio = np.pi
        else:
            # 通用设置
            r0_range = np.linspace(1.0, 6.7, 10)
            tau_range = np.linspace(5, 30, 10)
            omega_Omega_ratio = np.pi
        
        best_params = None
        best_cost = float('inf')
        results = []
        
        # 网格搜索优化
        print("\n正在进行参数优化...")
        for r0 in r0_range:
            for tau in tau_range:
                # 计算角频率
                omega = 2 * np.pi / tau
                Omega = omega / omega_Omega_ratio
                
                # 检查约束条件
                if not self._check_constraints(r0, omega, Omega):
                    continue
                
                # 生成临时轨迹评估性能
                t_temp = np.arange(0, 300, 0.1)
                delta_az_temp, delta_el_temp = self._generate_trajectory_points(
                    t_temp, r0, omega, Omega, el_target=45.0
                )
                
                # 评估性能指标
                metrics = self._evaluate_performance_metrics(
                    delta_az_temp, delta_el_temp, t_temp, r0, omega, Omega
                )
                
                # 计算综合成本
                cost = self._calculate_cost_function(metrics)
                
                results.append({
                    'r0': r0,
                    'omega': omega,
                    'Omega': Omega,
                    'tau': tau,
                    'cost': cost,
                    'metrics': metrics
                })
                
                if cost < best_cost:
                    best_cost = cost
                    best_params = (r0, omega, Omega)
        
        self.scan_params = {
            'r0': best_params[0],
            'omega': best_params[1],
            'Omega': best_params[2],
            'tau': 2 * np.pi / best_params[1],
            't_rg': np.pi / best_params[1],  # 中心重访周期
            'omega_Omega_ratio': best_params[1] / best_params[2],
            'v_max': best_params[0] * best_params[1],
            'a_max': best_params[0] * (best_params[1]**2 + best_params[2]**2)
        }
        
        # 打印最优参数
        self._print_optimal_params()
        
        return best_params
    
    def _check_constraints(self, r0, omega, Omega):
        """
        检查约束条件（对应专利权利要求4）
        """
        # 速度约束
        v_max = r0 * omega
        if v_max > min(self.constraints['velocity_limit_az'], 
                      self.constraints['velocity_limit_el']):
            return False
        
        # 加速度约束
        a_max = r0 * (omega**2 + Omega**2)
        if a_max > self.constraints['acceleration_limit']:
            return False
        
        # 校准频率约束
        t_rg = np.pi / omega
        if not (self.constraints['calibration_period'][0] <= t_rg <= 
                self.constraints['calibration_period'][1]):
            return False
        
        # 频率约束 - 避开共振频率
        f_omega = omega / (2 * np.pi)
        f_Omega = Omega / (2 * np.pi)
        for res_freq in self.constraints['resonance_freq']:
            if abs(f_omega - res_freq) < 0.05 or abs(f_Omega - res_freq) < 0.05:
                return False
        
        return True
    
    def _generate_trajectory_points(self, t, r0, omega, Omega, el_target=45.0):
        """
        生成菊花轨迹点（对应专利权利要求2的公式）
        
        方程:
        δAz(t) = r0 * cos(Ωt + φ1) * sin(ωt + φ2) / cos(El_src)
        δEl(t) = r0 * sin(Ωt + φ1) * sin(ωt + φ2)
        """
        phi1 = 0  # 初始相位
        phi2 = 0
        
        el_rad = np.deg2rad(el_target)
        
        delta_az = r0 * np.cos(Omega * t + phi1) * np.sin(omega * t + phi2) / np.cos(el_rad)
        delta_el = r0 * np.sin(Omega * t + phi1) * np.sin(omega * t + phi2)
        
        return delta_az, delta_el
    
    def _evaluate_performance_metrics(self, delta_az, delta_el, t, r0, omega, Omega):
        """
        评估性能指标
        
        包括:
        - 中心重访周期 (t_cyc)
        - 覆盖面积 (S)
        - 采样均匀性系数 (U)
        """
        # 中心重访周期
        t_cyc = np.pi / omega
        
        # 覆盖面积 - 有效覆盖半径
        # 计算轨迹的径向分布
        radii = np.sqrt(delta_az**2 + delta_el**2)
        r_eff = np.percentile(radii, 85)  # 85%分位数作为有效半径
        coverage_area = np.pi * r_eff**2
        
        # 采样均匀性系数
        # 创建网格
        grid_size = 50
        x_grid = np.linspace(-r0*1.2, r0*1.2, grid_size)
        y_grid = np.linspace(-r0*1.2, r0*1.2, grid_size)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # 统计每个网格点的访问次数
        visit_counts = np.zeros((grid_size, grid_size))
        for i in range(len(delta_az)):
            # 找到最近的网格点
            x_idx = np.argmin(np.abs(x_grid - delta_az[i]))
            y_idx = np.argmin(np.abs(y_grid - delta_el[i]))
            visit_counts[y_idx, x_idx] += 1
        
        # 计算均匀性系数 U = 标准差/均值
        non_zero_counts = visit_counts[visit_counts > 0]
        if len(non_zero_counts) > 0:
            uniformity = np.std(non_zero_counts) / np.mean(non_zero_counts)
        else:
            uniformity = 1.0
        
        return {
            't_cyc': t_cyc,
            'coverage_area': coverage_area,
            'uniformity': uniformity,
            'r_eff': r_eff
        }
    
    def _calculate_cost_function(self, metrics):
        """
        计算综合成本函数（对应专利权利要求5）
        
        F = w1 * U/U_ref + w2 * t_cyc/t_ref - w3 * S/S_ref
        """
        # 权重系数（可调）
        w1, w2, w3 = 0.3, 0.3, 0.4
        
        # 参考值
        U_ref = 0.5      # 均匀性系数参考值
        t_ref = 20.0     # 中心重访周期参考值 (秒)
        S_ref = 50.0     # 覆盖面积参考值 (平方角分)
        
        U = metrics['uniformity']
        t_cyc = metrics['t_cyc']
        S = metrics['coverage_area']
        
        cost = w1 * (U / U_ref) + w2 * (t_cyc / t_ref) - w3 * (S / S_ref)
        
        return cost
    
    def _print_optimal_params(self):
        """打印最优参数"""
        print("\n" + "-"*40)
        print("最优扫描参数:")
        print("-"*40)
        print(f"最大径向偏移幅度 r0 = {self.scan_params['r0']:.2f} 角分")
        print(f"径向振荡角频率 ω = {self.scan_params['omega']:.4f} rad/s")
        print(f"进动角频率 Ω = {self.scan_params['Omega']:.4f} rad/s")
        print(f"径向周期 τ = {self.scan_params['tau']:.1f} 秒")
        print(f"中心重访周期 t_rg = {self.scan_params['t_rg']:.1f} 秒")
        print(f"ω/Ω 比值 = {self.scan_params['omega_Omega_ratio']:.4f} (≈π)")
        print(f"理论最大速度 v_max = {self.scan_params['v_max']:.2f} 角分/秒")
        print(f"理论最大加速度 a_max = {self.scan_params['a_max']:.2f} 角分/秒²")
    
    def generate_scan_trajectory(self, duration=600, dt=0.1, el_target=45.0):
        """
        生成完整扫描轨迹（对应专利步骤S300）
        
        参数:
        duration: 扫描持续时间 (秒)
        dt: 时间步长 (秒)
        el_target: 目标仰角 (度)
        """
        if self.scan_params is None:
            raise ValueError("请先调用 calculate_optimal_params() 计算最优参数")
        
        print("\n" + "="*60)
        print(f"步骤S300: 生成扫描轨迹")
        print(f"扫描时长: {duration} 秒")
        print(f"时间步长: {dt} 秒")
        print("="*60)
        
        # 生成时间序列
        t = np.arange(0, duration, dt)
        
        # 生成轨迹点
        delta_az, delta_el = self._generate_trajectory_points(
            t, 
            self.scan_params['r0'],
            self.scan_params['omega'],
            self.scan_params['Omega'],
            el_target
        )
        
        # 计算运动学参数
        velocity_az = np.gradient(delta_az, dt)
        velocity_el = np.gradient(delta_el, dt)
        velocity_sky = np.sqrt(velocity_az**2 + velocity_el**2)
        
        acceleration_az = np.gradient(velocity_az, dt)
        acceleration_el = np.gradient(velocity_el, dt)
        acceleration_sky = np.sqrt(acceleration_az**2 + acceleration_el**2)
        
        # 存储轨迹数据
        self.trajectory_data = {
            'time': t,
            'delta_az': delta_az,
            'delta_el': delta_el,
            'velocity_az': velocity_az,
            'velocity_el': velocity_el,
            'velocity_sky': velocity_sky,
            'acceleration_az': acceleration_az,
            'acceleration_el': acceleration_el,
            'acceleration_sky': acceleration_sky
        }
        
        # 验证约束
        self._verify_trajectory_constraints()
        
        return self.trajectory_data
    
    def _verify_trajectory_constraints(self):
        """验证轨迹约束"""
        print("\n约束验证:")
        print("-"*40)
        
        v_az_max = np.max(np.abs(self.trajectory_data['velocity_az']))
        v_el_max = np.max(np.abs(self.trajectory_data['velocity_el']))
        a_max = np.max(self.trajectory_data['acceleration_sky'])
        
        checks = {
            '方位速度': (v_az_max, self.constraints['velocity_limit_az']),
            '仰角速度': (v_el_max, self.constraints['velocity_limit_el']),
            '加速度': (a_max, self.constraints['acceleration_limit'])
        }
        
        all_passed = True
        for name, (actual, limit) in checks.items():
            passed = actual <= limit
            status = "✓ 通过" if passed else "✗ 失败"
            print(f"{name}: {actual:.2f} <= {limit:.2f} {status}")
            all_passed = all_passed and passed
        
        return all_passed
    
    def simulate_observation(self, beam_fwhm=1.0, noise_level=0.05):
        """
        模拟观测数据采集（对应专利步骤S400）
        
        参数:
        beam_fwhm: 波束宽度 (角分)
        noise_level: 噪声水平
        """
        if self.trajectory_data is None:
            raise ValueError("请先调用 generate_scan_trajectory() 生成轨迹")
        
        print("\n" + "="*60)
        print(f"步骤S400: 模拟观测数据采集")
        print(f"波束宽度: {beam_fwhm} 角分")
        print("="*60)
        
        # 创建天空模型
        grid_size = 200
        extent = self.scan_params['r0'] * 1.5
        x_grid = np.linspace(-extent, extent, grid_size)
        y_grid = np.linspace(-extent, extent, grid_size)
        X, Y = np.meshgrid(x_grid, y_grid)
        
        # 模拟真实天空亮温度分布（高斯峰）
        sky_model = np.exp(-((X)**2 + (Y)**2) / (2 * (beam_fwhm/2.355)**2))
        sky_model = sky_model + noise_level * np.random.randn(grid_size, grid_size)
        
        # 模拟扫描观测
        observed_data = []
        pointing_data = []
        
        sigma_beam = beam_fwhm / 2.355
        
        # 模拟每个时间点的观测
        n_points = len(self.trajectory_data['time'])
        sample_indices = np.linspace(0, n_points-1, min(1000, n_points), dtype=int)
        
        for idx in sample_indices:
            az_pos = self.trajectory_data['delta_az'][idx]
            el_pos = self.trajectory_data['delta_el'][idx]
            
            # 计算波束响应
            distances = np.sqrt((X - az_pos)**2 + (Y - el_pos)**2)
            beam_response = np.exp(-distances**2 / (2 * sigma_beam**2))
            
            # 观测值 = 天空模型与波束的卷积
            obs_value = np.sum(sky_model * beam_response) / np.sum(beam_response)
            
            # 添加观测噪声
            obs_value += noise_level * np.random.randn()
            
            observed_data.append(obs_value)
            pointing_data.append((az_pos, el_pos, self.trajectory_data['time'][idx]))
        
        self.observation_data = {
            'observed_values': np.array(observed_data),
            'pointing_positions': pointing_data,
            'sky_model': sky_model,
            'X': X,
            'Y': Y
        }
        
        return self.observation_data
    
    def reconstruct_image(self, method='gridding'):
        """
        图像重建（对应专利步骤S600）
        
        参数:
        method: 重建方法
        """
        if self.observation_data is None:
            raise ValueError("请先调用 simulate_observation() 进行观测模拟")
        
        print("\n" + "="*60)
        print(f"步骤S600: 图像重建")
        print("="*60)
        
        # 创建输出网格
        grid_size = 150
        extent = self.scan_params['r0'] * 1.2
        x_grid = np.linspace(-extent, extent, grid_size)
        y_grid = np.linspace(-extent, extent, grid_size)
        X_rec, Y_rec = np.meshgrid(x_grid, y_grid)
        
        # 使用网格卷积法重建
        reconstructed = np.zeros((grid_size, grid_size))
        weight_map = np.zeros((grid_size, grid_size))
        
        sigma_smooth = 0.3  # 平滑因子
        
        for obs_val, (az, el, t) in zip(self.observation_data['observed_values'],
                                        self.observation_data['pointing_positions']):
            # 找到最近的网格点
            x_idx = np.argmin(np.abs(x_grid - az))
            y_idx = np.argmin(np.abs(y_grid - el))
            
            # 高斯加权累加
            for i in range(max(0, x_idx-5), min(grid_size, x_idx+6)):
                for j in range(max(0, y_idx-5), min(grid_size, y_idx+6)):
                    dist = np.sqrt((x_grid[i] - az)**2 + (y_grid[j] - el)**2)
                    weight = np.exp(-dist**2 / (2 * sigma_smooth**2))
                    reconstructed[j, i] += obs_val * weight
                    weight_map[j, i] += weight
        
        # 归一化
        weight_map[weight_map == 0] = 1
        reconstructed = reconstructed / weight_map
        
        # 应用高斯滤波平滑
        reconstructed = gaussian_filter(reconstructed, sigma=0.8)
        
        self.reconstructed_image = {
            'image': reconstructed,
            'X': X_rec,
            'Y': Y_rec,
            'x_grid': x_grid,
            'y_grid': y_grid
        }
        
        return self.reconstructed_image
    
    def plot_results(self, save_fig=False):
        """
        绘制仿真结果
        """
        if self.trajectory_data is None:
            raise ValueError("请先生成轨迹数据")
        
        fig = plt.figure(figsize=(16, 12))
        
        # 1. 菊花轨迹图
        ax1 = plt.subplot(2, 3, 1)
        ax1.plot(self.trajectory_data['delta_az'], 
                self.trajectory_data['delta_el'], 
                'b-', linewidth=0.5, alpha=0.7)
        ax1.plot(0, 0, 'r+', markersize=15, label='扫描中心点')
        ax1.set_xlabel('方位偏移 (角分)')
        ax1.set_ylabel('仰角偏移 (角分)')
        ax1.set_title(f'菊花扫描轨迹\nr0={self.scan_params["r0"]:.1f}角分, '
                     f't_rg={self.scan_params["t_rg"]:.1f}s')
        ax1.grid(True, alpha=0.3)
        ax1.axis('equal')
        ax1.legend()
        
        # 添加扫描区域圆
        circle = Circle((0, 0), self.scan_params['r0'], 
                       fill=False, color='r', linestyle='--', alpha=0.5)
        ax1.add_patch(circle)
        
        # 2. 位置随时间变化
        ax2 = plt.subplot(2, 3, 2)
        time_show = self.trajectory_data['time'][:5000]
        az_show = self.trajectory_data['delta_az'][:5000]
        el_show = self.trajectory_data['delta_el'][:5000]
        ax2.plot(time_show, az_show, 'b-', label='方位', alpha=0.7)
        ax2.plot(time_show, el_show, 'r-', label='仰角', alpha=0.7)
        ax2.set_xlabel('时间 (秒)')
        ax2.set_ylabel('偏移量 (角分)')
        ax2.set_title('位置随时间变化')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 速度分布
        ax3 = plt.subplot(2, 3, 3)
        ax3.hist(self.trajectory_data['velocity_sky'], bins=50, 
                density=True, alpha=0.7, color='green', edgecolor='black')
        ax3.axvline(x=self.scan_params['v_max'], color='r', 
                   linestyle='--', label=f'理论最大值: {self.scan_params["v_max"]:.2f}')
        ax3.set_xlabel('速度 (角分/秒)')
        ax3.set_ylabel('概率密度')
        ax3.set_title('速度分布')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. 频谱分析
        ax4 = plt.subplot(2, 3, 4)
        fs = 1.0 / (self.trajectory_data['time'][1] - self.trajectory_data['time'][0])
        f, Pxx = signal.welch(self.trajectory_data['velocity_az'], fs, nperseg=1024)
        ax4.semilogy(f, Pxx, 'b-', linewidth=1)
        for res_freq in self.constraints['resonance_freq']:
            ax4.axvline(x=res_freq, color='r', linestyle='--', alpha=0.5,
                       label=f'共振频率: {res_freq}Hz')
        ax4.set_xlabel('频率 (Hz)')
        ax4.set_ylabel('功率谱密度')
        ax4.set_title('频谱分析')
        ax4.set_xlim([0, 2.0])
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. 覆盖密度图
        ax5 = plt.subplot(2, 3, 5)
        # 创建覆盖密度图
        grid_size = 80
        extent = self.scan_params['r0'] * 1.2
        coverage_map = np.zeros((grid_size, grid_size))
        x_edges = np.linspace(-extent, extent, grid_size)
        y_edges = np.linspace(-extent, extent, grid_size)
        
        for az, el in zip(self.trajectory_data['delta_az'], 
                         self.trajectory_data['delta_el']):
            x_idx = np.digitize(az, x_edges) - 1
            y_idx = np.digitize(el, y_edges) - 1
            if 0 <= x_idx < grid_size and 0 <= y_idx < grid_size:
                coverage_map[y_idx, x_idx] += 1
        
        im = ax5.imshow(coverage_map.T, origin='lower', 
                       extent=[-extent, extent, -extent, extent],
                       cmap='hot', aspect='auto')
        ax5.set_xlabel('方位偏移 (角分)')
        ax5.set_ylabel('仰角偏移 (角分)')
        ax5.set_title('采样覆盖密度')
        plt.colorbar(im, ax=ax5, label='采样次数')
        
        # 6. 重建图像（如果有）
        ax6 = plt.subplot(2, 3, 6)
        if hasattr(self, 'reconstructed_image'):
            im6 = ax6.imshow(self.reconstructed_image['image'], 
                           extent=[-extent, extent, -extent, extent],
                           cmap='viridis', origin='lower')
            ax6.set_xlabel('方位偏移 (角分)')
            ax6.set_ylabel('仰角偏移 (角分)')
            ax6.set_title('重建图像')
            plt.colorbar(im6, ax=ax6, label='亮度温度')
        else:
            ax6.text(0.5, 0.5, '待重建', ha='center', va='center', fontsize=20)
            ax6.set_title('重建图像')
        
        plt.tight_layout()
        
        if save_fig:
            plt.savefig('daisy_scan_results.png', dpi=150, bbox_inches='tight')
            print("\n图像已保存为 daisy_scan_results.png")
        
        plt.show()
    
    def generate_report(self):
        """
        生成仿真报告
        """
        print("\n" + "="*60)
        print("射电望远镜菊花扫描仿真报告")
        print("="*60)
        print(f"\n望远镜: {self.telescope_name}")
        print(f"\n扫描参数:")
        print(f"  - 最大径向偏移: {self.scan_params['r0']:.2f} 角分")
        print(f"  - 径向周期: {self.scan_params['tau']:.1f} 秒")
        print(f"  - 中心重访周期: {self.scan_params['t_rg']:.1f} 秒")
        print(f"  - ω/Ω 比值: {self.scan_params['omega_Omega_ratio']:.4f}")
        
        if self.trajectory_data:
            print(f"\n运动学特性:")
            print(f"  - 最大方位速度: {np.max(np.abs(self.trajectory_data['velocity_az'])):.2f} 角分/秒")
            print(f"  - 最大仰角速度: {np.max(np.abs(self.trajectory_data['velocity_el'])):.2f} 角分/秒")
            print(f"  - 最大天空速度: {np.max(self.trajectory_data['velocity_sky']):.2f} 角分/秒")
            print(f"  - 最大加速度: {np.max(self.trajectory_data['acceleration_sky']):.2f} 角分/秒²")
        
        print(f"\n约束符合性:")
        print(f"  - 速度约束: {'通过' if self._verify_trajectory_constraints() else '失败'}")
        
        print("\n" + "="*60)


# ============================================================================
# 主程序 - 演示完整的观测流程
# ============================================================================

def main():
    """
    主程序 - 演示完整的菊花扫描观测流程
    对应专利中描述的步骤 S100-S600
    """
    print("="*60)
    print("射电望远镜菊花扫描仿真系统")
    print("基于专利: 射电望远镜扫描观测方法及系统")
    print("="*60)
    
    # 步骤S100: 确定扫描中心点
    print("\n" + "="*60)
    print("步骤S100: 确定扫描中心点")
    print("="*60)
    print("扫描中心点: 强校准源或目标天区中心")
    print("坐标: RA=12h30m00s, Dec=+15°00'00\"")
    
    # 创建仿真器
    simulator = DaisyScanSimulator(telescope_name="天马65米射电望远镜")
    
    # 步骤S200: 计算最优扫描参数
    optimal_params = simulator.calculate_optimal_params(
        target_freq_band='Q',
        science_goal='imaging',
        optimization_method='grid_search'
    )
    
    # 步骤S300: 生成扫描轨迹
    trajectory = simulator.generate_scan_trajectory(
        duration=600,  # 10分钟扫描
        dt=0.1,
        el_target=45.0
    )
    
    # 步骤S400: 模拟观测数据采集
    observation = simulator.simulate_observation(
        beam_fwhm=1.0,  # 波束宽度1角分
        noise_level=0.05
    )
    
    # 步骤S600: 图像重建
    reconstructed = simulator.reconstruct_image(method='gridding')
    
    # 绘制结果
    simulator.plot_results(save_fig=True)
    
    # 生成报告
    simulator.generate_report()
    
    print("\n仿真完成！")
    print("="*60)


if __name__ == "__main__":
    main()
