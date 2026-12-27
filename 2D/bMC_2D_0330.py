from matplotlib.ticker import MaxNLocator
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from untitled2 import E_after_e
# from SeSn import calculate_Se
# from SeSn import calculate_Sn

# --- 0. 材料属性 ---
def material_properties(mat):
    if mat == "Si": # Si
        return 15.0, 3.6, 10.0, 0.50, 0.437, 14, 28.085
    elif mat == "GaAs": # GaAs
        return 21.0, 4.5, 20.0, 0.60, 0.198, 32, 72.322
    elif mat == "SiC": # SiC
        return 20.0, 8.4, 15.0, 0.55, 0.548, 10, 20.048
    elif mat == "GaN": # GaN
        return 25.0, 9.5, 18.0, 0.58, 0.320, 19, 41.865
    elif mat == "NiO": # NiO
        return 25.0, 13.5, 16.0, 0.62, 0.352, 18.0, 37.346
    elif mat == "Ga2O3": # Ga2O3
        return 23.0, 11.0, 14.0, 0.60, 0.353, 17.2, 37.489   
    else:
        raise ValueError(f"Unknown material: {mat}")

def ion_properties(ion):
    if ion == "H": # H
        return 1, 1.008
    elif ion == "alpha": # alpha
        return 2, 4.0026
    elif ion == "carbon": # carbon
        return 6, 12.011
    elif ion == "iron": # iron
        return 26, 55.845
    else:
        raise ValueError(f"Unknown ion: {ion}")

# 电子阻止本领 (Se) 函数: 桥接高能与低能区
def calculate_Se(E_eV):
    """
    计算电子阻止本领 (单位: eV/µm)
    结合 Lindhard (低能) 和 Bethe-Bloch (高能) 机制
    """
    E_keV = np.maximum(E_eV / 1000.0, 1e-3) # 转换为 keV 并防止除以零
    # E_keV = np.exp(E_keV) # 转换回线性能量尺度
    # 低能区 (Lindhard): Se 正比于速度 (~sqrt(E))
    Se_low = 5 * np.sqrt(E_keV) 
    
    # 高能区 (Bethe-Bloch): Se 近似反比于动能 (~1/E)
    Se_high = (0.6e6 / E_keV) * np.log(1.0 + 0.02 * E_keV)
    
    # ZBL 风格调和平均，平滑过渡两个区域
    Se_total = 1.0 / (1.0 / Se_low + 1.0 / Se_high)
    
    return Se_total * 10000 # 从 eV/Å 转换为 eV/µm
    

def calculate_Sn(z1, m1, z2, m2, energy_ev):
    """
    Calculates the nuclear stopping power Sn(E) using the ZBL universal potential.
    
    Parameters:
    z1, m1 : Atomic number and mass (amu) of the projectile
    z2, m2 : Atomic number and mass (amu) of the target
    energy_ev : Projectile kinetic energy in eV
    
    Returns:返回单次碰撞等效能量传递 T, 单位 eV
    sn_ev_angstrom_sq : Stopping cross-section in eV-A^2 / atom
    """
    
    # 1. Calculate the Bohr Screening Radius (a) in Angstroms
    a = 0.8854 * 0.529 / (z1**0.23 + z2**0.23)
    
    # 2. Convert energy to dimensionless reduced energy (epsilon)
    # Factor 14.4 eV-A is (e^2 / 4*pi*epsilon_0)
    epsilon = (a * m2 * energy_ev) / (z1 * z2 * 14.4 * (m1 + m2))
    
    # 3. Calculate the universal reduced nuclear stopping Sn(epsilon)
    # Semi-empirical fit from ZBL
    if epsilon <= 30:
        sn_epsilon = 0.5 * np.log(1 + 1.1383 * epsilon) / (epsilon + 0.01321 * epsilon**0.21226 + 0.19593 * epsilon**0.5)
    else:
        sn_epsilon = np.log(epsilon) / (2 * epsilon)
        
    # 4. Convert reduced stopping back to an effective collision energy scale [eV]
    # Prefactor constant (pi * a * e^2 * Z1 * Z2 * M1 / (M1 + M2))
    prefactor = (np.pi * a * z1 * z2 * 14.4 * m1) / (m1 + m2)
    sn_physical = prefactor * sn_epsilon

    scale_factor = 5e5 # Convert
    
    return sn_physical*scale_factor # Convert

def calculate_scatter_theta(T, E, m1, m2):
    if E <= 0:
        return 0
    
    # 最大能量传递比例
    eta_max = 4.0 * m1 * m2 / (m1 + m2)**2
    # 防止超过二体弹性碰撞允许范围
    # eta = T / E
    # eta = np.clip(eta, 0.0, eta_max)
    # cos_theta = 1.0 - eta * (m1 + m2)**2 / (2.0 * m1 * m2)
    # cos_theta = np.clip(cos_theta, -1.0, 1.0)
    # theta = np.arccos(cos_theta)
    theta = (np.random.rand()-0.5) * np.pi
    return theta

def calculate_ion_theta(theta, m1, m2):
    numerator = np.sin(theta)
    denominator = np.cos(theta) + (m1 / m2)
    ion_theta = np.arctan2(numerator, denominator)
    return ion_theta

# --- 1. 参数设置 ---    
width = 0.6
E0 = 1000 * 1e3     # 初始能量 keV
MAT = "Ga2O3" # 材料选择: "Si", "GaAs", "SiC", "GaN", "NiO", "Ga2O3"
ION = "alpha" # 离子选择: "H", "alpha", "carbon", "iron"
E_name = E0/1e3
Ed, Eg, Sigma, K_se, gamma, z_t, m_t = material_properties(MAT)
z_p, m_p = ion_properties(ION)
E_stop = 10.0     # 停止模拟的能量阈值 (eV)
nparticles = 500  # 模拟粒子数

# --- 2. 数据记录容器 ---
sample_steps = []
sample_xs = []
sample_ys = []
final_positions = []
all_vacancies = []
all_carriers = []

# 核心统计容器：记录每次碰撞的空间位置及能量分配
scatter_x = []
scatter_y = []
scatter_dE_total = []
scatter_dE_e = []
scatter_dE_n = [] 
scatter_scatter_theta_list = []
scatter_ion_theta_list = []


# --- 3. 2D 蒙特卡洛主循环 ---
for i in range(nparticles):
    E = E0
    X, Y = 0.0, 0.0
    theta = 0.0  # 初始入射角（假设垂直入射，theta=0 为进入深度的方向）
    step = 0
    
    if i <= 5:
        t_x, t_y, t_step = [X], [Y], [step]
    
    while E > E_stop:
        # 1. 采样自由程
        S = -np.log(np.random.rand()**2) / Sigma
        
        # 2. 电子能损 (Se)核碰撞 (Sn) 与 散射角采样
        Se = calculate_Se(E)
        dE_e = Se * S
        actual_Ee = min(dE_e, E * 0.99)
        E -= actual_Ee
        if E <= 0:
            break
        num_c = int(0.8 * actual_Ee / (2 * Eg))

        T_raw = calculate_Sn(z_p, m_p, z_t, m_t, E)
        # 单次弹性碰撞允许的最大能量传递比例
        eta_max = 4.0 * m_p * m_t / (m_p + m_t)**2
        T_max = eta_max * E
        T = min(T_raw, T_max * 0.999, E * 0.95)
        T = max(T, 0.0)

        # 计算偏转角 (简化处理：如果是硬球碰撞或解析近似)
        scatter_theta = calculate_scatter_theta(T, E, m_p, m_t)
        ion_theta = calculate_ion_theta(scatter_theta, m_p, m_t)
        print(f"Step {step}: E={E:.2f} eV, T={T:.2f} eV, scatter_theta={scatter_theta:.2f} rad, ion_theta={ion_theta:.2f} rad")
        if np.random.rand() < 0.15: theta *= -1
        theta += ion_theta * (1 if np.random.rand() < 0.5 else -1) # 随机左右散射

        # 4. 位置更新 (2D 向量位移)
        X_old, Y_old = X, Y
        X += S * np.cos(theta)
        Y += S * np.sin(theta)
        # X += S * cos_theta
        # Y += S * np.sqrt(1 - cos_theta**2) * (1 if np.random.rand() < 0.5 else -1) # 随机左右散射
        # print(f"Particle {i+1}, Step {step}: E={E:.2f} eV, dE_e={actual_Ee:.2f} eV, S={S:.2f} nm, theta={theta}, X={X:.2f} nm, Y={Y:.2f} nm")
        
        # 边界检查：如果 X < 0，说明粒子由于反向散射飞出了表面
        if X < 0 or abs(Y) > width/2: # 假设材料宽度为 width，Y 超出范围也视为飞出
            E -= T
            break 

        # 5. 记录轨迹点与能量分配 (线性插值记录)
        # 2D 逻辑下，通常记录 (X, Y) 坐标点的能量沉积
        if X >= 0 and abs(Y) <= width/2:
            scatter_x.append((3*X_old+X)/4)
            scatter_y.append((3*Y_old+Y)/4)
            scatter_dE_total.append(actual_Ee/4)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(0)
            all_carriers.append((X, Y)) 
            # all_vacancies.append(0)
            scatter_scatter_theta_list.append(0)
            scatter_ion_theta_list.append(0)

            scatter_x.append((2*X_old+2*X)/4)
            scatter_y.append((2*Y_old+2*Y)/4)
            scatter_dE_total.append(actual_Ee/4)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(0)
            all_carriers.append((X, Y)) 
            # all_vacancies.append(0)
            scatter_scatter_theta_list.append(0)
            scatter_ion_theta_list.append(0)

            scatter_x.append((X_old+3*X)/4)
            scatter_y.append((Y_old+3*Y)/4)
            scatter_dE_total.append(actual_Ee/4)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(0)
            all_carriers.append((X, Y)) 
            # all_vacancies.append(0)
            scatter_scatter_theta_list.append(0)
            scatter_ion_theta_list.append(0)
        
        # 处理能损与位移原子
        if T > Ed:
            num_v = int(0.8 * T / (2 * Ed))
            if num_v > 0:
                all_vacancies.append((X, Y)) # 记录为坐标对
            actual_T_loss = T
        else:
            actual_T_loss = min(T, E * 0.1)
            
        E -= actual_T_loss
        E = max(E, 0.0)

        # 记录每一步的能量分配 (仅记录材料内部)
        if X >= 0 and abs(Y) <= width/2:
            scatter_x.append(X)
            scatter_y.append(Y)
            scatter_dE_total.append(actual_Ee/4 + actual_T_loss)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(actual_T_loss)
            scatter_scatter_theta_list.append(scatter_theta)
            scatter_ion_theta_list.append(ion_theta)

        step += 1
        
        if i <= 5:
            t_x.append(X)
            t_y.append(Y)
            t_step.append(step)

    # 记录最终停留位置
    if X >= 0 and abs(Y) <= width/2:
        final_positions.append((X, Y))
        
    if i <= 5:
        sample_xs.append(t_x)
        sample_ys.append(t_y)

# ============================================================
# 图 1：离子轨迹 2D 投影图 (Trajectories & Stopping Points)
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 8))

# 1. 绘制前 5 个离子的轨迹
colors = cm.plasma(np.linspace(0, 0.8, len(sample_xs)))
for i, (t_x, t_y) in enumerate(zip(sample_xs, sample_ys)):
    ax1.plot(t_y, t_x, color=colors[i], alpha=0.6, linewidth=1.5, label=f'Trajectory {i+1}' if i==0 else "")

# 2. 绘制所有离子的最终停留位置 (打点)
final_final_pos = np.array(final_positions)
ax1.scatter(final_final_pos[:, 1], final_final_pos[:, 0], 
            color='red', s=5, alpha=0.3, marker='o', label='Stopping Points')

# 3. 界面美化与标注
ax1.set_xlabel('Lateral Y [$\mu$m]', fontsize=12)
ax1.set_ylabel('Depth [$\mu$m]', fontsize=12)
ax1.set_title(f'2D Ion Trajectories & Stopping Range (E0 = {E_name} keV)', fontsize=14, fontweight='bold')

# 设置坐标轴比例一致 (例如 1:1)，真实反映离子路径形状
ax1.axis('equal') 

# Y轴方向反转（通常深度往下增加，或者根据您的 X 轴定义调整）
ax1.invert_yaxis() 

# 限制显示区域（可根据数据自动调整，这里假设 X>0 为材料内部）
# ax1.set_xlim(np.min(final_final_pos[:, 1])*1.1, np.max(final_final_pos[:, 1])*1.1)
# ax1.set_ylim(bottom=0) # 顶部从 0 (表面) 开始
ax1.set_xlim(-width/2, width/2) # 根据材料宽度限制 Y 轴范围

# 添加表面线
ax1.axhline(0, color='black', linewidth=2, linestyle='-')
ax1.axvline(-width/2, color='black', linewidth=2, linestyle='-')
ax1.axvline(width/2, color='black', linewidth=2, linestyle='-')
ax1.text(ax1.get_xlim()[1]*1.95, ax1.get_ylim()[0]*0.05, 'Surface', color='black', fontweight='bold')

ax1.legend(loc=0)
# fig1.tight_layout()
plt.savefig(f'2D_Trajectories_{MAT}_{ION}_{E_name}keV.pdf')

# ============================================================
# 图 2：Defect and Ion Mapping (2D 空间分布图)
# ============================================================
fig2, (ax2c, ax2a, ax2b) = plt.subplots(1, 3, figsize=(8, 4), sharey=True)

# 将数据转换为 numpy 数组
vac_pos = np.array(all_vacancies) if len(all_vacancies) > 0 else np.empty((0, 2))
car_pos = np.array(all_carriers) if len(all_carriers) > 0 else np.empty((0, 2))
ion_pos = np.array(final_positions) if len(final_positions) > 0 else np.empty((0, 2))

# --- 子图 2a: 缺陷 (空位) 分布图 ---
if len(vac_pos) > 0:
    # 使用 hexbin 绘制密度图，cmap 使用 'viridis' 或 'Greens'
    hb1 = ax2a.hexbin(vac_pos[:, 1], vac_pos[:, 0], cmap='viridis', mincnt=1)
    cb1 = fig2.colorbar(hb1, ax=ax2a)
    cb1.set_label('Vacancy Counts')
    ax2a.set_title('Vacancies Mapping', fontsize=14)
else:
    ax2a.text(0.5, 0.5, 'No Vacancies Generated', transform=ax2a.transAxes, ha='center')

# ax2a.yaxis.set_major_locator(MaxNLocator(integer=True))
ax2a.set_xlabel('Lateral position [$\mu$m]')
ax2a.set_ylabel('Depth [$\mu$m]')
ax2a.set_xlim(-width/2, width/2)
ax2a.invert_yaxis() # 深度向下

# --- 子图 2b: 电子空穴 分布图 ---
if len(car_pos) > 0:
    # 使用 hexbin 绘制密度图，cmap 使用 'viridis' 或 'Greens'
    hb2 = ax2b.hexbin(car_pos[:, 1], car_pos[:, 0], cmap='viridis', mincnt=1)
    cb2 = fig2.colorbar(hb2, ax=ax2b)
    cb2.set_label('E-h Pairs Counts')
    ax2b.set_title('E-h Pairs Mapping', fontsize=14)
else:
    ax2b.text(0.5, 0.5, 'No Carriers Generated', transform=ax2b.transAxes, ha='center')

# ax2b.yaxis.set_major_locator(MaxNLocator(integer=True))
ax2b.set_xlabel('Lateral position [$\mu$m]')
ax2b.set_ylabel('Depth [$\mu$m]')
ax2b.set_xlim(-width/2, width/2)
ax2b.invert_yaxis() # 深度向下


# --- 子图 2c: 注入离子 最终分布图 ---
if len(ion_pos) > 0:
    # 使用 hexbin 绘制离子分布，cmap 使用 'magma' 或 'Reds'
    hb3 = ax2c.hexbin(ion_pos[:, 1], ion_pos[:, 0], cmap='magma', mincnt=1)
    # cb3 = fig2.colorbar(hb3, ax=ax2c)
    # cb3.set_label('Ion counts')
    ax2c.set_title('$\\alpha$ Stopping Mapping', fontsize=14)
else:
    ax2c.text(0.5, 0.5, 'No Ions Stopped in Target', transform=ax2c.transAxes, ha='center')

ax2c.set_xlabel('Lateral position [$\mu$m]')
ax2c.set_ylabel('Depth [$\mu$m]')
ax2c.set_xlim(-width/2, width/2)
# ax2c.yaxis.set_major_locator(MaxNLocator(integer=True))
ax2b.invert_yaxis()

# 修饰：添加表面线和网格
for ax in [ax2a, ax2b, ax2c]:
    ax.axhline(0, color='black', linewidth=2)  # 表面
    ax.tick_params(axis='both', direction='in')
    # ax.grid(True, linestyle=':', alpha=0.4)

# fig2.suptitle(f'Defect and Ion Mapping: {ION} in {MAT} at {E_name} keV', fontsize=15, fontweight='bold')
fig2.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(f'2D_Mapping_{MAT}_{ION}_{E_name}keV.pdf')


# ============================================================
# 图 3：1D 深度分布曲线 (Depth Profiles)
# ============================================================
fig3, ax3 = plt.subplots(figsize=(8, 6))

if len(vac_pos) > 0:
    ax3.hist(vac_pos[:, 0], bins=100, orientation='horizontal', density=True, 
             alpha=0.3, color='green', label='Vacancy Profile')
if len(ion_pos) > 0:
    ax3.hist(ion_pos[:, 0], bins=100, orientation='horizontal', density=True, 
             histtype='step', linewidth=0.5, color='red', label='Ion Range Profile')

ax3.set_title('1D Depth Distribution Profiles')
ax3.set_xlabel('Normalized Density')
ax3.set_ylabel('Depth [$\mu$m]')
ax3.invert_yaxis()
ax3.legend()
plt.tight_layout()
plt.savefig(f'1D_Profile_{MAT}_{ION}_{E_name}keV.pdf')