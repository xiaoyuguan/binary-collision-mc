from matplotlib.ticker import MaxNLocator
import numpy as np
import matplotlib.pyplot as plt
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

def ion_properties(ion):
    if ion == "H": # H
        return 1, 1.008
    elif ion == "alpha": # alpha
        return 2, 4.0026
    elif ion == "carbon": # carbon
        return 6, 12.011
    elif ion == "iron": # iron
        return 26, 55.845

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
    
    Returns:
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
        
    # 4. Convert reduced stopping back to physical units (eV-A^2 / atom)
    # Prefactor constant (pi * a * e^2 * Z1 * Z2 * M1 / (M1 + M2))
    prefactor = (np.pi * a * z1 * z2 * 14.4 * m1) / (m1 + m2)
    sn_physical = prefactor * sn_epsilon

    scale_factor = 50 # Convert from eV-A^2/atom to eV/µm (assuming 1 atom/Å^3 density)
    
    return sn_physical*10000.0*scale_factor # Convert from eV-A^2/atom to eV/µm (assuming 1 atom/Å^3 density)

# --- 1. 参数设置 ---    
E0 = 100 * 1e3     # 初始能量 keV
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
final_positions = []
all_vacancies = []

# 核心统计容器：记录每次碰撞的空间位置及能量分配
scatter_x = []
scatter_dE_total = []
scatter_dE_e = []
scatter_dE_n = [] # 新增：记录核损耗

# --- 3. 蒙特卡洛主循环 ---
for i in range(nparticles):
    E = E0
    X = 0.0
    omega = 1
    step = 0
    
    if i < 5:
        t_x, t_step = [X], [step]
    
    while E > E_stop:
        # 采样自由程
        # S = np.random.exponential(scale=1.0/Sigma)
        S = -np.log(np.random.rand()**2) / Sigma
        
        # # 电子能损 (Se)
        # S_angstrom = S * 10000
        # Delta_Ee = K_se * np.sqrt(E) * S_angstrom
        # actual_Ee = min(Delta_Ee, E * 0.95)
        # E -= actual_Ee

        # 电子能损 (Se)
        Se = calculate_Se(E)
        dE_e = Se * S
        actual_Ee = min(dE_e, E * 0.99) # 确保能损不超过当前动能
        E -= actual_Ee
        
        # 位置更新
        X_old = X
        if np.random.rand() < 0.15: omega *= -1
        X += omega * S
        if X < 0: break # 背散射出表面

        if X >= 0:
            scatter_x.append((3*X_old+X)/4)
            scatter_dE_total.append(actual_Ee/4)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(0)
            scatter_x.append((2*X_old+2*X)/4)
            scatter_dE_total.append(actual_Ee/4)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(0)
            scatter_x.append((X_old+3*X)/4)
            scatter_dE_total.append(actual_Ee/4)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(0)
        
        # 核碰撞 (Sn)
        T = calculate_Sn(z_p, m_p, z_t, m_t, E)
        actual_T_loss = 0

        if T > Ed:
            num_v = int(0.8 * T / (2 * Ed))
            if num_v > 0:
                all_vacancies.extend([X] * num_v)
            actual_T_loss = T
        else:
            actual_T_loss = min(T, E * 0.1) 
        E -= actual_T_loss
        
        
        # 记录每一步的能量分配 (仅记录材料内部)
        if X >= 0:
            scatter_x.append(X)
            scatter_dE_total.append(actual_Ee/4 + actual_T_loss)
            scatter_dE_e.append(actual_Ee/4)
            scatter_dE_n.append(actual_T_loss)

        
        step += 1
            
        if i < 5:
            t_x.append(X)
            t_step.append(step)

    # 记录最终位置
    if X >= 0:
        final_positions.append(X)
        
    if i < 5:
        sample_xs.append(t_x)
        sample_steps.append(t_step)

# --- 4. 统一网格化处理 (Binning) ---
max_depth = max(final_positions) * 1.1 if final_positions else 1.0
bins = np.linspace(0, max_depth, 60)
bin_width = bins[1] - bins[0]
bin_centers = bins[:-1] + bin_width / 2 # 用于绘制折线图的中心点

# --- 5. 创建 3x2 绘图面板 ---
fig, axes = plt.subplots(2, 2, figsize=(9, 8))
# fig.suptitle(f"1D Ion Implantation Simulation ({E_name} keV, {nparticles} particles)", fontsize=16)

# ==========================================
# Plot Step Number vs. Position
# ==========================================
# ax1 = plt.figure(figsize=(10, 6))
ax1 = axes[0, 0]
for idx in range(len(sample_xs)):
    ax1.plot(sample_xs[idx], sample_steps[idx], marker='.', linestyle='-', alpha=0.7, label=f'Ion {idx+1}')
# ax1.set_title("(a) Step Number vs. Position (First 5 Ions)")
ax1.set_xlabel("Position [µm]")
ax1.set_ylabel("Step Number")
ax1.legend(frameon=False)
ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
# ax1.savefig(f"Step_Pos_{MAT}_{E0}keV.pdf")

# ==========================================
# Ion Distribution
# ==========================================
ax2 = axes[0, 1]
ax2.hist(final_positions, bins=bins, color='gray', edgecolor='black', alpha=0.7)
# counts, _, _ = ax2.hist(final_positions, bins=bins, color='gray', edgecolor='black', alpha=0.7)
ticks = ax2.get_yticks()
ax2.set_yticklabels([f"{tick/nparticles:.3f}" for tick in ticks])
# ax2.set_title("(b) Final Ion Distribution")
# ax2.set_ylim(0, 0.01)
ax2.set_xlabel("Position [µm]")
ax2.set_ylabel("Probability per Alpha [%]")
# ax2.savefig(f"FinalIon_Pos_{MAT}_{E0}keV.pdf")

# ==========================================
# Defect Distribution
# ==========================================
ax3 = axes[1, 0]
if all_vacancies:
    counts, _ = np.histogram(all_vacancies, bins=bins)
    ax3.bar(bins[:-1], counts / nparticles, width=bin_width, align='edge', color='salmon', edgecolor='black', alpha=0.8, label="vacancies")
# ax3.xscale('log')
# ax3.yscale('log')
# ax3.set_title("(c) Defect and Charged Carrier Distribution")
ax3.set_xlabel("Position [µm]")
ax3.set_ylabel("# vacancies")
# ax3.legend(["vacancies"], loc=1, frameon=False)

ax5 = ax3.twinx()
carriers_generated = np.array(scatter_dE_e) / Eg
carrier_counts, _ = np.histogram(scatter_x, bins=bins, weights=carriers_generated)
carriers_per_um = carrier_counts / nparticles / bin_width
# ax5.xscale('log')
# ax5.yscale('log')
ax5.plot(bin_centers, carriers_per_um, color='dodgerblue', linewidth=2, label="e-h pairs")
ax5.fill_between(bin_centers, carriers_per_um, color='dodgerblue', alpha=0.3)
# ax5.set_title("Fig 5: Charged Carrier Gen. vs. Position")
# ax5.set_xlabel("Position [µm]")
ax5.set_ylabel("# e-h pairs")
# ax5.legend(["e-h pairs"], loc=5, frameon=False)

h1, l1 = ax3.get_legend_handles_labels()
h2, l2 = ax5.get_legend_handles_labels()
# l1 = ["vacancies"]
# l2 = ["e-h pairs"]
ax3.legend(h1 + h2, l1 + l2, loc=1, frameon=False)

# ax5.savefig(f"Gen_Pos_{MAT}_{E0}keV.pdf")

# ==========================================
# 数据网格化与可视化 (Bragg Curve)
# ==========================================
ax7 = axes[1, 1]

# 统计每个深度 bin 中的平均能量沉积 (dE/dx)
e_counts, _ = np.histogram(scatter_x, bins=bins, weights=scatter_dE_e)
n_counts, _ = np.histogram(scatter_x, bins=bins, weights=scatter_dE_n)

# 归一化为 eV/µm per ion
dE_dx_electronic = e_counts / nparticles / bin_width
dE_dx_nuclear = n_counts / nparticles / bin_width
dE_dx_total = dE_dx_electronic + dE_dx_nuclear

# 绘制总能量损失 (Bragg Curve)
ax7.plot(bin_centers, dE_dx_total, color='black', linewidth=2.5, label='Total dE/dx')
ax7.fill_between(bin_centers, dE_dx_total, color='purple', alpha=0.2)

# 绘制电子和核阻碍的分量
ax7.plot(bin_centers, dE_dx_electronic, color='dodgerblue', linestyle='--', linewidth=2, label='Electronic Stopping, $S_e$')
ax7.plot(bin_centers, dE_dx_nuclear, color='red', linewidth=2, label='Nuclear Stopping, $S_n$')

# 图表修饰
# ax7.set_title(f"(d) {E_name} keV {ION} in {MAT}")
ax7.set_xlabel("Depth [µm]")
ax7.set_ylabel("Stopping Power [eV/µm]")
ax7.set_xlim(0, max_depth)
# ax7.set_xlim(0, 1)
ax7.set_ylim(0, max(dE_dx_total) * 1.1)
ax7.legend(loc=0, frameon=False)
# ax7.savefig(f"SeSn_depth_{MAT}_{E0}keV.pdf")

# --- 调整布局并显示 ---
plt.tight_layout(rect=[0, 0.03, 1, 0.96])
plt.savefig(f"bMC_{MAT}_{ION}_{E_name}keV.pdf")
# plt.show()

# ==========================================
# Figure 2: Se and Sn Proportion (%) vs. Position
# ==========================================
fig6, ax6 = plt.subplots(figsize=(5, 4))
# 分别计算每个深度 bin 里的 Se 和 Sn 总损耗
e_counts, _ = np.histogram(scatter_x, bins=bins, weights=scatter_dE_e)
n_counts, _ = np.histogram(scatter_x, bins=bins, weights=scatter_dE_n)

# 避免除以 0，只计算有能量沉积的区域
valid = (e_counts + n_counts) > 0
se_ratio = np.zeros_like(e_counts, dtype=float)
sn_ratio = np.zeros_like(n_counts, dtype=float)

se_ratio[valid] = e_counts[valid] / (e_counts[valid] + n_counts[valid]) * 100
sn_ratio[valid] = n_counts[valid] / (e_counts[valid] + n_counts[valid]) * 100

# 绘制 100% 堆叠面积图
ax6.stackplot(bin_centers, se_ratio, sn_ratio, 
              labels=['Electronic (Se %)', 'Nuclear (Sn %)'], 
              colors=['#4E79A7', '#E15759'], alpha=0.8)

# 添加 50% 基准线，直观指示物理反转点
ax6.axhline(50, color='white', linestyle='--', linewidth=1.5, alpha=0.8)

# ax6.set_title("Stopping Power Proportion (Se vs. Sn)")
ax6.set_xlabel("Position [µm]")
ax6.set_ylabel("Percentage of Total Energy Loss [%]")
ax6.set_ylim(0, 100)
ax6.set_xlim(0, max_depth)
ax6.legend(loc='upper right', frameon=False)
fig6.tight_layout(rect=[0, 0.03, 1, 0.96])
fig6.savefig(f"SeSn_Proportion_{MAT}_{ION}{E_name}keV.pdf")