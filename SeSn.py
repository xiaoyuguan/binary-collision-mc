import numpy as np
import matplotlib.pyplot as plt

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
    
    return Se_low * 10000, Se_high * 10000, Se_total * 10000 # 从 eV/Å 转换为 eV/µm
    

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


Ed = 0         # 平均位移能 (eV)
Eg = 0          # 产生一对电子-空穴对的平均有效辐射电离能 (eV)
Sigma = 0       # 宏观截面 (1/um)
K_se = 0        # 电子阻止常数
gamma = 0     # 最大能量传递因子 (He -> GaAs)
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
    


MAT = "GaN" # 材料选择: "Si", "GaAs", "SiC", "GaN", "NiO", "Ga2O3"
Ed, Eg, Sigma, K_se, gamma, z_t, m_t = material_properties(MAT)
z_p, m_p = 1, 1.008 # Particle (Proton)
E_eV_test = np.logspace(3, 8, 1000) 

Se_low_test, Se_high_test, Se_total_test = calculate_Se(E_eV_test)
plt.figure(figsize=(10, 6))
# 绘制低能渐近线
plt.plot(E_eV_test, Se_low_test, color='dodgerblue', linestyle='--', linewidth=2, 
         label=r'Low-E Regime: Lindhard ($S_e \propto \sqrt{E}$)')
# 绘制高能渐近线
plt.plot(E_eV_test, Se_high_test, color='red', linestyle='--', linewidth=2, 
         label=r'High-E Regime: Bethe-Bloch ($S_e \propto \frac{\ln(E)}{E}$)')
# 绘制真实总能损曲线
plt.plot(E_eV_test, Se_total_test, color='black', linewidth=3, 
         label='Total $S_e$ (ZBL Harmonic Mean)')
# 设置双对数坐标轴 (Log-Log Scale)
plt.xscale('log')
# plt.yscale('log')
# 设置轴标签和标题
plt.xlabel('Ion Energy $E$ (eV)', fontsize=14)
plt.ylabel('Electronic Stopping Power $S_e$ (eV/µm)', fontsize=14)
# plt.title('Electronic Stopping Power ($S_e$) vs. Energy', fontsize=16)
# 设置合理的显示范围
# plt.xlim(1e3, 1e8)
plt.ylim(1e4, 5e6)
# 开启主副网格线，方便在对数图上读数
# plt.grid(True, which="both", ls="--", alpha=0.5)
# 显示图例
plt.legend(fontsize=12, loc=0, framealpha=0)
# 保存并显示图像
# plt.savefig('Se_vs_Energy.pdf')

Sn_test = [calculate_Sn(z_p, m_p, z_t, m_t, e) for e in E_eV_test]
plt2 = plt.twinx()
plt2.plot(E_eV_test, Sn_test, color='red', linewidth=3, label='Nuclear Stopping Power ($S_n$)')
# plt.xlabel('Ion Energy $E$ (eV)', fontsize=14)
plt2.set_ylabel('Nuclear Stopping Power $S_n$ (eV/µm)', fontsize=14)
# plt.xlim(1e2, 1e6)
plt.ylim(1e4, 5e6)
plt2.legend(fontsize=12, loc=6, framealpha=0)
plt.savefig(f'S_E_{MAT}.pdf')
plt.show()