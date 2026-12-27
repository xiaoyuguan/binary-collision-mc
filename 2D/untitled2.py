#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Apr  5 17:24:47 2026

@author: guoting
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ============================================================
# 0. 材料属性
# ============================================================
def material_properties(mat):
    if mat == "Si":      # Si
        return 15.0, 3.6, 10.0, 0.50, 0.437, 14, 28.085
    elif mat == "GaAs":  # GaAs
        return 21.0, 4.5, 20.0, 0.60, 0.198, 32, 72.322
    elif mat == "SiC":   # SiC
        return 20.0, 8.4, 15.0, 0.55, 0.548, 10, 20.048
    elif mat == "GaN":   # GaN
        return 25.0, 9.5, 18.0, 0.58, 0.320, 19, 41.865
    elif mat == "NiO":   # NiO
        return 25.0, 13.5, 16.0, 0.62, 0.352, 18.0, 37.346
    elif mat == "Ga2O3": # Ga2O3
        return 23.0, 11.0, 14.0, 0.60, 0.353, 17.2, 37.489
    else:
        raise ValueError(f"Unknown material: {mat}")


def ion_properties(ion):
    if ion == "H":
        return 1, 1.008
    elif ion == "alpha":
        return 2, 4.0026
    elif ion == "carbon":
        return 6, 12.011
    elif ion == "iron":
        return 26, 55.845
    else:
        raise ValueError(f"Unknown ion: {ion}")


# ============================================================
# 电子阻止本领 Se(E)
# 这里仍按“每一步电子能损 = Se * S”来用
# ============================================================
def calculate_Se(E_eV):
    """
    计算电子阻止本领 (近似按 eV/µm 使用)
    """
    E_keV = np.maximum(E_eV / 1000.0, 1e-3)

    # 低能区 (Lindhard): Se ~ sqrt(E)
    Se_low = 5 * np.sqrt(E_keV)

    # 高能区 (Bethe-Bloch-like)
    Se_high = (0.6e6 / E_keV) * np.log(1.0 + 0.02 * E_keV)

    # 平滑桥接
    Se_total = 1.0 / (1.0 / Se_low + 1.0 / Se_high)

    return Se_total * 10000.0


# ============================================================
# 单次碰撞核能量损失 T(E)
# 按你的“情况1”定义：
# 这里返回的是一次碰撞传给靶原子的能量，单位 eV
# 注意：虽然函数名仍叫 calculate_Sn，但此处已不再把它当 stopping power 使用
# ============================================================
def calculate_Sn(z1, m1, z2, m2, energy_ev):
    """
    返回单次碰撞等效能量传递 T，单位 eV
    （按你的当前建模假设来用）
    """
    # 1. Bohr Screening Radius (Å)
    a = 0.8854 * 0.529 / (z1**0.23 + z2**0.23)

    # 2. Reduced energy epsilon
    epsilon = (a * m2 * energy_ev) / (z1 * z2 * 14.4 * (m1 + m2))

    # 3. Reduced nuclear stopping-like term
    if epsilon <= 30:
        sn_epsilon = (
            0.5 * np.log(1 + 1.1383 * epsilon)
            / (epsilon + 0.01321 * epsilon**0.21226 + 0.19593 * epsilon**0.5)
        )
    else:
        sn_epsilon = np.log(epsilon) / (2 * epsilon)

    # 4. Convert back to an effective collision energy scale
    prefactor = (np.pi * a * z1 * z2 * 14.4 * m1) / (m1 + m2)
    sn_physical = prefactor * sn_epsilon

    # 这里不再解释为 eV/um，而直接作为单次碰撞等效能量规模
    scale_factor = 50.0*10000 # 这个数值需要根据实际情况调整，以确保 T 的物理合理性
    T_collision = sn_physical * scale_factor

    return T_collision


# ============================================================
# 由单次碰撞能量传递 T 反解质心系散射角 theta_cm
#
# ΔE / E = [2 m1 m2 / (m1 + m2)^2] * (1 - cos(theta_cm))
# => cos(theta_cm) = 1 - (ΔE/E) * (m1+m2)^2 / (2 m1 m2)
# ============================================================
def calc_scatter_theta(T, E, m1, m2):
    if E <= 0:
        return 0.0

    eta_max = 4.0 * m1 * m2 / (m1 + m2)**2
    eta = T / E
    eta = np.clip(eta, 0.0, eta_max)

    cos_theta = 1.0 - eta * (m1 + m2)**2 / (2.0 * m1 * m2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    theta_cm = np.arccos(cos_theta)
    return theta_cm


# ============================================================
# 质心系散射角 -> 实验室系离子偏转角
#
# tan(theta_lab) = sin(theta_cm) / (cos(theta_cm) + m1/m2)
# ============================================================
def calc_ion_theta(theta_cm, m1, m2):
    numerator = np.sin(theta_cm)
    denominator = np.cos(theta_cm) + (m1 / m2)
    theta_lab = np.arctan2(numerator, denominator)
    return theta_lab


# ============================================================
# 1. 参数设置
# ============================================================
width = 0.6
E0 = 100 * 1e3     # 初始能量 eV
MAT = "Ga2O3"
ION = "iron"
E_name = E0 / 1e3

Ed, Eg, Sigma, K_se, gamma, z_t, m_t = material_properties(MAT)
z_p, m_p = ion_properties(ION)

E_stop = 10.0
nparticles = 500

# 可选：固定随机种子，便于复现
# np.random.seed(0)


# ============================================================
# 2. 数据记录容器
# ============================================================
sample_xs = []
sample_ys = []
final_positions = []
all_vacancies = []

scatter_x = []
scatter_y = []
scatter_dE_total = []
scatter_dE_e = []
scatter_dE_n = []
scatter_theta_cm_list = []
scatter_theta_lab_list = []


# ============================================================
# 3. 2D 蒙特卡洛主循环
# ============================================================
for i in range(nparticles):
    E = E0
    X, Y = 0.0, 0.0
    theta = 0.0   # 当前实验室系传播方向角，0 表示沿 +X（深度方向）
    step = 0

    if i < 5:
        t_x, t_y = [X], [Y]

    while E > E_stop:
        # ----------------------------------------------------
        # 1) 采样自由程
        # ----------------------------------------------------
        S = -np.log(np.random.rand()**2) / Sigma

        # ----------------------------------------------------
        # 2) 电子能损
        # ----------------------------------------------------
        Se = calculate_Se(E)
        dE_e = Se * S
        actual_Ee = min(dE_e, E * 0.95)
        E_after_e = E - actual_Ee

        if E_after_e <= E_stop:
            E = E_after_e
            break

        # ----------------------------------------------------
        # 3) 单次碰撞核能量损失
        #    按“情况1”：直接认为 calculate_Sn(...) 输出 T [eV]
        # ----------------------------------------------------
        T_raw = calculate_Sn(z_p, m_p, z_t, m_t, E_after_e)

        # 单次弹性碰撞允许的最大能量传递比例
        eta_max = 4.0 * m_p * m_t / (m_p + m_t)**2
        T_max = eta_max * E_after_e

        # 物理/数值保护
        T = min(T_raw, T_max * 0.999, E_after_e * 0.95)
        T = max(T, 0.0)

        # ----------------------------------------------------
        # 4) 由 T 反解散射角
        # ----------------------------------------------------
        theta_cm = calc_scatter_theta(T, E_after_e, m_p, m_t)
        theta_lab = calc_ion_theta(theta_cm, m_p, m_t)

        # 随机左右散射
        theta += theta_lab * (1 if np.random.rand() < 0.5 else -1)

        # ----------------------------------------------------
        # 5) 更新位置
        # ----------------------------------------------------
        X += S * np.cos(theta)
        Y += S * np.sin(theta)

        # ----------------------------------------------------
        # 6) 边界检查
        # ----------------------------------------------------
        if X < 0 or abs(Y) > width / 2:
            E = E_after_e - T
            break

        # ----------------------------------------------------
        # 7) 记录轨迹点与能量分配
        # ----------------------------------------------------
        scatter_x.append(X)
        scatter_y.append(Y)
        scatter_dE_e.append(actual_Ee)
        scatter_dE_n.append(T)
        scatter_dE_total.append(actual_Ee + T)
        scatter_theta_cm_list.append(theta_cm)
        scatter_theta_lab_list.append(theta_lab)

        # ----------------------------------------------------
        # 8) 位移损伤 / 空位统计（简化）
        # ----------------------------------------------------
        if T > Ed:
            num_v = int(0.8 * T / (2 * Ed))
            if num_v > 0:
                all_vacancies.append((X, Y))

        # ----------------------------------------------------
        # 9) 更新剩余能量
        # ----------------------------------------------------
        E = E_after_e - T
        E = max(E, 0.0)

        step += 1

        if i < 5:
            t_x.append(X)
            t_y.append(Y)

    # 仅当真正停在材料内部时记录最终停留位置
    if E <= E_stop and X >= 0 and abs(Y) <= width / 2:
        final_positions.append((X, Y))

    if i < 5:
        sample_xs.append(t_x)
        sample_ys.append(t_y)


# ============================================================
# 调试输出
# ============================================================
print(f"Number of stopping points = {len(final_positions)}")
print(f"Number of recorded scatter points = {len(scatter_x)}")
print(f"Number of vacancy events = {len(all_vacancies)}")

if len(scatter_theta_cm_list) > 0:
    print(f"Mean theta_cm = {np.mean(scatter_theta_cm_list):.4f} rad")
    print(f"Mean theta_lab = {np.mean(scatter_theta_lab_list):.4f} rad")


# ============================================================
# 图 1：离子轨迹 2D 投影图
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 8))

# 1. 绘制前 5 个离子的轨迹
colors = cm.plasma(np.linspace(0, 0.8, len(sample_xs)))
for i, (t_x, t_y) in enumerate(zip(sample_xs, sample_ys)):
    ax1.plot(
        t_y, t_x,
        color=colors[i],
        alpha=0.6,
        linewidth=1.5,
        label=f"Trajectory {i+1}" if i == 0 else ""
    )

# 2. 绘制所有离子的最终停留位置
final_final_pos = np.array(final_positions, dtype=float)
if final_final_pos.size > 0:
    final_final_pos = final_final_pos.reshape(-1, 2)
    ax1.scatter(
        final_final_pos[:, 1], final_final_pos[:, 0],
        color='red', s=5, alpha=0.3, marker='o',
        label='Stopping Points'
    )
else:
    print("Warning: final_positions is empty, no stopping points to plot.")

# 3. 界面美化与标注
ax1.set_xlabel(r'Lateral Y [$\mu$m]', fontsize=12)
ax1.set_ylabel(r'Depth [$\mu$m]', fontsize=12)
ax1.set_title(
    f'2D Ion Trajectories & Stopping Range (E0 = {E0:.1f} eV)',
    fontsize=14, fontweight='bold'
)

ax1.axis('equal')
ax1.invert_yaxis()
ax1.set_xlim(-width / 2, width / 2)

# 表面与边界线
ax1.axhline(0, color='black', linewidth=2, linestyle='-')
ax1.axvline(-width / 2, color='black', linewidth=2, linestyle='-')
ax1.axvline(width / 2, color='black', linewidth=2, linestyle='-')
ax1.text(width / 2 + 0.02, 0.03, 'Surface', color='black', fontweight='bold')

ax1.legend(loc='best')
fig1.tight_layout()
plt.savefig(f'2D_Trajectories_{MAT}_{ION}_{E_name:.0f}keV.pdf', dpi=300)
plt.show()