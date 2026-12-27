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
# 近似返回单位: eV/μm
# ============================================================
def calculate_Se(E_eV):
    E_keV = np.maximum(E_eV / 1000.0, 1e-3)

    Se_low = 5 * np.sqrt(E_keV)
    Se_high = (0.6e6 / E_keV) * np.log(1.0 + 0.02 * E_keV)

    Se_total = 1.0 / (1.0 / Se_low + 1.0 / Se_high)

    return Se_total * 10000.0


# ============================================================
# 核阻止本领 Sn(E)
# 近似返回单位: eV/μm
# ============================================================
def calculate_Sn(z1, m1, z2, m2, energy_ev):
    # Bohr screening radius, Å
    a = 0.8854 * 0.529 / (z1**0.23 + z2**0.23)

    # Reduced energy
    epsilon = (a * m2 * energy_ev) / (z1 * z2 * 14.4 * (m1 + m2))

    if epsilon <= 30:
        sn_epsilon = (
            0.5 * np.log(1 + 1.1383 * epsilon)
            / (epsilon + 0.01321 * epsilon**0.21226 + 0.19593 * epsilon**0.5)
        )
    else:
        sn_epsilon = np.log(epsilon) / (2 * epsilon)

    prefactor = (np.pi * a * z1 * z2 * 14.4 * m1) / (m1 + m2)
    sn_physical = prefactor * sn_epsilon

    scale_factor = 50
    return sn_physical * 10000.0 * scale_factor


# ============================================================
# 由能量传递反解质心系散射角
#
# 公式来自你的思路：
# ΔE / E = [2 m1 m2 / (m1 + m2)^2] * (1 - cos(theta_cm))
#
# => cos(theta_cm) = 1 - (ΔE/E) * (m1+m2)^2 / (2 m1 m2)
# ============================================================
def solve_theta_cm_from_energy_transfer(dE_transfer, E_incident, m1, m2):
    if E_incident <= 0:
        return 0.0, 1.0

    # 最大能量传递比例
    eta_max = 4.0 * m1 * m2 / (m1 + m2)**2

    # 防止超过二体弹性碰撞允许范围
    eta = dE_transfer / E_incident
    eta = np.clip(eta, 0.0, eta_max)

    cos_theta_cm = 1.0 - eta * (m1 + m2)**2 / (2.0 * m1 * m2)
    cos_theta_cm = np.clip(cos_theta_cm, -1.0, 1.0)

    theta_cm = np.arccos(cos_theta_cm)
    return theta_cm, cos_theta_cm


# ============================================================
# 质心系角度 -> 实验室系角度
#
# 对入射粒子：
# tan(theta_lab) = sin(theta_cm) / (cos(theta_cm) + m1/m2)
# ============================================================
def cm_to_lab_angle(theta_cm, m1, m2):
    numerator = np.sin(theta_cm)
    denominator = np.cos(theta_cm) + (m1 / m2)
    theta_lab = np.arctan2(numerator, denominator)
    return theta_lab


# ============================================================
# 1. 参数设置
# ============================================================
width = 0.6             # 横向宽度 [μm]
E0 = 100 * 1e3          # 初始能量 [eV]
MAT = "Ga2O3"
ION = "iron"
E_name = E0 / 1e3

Ed, Eg, Sigma, K_se, gamma, z_t, m_t = material_properties(MAT)
z_p, m_p = ion_properties(ION)

E_stop = 10.0
nparticles = 500

# 为了结果可复现，可取消下一行注释
# np.random.seed(0)


# ============================================================
# 2. 数据记录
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
scatter_theta_cm = []
scatter_theta_lab = []


# ============================================================
# 3. 2D 蒙特卡洛主循环
# ============================================================
for i in range(nparticles):
    E = E0
    X, Y = 0.0, 0.0

    # 当前粒子在实验室系中的传播方向角
    # 约定 phi = 0 表示沿 +X（深度方向）前进
    phi = 0.0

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
        dE_e = min(dE_e, E * 0.95)
        E_after_e = E - dE_e

        if E_after_e <= E_stop:
            E = E_after_e
            break

        # ----------------------------------------------------
        # 3) 核能损
        #    把 dE_n = Sn * S 当作等效碰撞传递能量 ΔE
        # ----------------------------------------------------
        Sn = calculate_Sn(z_p, m_p, z_t, m_t, E_after_e)
        dE_n_raw = Sn

        # 二体弹性碰撞的最大可传递能量
        eta_max = 4.0 * m_p * m_t / (m_p + m_t)**2
        dE_n_max = eta_max * E_after_e

        # 物理限幅，避免反解 theta 时超范围
        dE_n = min(dE_n_raw, dE_n_max * 0.999, E_after_e * 0.95)

        # ----------------------------------------------------
        # 4) 用你的思路：由 ΔE 反解 theta_cm
        # ----------------------------------------------------
        theta_cm, cos_theta_cm = solve_theta_cm_from_energy_transfer(
            dE_transfer=dE_n,
            E_incident=E_after_e,
            m1=m_p,
            m2=m_t
        )

        # ----------------------------------------------------
        # 5) 转成实验室系散射角 theta_lab
        # ----------------------------------------------------
        theta_lab = cm_to_lab_angle(theta_cm, m_p, m_t)

        # 左右随机散射
        sign = 1.0 if np.random.rand() < 0.5 else -1.0

        # 更新当前飞行方向
        phi += sign * theta_lab

        # ----------------------------------------------------
        # 6) 更新位置
        # ----------------------------------------------------
        X += S * np.cos(phi)
        Y += S * np.sin(phi)

        # ----------------------------------------------------
        # 7) 边界判断
        # ----------------------------------------------------
        if X < 0 or abs(Y) > width / 2:
            E = E_after_e - dE_n
            break

        # ----------------------------------------------------
        # 8) 记录
        # ----------------------------------------------------
        scatter_x.append(X)
        scatter_y.append(Y)
        scatter_dE_e.append(dE_e)
        scatter_dE_n.append(dE_n)
        scatter_dE_total.append(dE_e + dE_n)
        scatter_theta_cm.append(theta_cm)
        scatter_theta_lab.append(theta_lab)

        # 位移损伤记录（简化）
        if dE_n > Ed:
            num_v = int(0.8 * dE_n / (2 * Ed))
            if num_v > 0:
                all_vacancies.append((X, Y))

        # 更新总能量
        E = E_after_e - dE_n
        E = max(E, 0.0)
        print(f"Particle {i+1}, Step {len(scatter_x)}: E={E:.2f} eV, dE_e={dE_e:.2f} eV, dE_n={dE_n:.2f} eV, X={X:.2f} μm, Y={Y:.2f} μm")

        if i < 5:
            t_x.append(X)
            t_y.append(Y)

    # 仅当粒子最终停在材料内部时记录 stopping point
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

if len(scatter_theta_cm) > 0:
    print(f"Mean theta_cm = {np.mean(scatter_theta_cm):.4f} rad")
    print(f"Mean theta_lab = {np.mean(scatter_theta_lab):.4f} rad")


# ============================================================
# 图 1：离子轨迹 2D 投影图
# ============================================================
fig1, ax1 = plt.subplots(figsize=(10, 8))

colors = cm.plasma(np.linspace(0, 0.8, len(sample_xs)))
for i, (t_x, t_y) in enumerate(zip(sample_xs, sample_ys)):
    ax1.plot(
        t_y, t_x,
        color=colors[i],
        alpha=0.7,
        linewidth=1.5,
        label=f"Trajectory {i+1}" if i == 0 else ""
    )

final_final_pos = np.array(final_positions, dtype=float)
if final_final_pos.size > 0:
    final_final_pos = final_final_pos.reshape(-1, 2)
    ax1.scatter(
        final_final_pos[:, 1], final_final_pos[:, 0],
        color='red', s=6, alpha=0.35, marker='o',
        label='Stopping Points'
    )
else:
    print("Warning: final_positions is empty, no stopping points to plot.")

ax1.set_xlabel(r'Lateral Y [$\mu$m]', fontsize=12)
ax1.set_ylabel(r'Depth [$\mu$m]', fontsize=12)
ax1.set_title(
    f'2D Ion Trajectories & Stopping Range (E0 = {E0:.1f} eV)',
    fontsize=14, fontweight='bold'
)

ax1.axis('equal')
ax1.invert_yaxis()
ax1.set_xlim(-width / 2, width / 2)

ax1.axhline(0, color='black', linewidth=2, linestyle='-')
ax1.axvline(-width / 2, color='black', linewidth=2, linestyle='-')
ax1.axvline(width / 2, color='black', linewidth=2, linestyle='-')
ax1.text(width / 2 + 0.02, 0.03, 'Surface', color='black', fontweight='bold')

ax1.legend(loc='best')
fig1.tight_layout()
plt.savefig(f'2D_Trajectories_theta_from_energy_{MAT}_{ION}_{E_name:.0f}keV.pdf', dpi=300)
plt.show()