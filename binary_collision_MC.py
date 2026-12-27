import numpy as np
import matplotlib.pyplot as plt

# HW 5 Problem 1 (Python version)

# Use 'tab10' as a rough equivalent to MATLAB 'lines' colormap
clrs = plt.cm.tab10(np.linspace(0, 1, 10))

# Example 2
X0 = 0.0
E0 = 100e3      # eV
Ed = 25.0       # eV (unused, kept for completeness)
Estar = 56e3    # eV
K = 10.0        # sqrt(eV)/A
Delta = 2.0     # 1/micron
nparticles = 3000
pch = 0.02      # scattering probability

collision_sites = []
final_distance = np.zeros(nparticles)

# For plotting individual tracks only if you want, like MATLAB's length(pch) > 1
plot_tracks = False  # set True if you want to see each particle path

for i in range(nparticles):
    # Initialize the particle
    X = X0
    E = E0
    omega = 1.0   # om_z

    run = True
    step = 1

    # Store color for this particle (wrap around if more than 10)
    color = clrs[i % clrs.shape[0]]

    while run:
        # Travel to first scatter
        S = -np.log(np.random.rand()) / Delta  # A

        # Update position
        Xold = X
        X = Xold + omega * S

        # Escape condition
        if X < 0 and omega == -1:
            run = False

        # Update energy
        E = E - (K / 2 * S * 1e1) ** 2
        if E < Estar:
            run = False

        # Damage generation
        collision_sites.append(X)

        # Plot position (if enabled)
        if plot_tracks:
            plt.figure(1)
            plt.plot([step - 1, step], [Xold, X], '.-', linewidth=1.5, color=color)
            plt.hold = True  # no-op in modern matplotlib, kept for similarity

        # Determine new direction
        old_omega = omega
        if np.random.rand() < pch:
            omega = -old_omega
        else:
            omega = old_omega

        step += 1

    if plot_tracks:
        plt.figure(1)
        plt.plot(step - 1, X, '*', linewidth=1.5, color=color)

    # Store final distance only if X > 0 (otherwise 0, same as MATLAB)
    final_distance[i] = X if X > 0 else 0.0

# Figure 2: Ion distribution
plt.figure(2)
final_distance_nonzero = final_distance[final_distance != 0]
plt.hist(final_distance_nonzero, bins='auto', density=True)
plt.gca().tick_params(labelsize=18)
plt.xlabel('Distance ($\\mu$m)', fontsize=18)
plt.ylabel('Ion distribution', fontsize=18)
plt.gcf().set_size_inches(6, 4)

# Figure 3: Defect distribution
plt.figure(3)
collision_sites = np.array(collision_sites)
collision_sites = collision_sites[collision_sites >= 0]
plt.hist(collision_sites, bins='auto', density=True)
plt.gca().tick_params(labelsize=18)
plt.xlabel('Distance ($\\mu$m)', fontsize=18)
plt.ylabel('Defect distribution', fontsize=18)
plt.gcf().set_size_inches(6, 4)

plt.show()
