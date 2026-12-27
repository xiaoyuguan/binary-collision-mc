# binary-collision-mc

Simplified Monte Carlo simulation of ion transport and damage in semiconductors, set up by default for alpha particles in Ga2O3.

> **Status: work in progress.** The results are not yet validated against SRIM/TRIM or experiment. See [Known limitations](#known-limitations) before using any numbers.

## What it does

Each ion travels a randomly sampled free path, loses energy to electrons, then loses energy to nuclei, until its energy drops below 10 eV or it leaves the material. The scripts record where ions stop, where vacancies form, and where energy is deposited.

| Version | Script | Default case | Geometry |
|---|---|---|---|
| 1D | `1d/bMC_1D_0328.py` | 100 keV alpha in Ga2O3, 500 ions | Depth only; the ion moves forward or backward |
| 2D | `2d/bMC_2D_0330.py` | 1000 keV alpha in Ga2O3, 500 ions | Depth and lateral position, in a 0.6 µm wide target |

## Requirements

- Python 3
- NumPy
- Matplotlib

```bash
pip install numpy matplotlib
```

Tested with Python 3.13, NumPy 2.5 and Matplotlib 3.11.

## Quick start

```bash
git clone https://github.com/xiaoyuguan/binary-collision-mc
cd binary-collision-mc

cd 1d
python bMC_1D_0328.py

cd ../2d
python bMC_2D_0330.py
```

Each script takes a few seconds and saves PDF figures in the folder you run it from.

**1D output**

- `bMC_Ga2O3_alpha_100.0keV.pdf`: sample trajectories, stopping positions, vacancies and e-h pairs, and energy loss against depth
- `SeSn_Proportion_Ga2O3_alpha100.0keV.pdf`: electronic and nuclear shares of energy loss against depth

**2D output**

- `2D_Trajectories_Ga2O3_alpha_1000.0keV.pdf`: sample trajectories and stopping points
- `2D_Mapping_Ga2O3_alpha_1000.0keV.pdf`: maps of stopped ions, vacancy events and e-h pair events
- `1D_Profile_Ga2O3_alpha_1000.0keV.pdf`: depth profiles of vacancies and stopped ions

## Changing the simulation

Edit the parameter block near the top of each script:

| Variable | Meaning | Options |
|---|---|---|
| `E0` | Initial energy in eV | e.g. `100 * 1e3` for 100 keV |
| `MAT` | Target material | `Si`, `GaAs`, `SiC`, `GaN`, `NiO`, `Ga2O3` |
| `ION` | Ion | `H`, `alpha`, `carbon`, `iron` |
| `nparticles` | Number of ions | e.g. `500` |
| `width` | Target width in µm (2D only) | e.g. `0.6` |

No random seed is set, so results vary slightly between runs. For repeatable results, add `np.random.seed(0)` after the imports.

## Known limitations

- **The 1D version does not conserve energy.** The nuclear energy transfer per collision is not capped, so the deposited nuclear energy and vacancy counts can far exceed the physical limit.
- **Nuclear energy transfer uses an empirical scale factor.** It is based on the ZBL universal stopping formula, but it is not sampled from individual binary collisions.
- **Electronic stopping is the same for every ion and material.** Its coefficients are fixed.
- **2D scattering angles are random.** They are not calculated from the energy transferred in the collision.
- **2D maps count events.** They do not show the number of vacancies or e-h pairs created per event.

## License

MIT. See [LICENSE](LICENSE).
