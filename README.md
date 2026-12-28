# Fast and memory-efficient non-line-of-sight imaging with Quasi-Fresnel transform

[Optica 13, 1785–1795 (2026)](https://doi.org/10.1364/OPTICA.604217)

[Code license: MIT](LICENSE) · [Citation](#citation) · [Data terms](#license)

Reconstruct a hidden object from confocal transient measurements in MATLAB or
Python. The 512 × 512 Kylin (Netsuke) example corresponds to the **Ours** column
of Supplementary Fig. S5. You can [try a synthetic point target](#synthetic-point-target)
without any external data. For the paper example, see [Kylin measurement](#kylin-measurement).

Both entry points display normalized albedo on the CPU by default.
Each solver reports one elapsed time per call, from the first
field evaluation through albedo normalization, optional filtering and optional
depth reconstruction. Loading, input checks, coordinate setup, host/device
transfers and plotting are excluded. MATLAB synchronizes the GPU at both
timing boundaries.
The entry points do not save images or create output directories.

## Quick start

Clone this repository or extract the source archive. Run the commands below
from the project root.

### Synthetic point target

Install the Python dependencies with `python -m pip install -r requirements.txt`.
Then run the following in Python to simulate a single reflector 0.20 m behind
the centre of a 0.30 m wall. Each measurement has one return, rounded to the
nearest 1 mm range bin. This example checks the solver without using a MAT
file or a graphical display.

```python
import sys
import numpy as np

sys.path.insert(0, "src")
from reconstruct import reconstruct

n = 64
x = np.linspace(-0.15, 0.15, n)
r = np.sqrt(x[:, None]**2 + x[None, :]**2 + 0.20**2)
bins = np.rint(r / 0.001).astype(int)
meas = np.zeros((n, n, 320))
i, j = np.indices(bins.shape)
meas[i, j, bins] = 1 / r**4

data = dict(meas=meas, wall_size=0.30, bin_resolution=0.002 / 3e8, is_diffuse=True)
albedo, depth = reconstruct(data, s=0.015, compute_depth=True)
peak = np.unravel_index(albedo.argmax(), albedo.shape)
print(f"Depth at the brightest pixel: {depth[peak]:.3f} m")
```

The brightest pixel should be near the centre at a depth of about 0.20 m.

### Kylin measurement

The Kylin entry points require `netsuke512.mat`, which is **not included**
in this repository. If you have an authorized copy, create a `data/` directory
in the project root and place the file at `data/netsuke512.mat`. To use your
own data, see [Custom measurements](#custom-measurements).

In MATLAB, run

```matlab
run('src/main.m')
```

The basic CPU example uses base MATLAB (tested with R2021b). For Wiener
filtering install Image Processing Toolbox. For optional GPU acceleration
use Parallel Computing Toolbox and a compatible GPU.

For Python, use an environment with NumPy, SciPy and Tkinter for display.

```sh
python -m pip install -r requirements.txt
python src/main.py
```

Tkinter comes with many Python installations. On Linux it may require
the distribution's python3-tk package. To run without a display, start
Python from the project root and use

```python
import sys
sys.path.insert(0, "src")
import main

albedo = main.main(show=False)
main.COMPUTE_DEPTH = True
main.WIENER_SIZE = 11
main.REFINE_DS = 5e-4
albedo_refined, depth = main.main(show=False)
```

## Files

- `data/netsuke512.mat` is the expected path for the Kylin measurement.
- `src/main.m` and `src/main.py` load the example and display the reconstruction.
- `src/reconstruct_from_cnlos_data.m` implements the MATLAB solver.
  `src/reconstruct_gpu.m` dispatches the same operations on a GPU.
- `src/reconstruct.py` implements the Python solver. Its kernel indices match
  the centre crop used by MATLAB's separable convolution with an even kernel.
- `interactive/` contains the optional dynamic MATLAB demo.

## Kylin settings

Edit the settings in the entry point. The MAT file contains a double array
`meas` with shape (512, 512, 512). The first two axes are wall coordinates
and the last axis is time. The solver uses the first 500 bins without resampling.

| MATLAB | Python | Basic | Refined |
|---|---|---|---|
| s | S | 0.01 | 0.01 |
| tmax | TMAX | 500 | 500 |
| wiener | WIENER_SIZE | [] | 11 |
| compute_depth | COMPUTE_DEPTH | false | True |
| refine_ds | REFINE_DS | [] | 0.0005 |

Set `use_gpu = true` in MATLAB to request GPU execution. To reproduce only
the refined albedo, set the Wiener window and leave depth disabled.
Use `[]` in MATLAB or `None` in Python to disable an optional filter or increment.
The Wiener window is a square with the specified side length in pixels.

The wall width is 0.6 m. Each time bin spans 0.002 m of round-trip travel,
so the bin duration is 0.002 / 3e8 seconds and the one-way range step is
0.001 m. The example uses diffuse compensation (power 4).

## Custom measurements

Replace the file path and geometry in the entry point. Supply a conventional
MAT file (e.g. MATLAB -v7 for SciPy) with a real floating-point
`meas` array of size N × N × Nt. Align time zero before reconstruction.
Choose a positive integer bin count up to Nt. To use all bins, set the count
to Nt. Use the physical scan width in metres and bin duration in seconds.
The data structure or Python dictionary must include `meas`, `wall_size`,
`bin_resolution` and `is_diffuse`. Set the last field to false for
retroreflective compensation (power 2).

In MATLAB after running the CPU example, try

```matlab
addpath('src')
albedo = reconstruct_from_cnlos_data(data, 0.01);
[albedo_refined, depth] = reconstruct_from_cnlos_data(data, 0.01, 11, 5e-4);
```

The equivalent Python calls with a prepared dictionary are

```python
from reconstruct import reconstruct
albedo = reconstruct(data, s=0.01)
albedo_refined, depth = reconstruct(data, s=0.01, wiener_size=11,
                                    refine_ds=5e-4, compute_depth=True)
```

Omit s to use the automatic scale estimate. Reproduce published settings by
passing s explicitly. Depth is in metres. The initial estimate uses a
finite difference of 1e-7 in s. A positive refinement increment uses a
second scale s + refine_ds. Filtering only affects albedo. Nonfinite depth
estimates are set to zero. Background depth can be unreliable.

## Other paper settings

Other measurements must be supplied separately. The table combines paper
settings, experiment scripts and author corrections. A question mark means
the value was not confirmed. A dash means the operation is disabled or
irrelevant. For comparisons the window column gives the refined setting.

| Figure | Scene | s | First bins | Wiener side |
|---|---|---|---|---|
| 2, S5 | Kylin 128 / 256 / 512 / 1024 (128 only in S5) | 0.01496 / 0.01058 / 0.01 / 0.01 | 500 | Fig. 2 off, S5 refined 3 / 8 / 11 / 15 |
| 4 | Zaragoza USAF | 0.025 | 512 | – |
| 4 | Bunny, Chinese dragon, Serapis bust | 0.02 | 512 | – |
| 5 | Stanford resolution chart / statue | 0.05 | 250 / 300 | – |
| 5 | Stanford Dragon / Teaser | 0.06 / 0.10 | 350 / 450 | – |
| 6 | Aligned dynamic frames | 0.15 | 600 | – |
| 7 | Chart 64 / 128 / 256 / 512 | 0.07 / 0.05 / 0.05 / 0.05 | 250 | - |
| 8 | Statue 10 / 30 / 60 / 180 min | 0.06 / 0.06 / 0.06 / 0.05 | 300 | - |
| 9 | NLOS letters after confocal conversion | 0.047 | 512 | – |
| 10 | Chart before and after denoising | 0.05 | 250 | 15 |
| 11 | USAF depth | 0.025 → 0.026 | 512 | – |
| S3 | Bunny depth | 0.02 → 0.0205 → 0.025 | 512 | – |
| S4 | Floor scenes | 0.02 | all | 5 |
| S6 | Bike / Outdoor | 0.07 / 0.08 | 350 | 19 / 11 |
| S7–S8 | USAF sensitivity | 0.0175 to 0.0325, 81 points | 512 | – |
| S9–S13 | Noisy USAF | 0.025 | 350 | 5 |
| S14–S16 | Confocal conversion comparison | 0.025 for S16 | 1024 | – |

S8, S12, S13 and S16 use a depth increment of 0.001. S3 uses two successive
refinements and requires extending the single-step example. Non-confocal
measurements require conversion before calling the solver.

## Optional dynamic demo

Place unaligned `meas_32.mat` (variable `meas`, frames × 32 × 32 × time)
and `tof_32.mat` (variable `tofgrid`, 32 × 32 offsets in ps) in `data/`.
Run `run('interactive/reconstruct_interactive.m')`. Close the figure to stop.
This separate demo applies time offsets and a 3.12 m range gate to unaligned
data. The aligned Fig. 6 setting of 600 bins is a different input convention.

## Citation

If you use this implementation in your research, please cite the paper below.

```bibtex
@article{Wei2026QuasiFresnel,
  author = {Yijun Wei and Jianyu Wang and Leping Xiao and Zuoqiang Shi and Xing Fu and Lingyun Qiu},
  title = {Fast and memory-efficient non-line-of-sight imaging with {Quasi-Fresnel} transform},
  journal = {Optica},
  year = {2026},
  volume = {13},
  number = {9},
  pages = {1785--1795},
  doi = {10.1364/OPTICA.604217}
}
```

## License

The source code and accompanying documentation are released under the
[MIT License](LICENSE). Keep the copyright and permission notices when
redistributing copies or substantial portions of the software.

The MIT License excludes the measurement file `data/netsuke512.mat`.
This repository specifies no separate license for that file. Please check
permissions with the data rights holder before redistributing it.
The paper and third-party datasets retain their respective terms.
