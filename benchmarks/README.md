# Benchmarks

Every number Muonet reports is generated here, from a fixed seed, with one command.

```bash
./benchmarks/reproduce.sh
# or directly:
muonet bench --checkpoint ../checkpoints/muonet.pt --out results
```

## What gets produced

- `results/dosage_curve.{json,csv}` — reconstruction quality (PSNR, SSIM, IoU, high-Z accuracy) and runtime for PoCA and the learned model, across muon counts from 128 to 8192, for each built-in scene. Add `--with-mlem` to include the MLEM reference; the committed results leave it out.
- `results/realism_ablation.{json,csv}` — the same target reconstructed as the detector degrades from `ideal` to `battery_limited`.
- `results/summary.md` — a compact markdown table, quoted directly in the top-level README.

## How to read them

- **PSNR / SSIM** compare the reconstructed volume against the ground-truth scattering density.
- **IoU / high-Z accuracy** measure the security-relevant call: did we correctly flag the dense (high-Z) voxels? This is where the learned model wins most clearly.
- **runtime** is wall-clock per reconstruction on CPU.

The normalization applied before scoring is identical for every method and is defined in [`muonet/metrics.py`](../muonet/metrics.py). It is stated in the open on purpose: an honest benchmark stands or falls on how it normalizes.

## Reproducibility notes

The committed checkpoint makes the learned results a deterministic CPU forward pass, so they reproduce exactly on a fresh clone without a GPU. The analytic simulator is seeded, so the classical baselines reproduce exactly as well. Retraining with the default seed on the same machine and PyTorch build gives the same model bit for bit. On another machine or build the same seed can give a noticeably different one; the committed checkpoint is the reference.

## Training seeds

The committed model uses the default seed, 0. To show how much of a learned score is luck, the same training was run with seeds 1 and 2. The benchmark data is identical in every column; only the trained model differs. All values are high-Z IoU.

| scene | muons | PoCA | learned, seed 0 (committed) | seed 1 | seed 2 |
|:------|------:|-----:|-----:|-----:|-----:|
| `tungsten_cube` | 128 | 0.051 | 0.349 | 0.539 | 0.437 |
| `tungsten_cube` | 256 | 0.050 | 0.337 | 0.416 | 0.408 |
| `tungsten_cube` | 512 | 0.084 | 0.528 | 0.271 | 0.557 |
| `tungsten_cube` | 1024 | 0.143 | 0.538 | 0.617 | 0.473 |
| `tungsten_cube` | 4096 | 0.318 | 0.651 | 0.517 | 0.608 |
| `tungsten_cube` | 8192 | 0.447 | 0.661 | 0.500 | 0.590 |
| `lead_sphere` | 128 | 0.033 | 0.368 | 0.244 | 0.337 |
| `lead_sphere` | 256 | 0.023 | 0.341 | 0.389 | 0.237 |
| `lead_sphere` | 512 | 0.059 | 0.596 | 0.070 | 0.444 |
| `lead_sphere` | 1024 | 0.094 | 0.578 | 0.355 | 0.682 |
| `lead_sphere` | 4096 | 0.274 | 0.691 | 0.489 | 0.622 |
| `lead_sphere` | 8192 | 0.436 | 0.721 | 0.498 | 0.647 |
| `iron_vs_tungsten` | 128 | 0.040 | 0.240 | 0.195 | 0.146 |
| `iron_vs_tungsten` | 256 | 0.039 | 0.199 | 0.064 | 0.171 |
| `iron_vs_tungsten` | 512 | 0.188 | 0.600 | 0.588 | 0.607 |
| `iron_vs_tungsten` | 1024 | 0.088 | 0.431 | 0.239 | 0.356 |
| `iron_vs_tungsten` | 4096 | 0.338 | 0.529 | 0.342 | 0.657 |
| `iron_vs_tungsten` | 8192 | 0.372 | 0.519 | 0.403 | 0.501 |
| `concealed_core` | 128 | 0.069 | 0.253 | 0.137 | 0.232 |
| `concealed_core` | 256 | 0.000 | 0.024 | 0.115 | 0.068 |
| `concealed_core` | 512 | 0.050 | 0.225 | 0.008 | 0.113 |
| `concealed_core` | 1024 | 0.038 | 0.199 | 0.198 | 0.156 |
| `concealed_core` | 4096 | 0.284 | 0.182 | 0.187 | 0.177 |
| `concealed_core` | 8192 | 0.215 | 0.177 | 0.163 | 0.199 |

Tungsten cube at 1024 muons, by detector:

| detector | PoCA | learned, seed 0 (committed) | seed 1 | seed 2 |
|:---------|-----:|-----:|-----:|-----:|
| `ideal` | 0.394 | 0.674 | 0.482 | 0.578 |
| `research` | 0.256 | 0.578 | 0.563 | 0.661 |
| `realistic_sipm` | 0.143 | 0.538 | 0.617 | 0.473 |
| `battery_limited` | 0.032 | 0.474 | 0.236 | 0.256 |

What to take from this:

- Single values often move by 0.1 to 0.3 between seeds, and once by 0.53 (`lead_sphere` at 512 muons: 0.596, 0.070, 0.444). Do not read meaning into small differences between learned numbers.
- Seed 0 is the best of the three in 15 of the 27 comparisons, so the committed numbers lean optimistic.
- The learned model beats PoCA with every seed on the tungsten cube, the lead sphere and the iron and tungsten pair, at every muon count. At 4096 muons and more the margin can be very small (`iron_vs_tungsten` at 4096: 0.342 against 0.338 with seed 1).
- On `concealed_core` PoCA beats the learned model with every seed at 4096 and 8192 muons.

To repeat it:

```bash
muonet train --seed 1 --out /tmp/seed1.pt
muonet bench --checkpoint /tmp/seed1.pt --out /tmp/seed1
```
