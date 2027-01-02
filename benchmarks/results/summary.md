# Muonet benchmark results

## Dosage curve (tungsten_cube, realistic_sipm detector)

| muons | method | PSNR (dB) | SSIM | IoU | high-Z acc |
|------:|:-------|----------:|-----:|----:|-----------:|
| 128 | poca | 14.37 | 0.611 | 0.051 | 0.960 |
| 128 | learned | 13.77 | 0.021 | 0.349 | 0.970 |
| 256 | poca | 14.40 | 0.508 | 0.050 | 0.962 |
| 256 | learned | 14.60 | 0.023 | 0.337 | 0.971 |
| 512 | poca | 14.70 | 0.384 | 0.084 | 0.962 |
| 512 | learned | 16.17 | 0.040 | 0.528 | 0.980 |
| 1024 | poca | 15.02 | 0.250 | 0.143 | 0.965 |
| 1024 | learned | 15.94 | 0.037 | 0.538 | 0.980 |
| 4096 | poca | 17.30 | 0.226 | 0.318 | 0.976 |
| 4096 | learned | 17.04 | 0.049 | 0.651 | 0.985 |
| 8192 | poca | 19.02 | 0.286 | 0.447 | 0.982 |
| 8192 | learned | 17.14 | 0.049 | 0.661 | 0.986 |

## Realism ablation (tungsten_cube, 1024 muons)

| detector | method | PSNR (dB) | SSIM | IoU |
|:---------|:-------|----------:|-----:|----:|
| ideal | poca | 18.77 | 0.903 | 0.394 |
| ideal | learned | 17.22 | 0.049 | 0.674 |
| research | poca | 16.49 | 0.398 | 0.256 |
| research | learned | 16.92 | 0.045 | 0.578 |
| realistic_sipm | poca | 15.02 | 0.250 | 0.143 |
| realistic_sipm | learned | 15.94 | 0.037 | 0.538 |
| battery_limited | poca | 13.98 | 0.193 | 0.032 |
| battery_limited | learned | 13.29 | 0.023 | 0.474 |
