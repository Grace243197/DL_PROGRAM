| model | corruption | window Macro-F1 | Δ vs clean | alert recall |
|---|---|---:|---:|---:|
| frame | eye_occlusion_rand | 0.2367 ± 0.0203 | 0.0111 ± 0.0100 | 0.0783 ± 0.0126 |
| frame | mouth_occlusion_rand | 0.2690 ± 0.0124 | 0.0434 ± 0.0074 | 0.3267 ± 0.0458 |
| frame | noise_block | 0.2659 ± 0.0149 | 0.0403 ± 0.0046 | 0.2775 ± 0.0306 |
| frame_prior | eye_occlusion_rand | 0.2640 ± 0.0216 | 0.0020 ± 0.0132 | 0.2278 ± 0.0415 |
| frame_prior | mouth_occlusion_rand | 0.2767 ± 0.0097 | 0.0146 ± 0.0059 | 0.4628 ± 0.0602 |
| frame_prior | noise_block | 0.2778 ± 0.0215 | 0.0158 ± 0.0125 | 0.3676 ± 0.0355 |
| gru | eye_occlusion_rand | 0.2171 ± 0.0382 | -0.0263 ± 0.0788 | 0.1498 ± 0.1660 |
| gru | mouth_occlusion_rand | 0.2690 ± 0.0206 | 0.0256 ± 0.0572 | 0.4046 ± 0.1426 |
| gru | noise_block | 0.2791 ± 0.0076 | 0.0357 ± 0.0484 | 0.3955 ± 0.1025 |
| gru_prior | eye_occlusion_rand | 0.2315 ± 0.0235 | -0.0189 ± 0.0300 | 0.0889 ± 0.0449 |
| gru_prior | mouth_occlusion_rand | 0.2650 ± 0.0266 | 0.0146 ± 0.0332 | 0.2699 ± 0.1188 |
| gru_prior | noise_block | 0.2886 ± 0.0178 | 0.0382 ± 0.0243 | 0.3382 ± 0.1108 |
