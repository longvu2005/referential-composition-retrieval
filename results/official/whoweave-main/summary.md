# WhoWeave results

Mean ± sample Std across fit seeds (ddof=1; count stated). All values are percentage points.
Paired Δ = ablation − main; AP is averaged over seeds before album bootstrap (95% CI, 8000 draws, seed 94).

| Configuration | Split | Row | n / seed | Full-mAP | Macro Full-mAP | Individual Full-mAP | Group Full-mAP | Dual Full-mAP | Relational Full-mAP | ID-filtered Full-mAP | ID-R@1 | ID-mAP | ID-R@5 | ID-R@10 | Full-R@1 | Full-R@5 | Full-R@10 | CandidateRecall@K | success@K | ID-negative subset Full-mAP | ID-negative subset n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WhoWeave | VAL | fit_seed_summary | 3 | 71.071 ± 0.154 | 65.283 ± 0.212 | 74.253 ± 0.158 | 62.632 ± 1.264 | 62.149 ± 1.102 | 62.100 ± 0.380 | 79.925 ± 0.262 | 86.029 ± 0.417 | 33.786 ± 0.720 | 96.109 ± 0.389 | 97.851 ± 0.170 | 69.020 ± 0.306 | 88.234 ± 0.432 | 92.829 ± 0.242 | 98.103 ± 0.034 | 99.389 ± 0.000 | 71.107 ± 0.166 | 1794.000 ± 0.000 |
| WhoWeave | VAL | fit_seed | 0 | 71.248 | 65.503 | 74.405 | 62.972 | 62.314 | 62.322 | 79.937 | 86.437 | 33.145 | 96.109 | 97.888 | 69.372 | 88.105 | 92.551 | 98.132 | 99.389 | 71.295 | 1794.000 |
| WhoWeave | VAL | fit_seed | 7 | 70.992 | 65.079 | 74.263 | 61.232 | 63.160 | 61.661 | 80.180 | 85.603 | 33.648 | 95.720 | 97.665 | 68.816 | 88.716 | 92.996 | 98.066 | 99.389 | 71.043 | 1794.000 |
| WhoWeave | VAL | fit_seed | 21 | 70.972 | 65.268 | 74.090 | 63.691 | 60.973 | 62.317 | 79.657 | 86.048 | 34.565 | 96.498 | 97.999 | 68.872 | 87.882 | 92.941 | 98.110 | 99.389 | 70.982 | 1794.000 |
| Initial retrieval | VAL | initial_reference_seed | 0 | 59.117 | 48.868 | 64.702 | 48.183 | 40.792 | 41.795 | 77.303 | 69.928 | — | — | — | 56.420 | — | — | 98.132 | 99.389 | 59.136 | 1794.000 |
| Initial retrieval | VAL | initial_reference_seed | 7 | 59.080 | 48.683 | 64.743 | 48.025 | 40.186 | 41.777 | 77.410 | 69.705 | — | — | — | 56.309 | — | — | 98.066 | 99.389 | 59.099 | 1794.000 |
| Initial retrieval | VAL | initial_reference_seed | 21 | 58.830 | 48.455 | 64.488 | 47.250 | 40.331 | 41.749 | 77.280 | 69.761 | — | — | — | 56.198 | — | — | 98.110 | 99.389 | 58.848 | 1794.000 |
| Initial retrieval | VAL | initial_reference | 3 | 59.009 ± 0.156 | 48.669 ± 0.207 | 64.645 ± 0.137 | 47.820 ± 0.500 | 40.436 ± 0.317 | 41.774 ± 0.023 | 77.331 ± 0.069 | 69.798 ± 0.116 | — | — | — | 56.309 ± 0.111 | — | — | 98.103 ± 0.034 | 99.389 ± 0.000 | 59.028 ± 0.156 | 1794.000 ± 0.000 |
| WhoWeave − condition reassignment | VAL | binding_diagnostic | — | 3.543 [2.714, 4.665] | 2.633 [1.917, 4.876] | 4.085 [2.878, 5.641] | 0.073 [-1.819, 3.270] | 4.870 [2.724, 9.416] | 1.504 [-0.229, 5.242] | — | — | — | — | — | — | — | — | — | — | — | — |

WhoWeave − condition reassignment (val): 80 album components; Macro valid draws 8000/8000, excluded 0.0000%. conditional on fitted seeds; cluster CI is not training-seed variability; few clusters or many invalid draws limit inference

| WhoWeave − Singleton membership swap | VAL | binding_diagnostic | — | 0.151 [0.011, 0.318] | 0.455 [0.034, 0.801] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.859 [-0.012, 3.322] | -0.037 [-0.725, 0.606] | — | — | — | — | — | — | — | — | — | — | — | — |

WhoWeave − Singleton membership swap (val): 80 album components; Macro valid draws 8000/8000, excluded 0.0000%. conditional on fitted seeds; cluster CI is not training-seed variability; few clusters or many invalid draws limit inference

| WhoWeave | TEST | fit_seed_summary | 3 | 76.186 ± 0.393 | 72.508 ± 0.496 | 81.027 ± 0.441 | 69.541 ± 0.617 | 67.746 ± 0.591 | 71.717 ± 0.951 | 85.847 ± 0.467 | 86.028 ± 0.535 | 27.868 ± 0.848 | 97.009 ± 0.375 | 98.642 ± 0.254 | 73.703 ± 1.001 | 91.287 ± 0.173 | 95.174 ± 0.050 | 98.448 ± 0.040 | 99.292 ± 0.025 | 76.175 ± 0.392 | 2295.000 ± 0.000 |
| WhoWeave | TEST | fit_seed | 0 | 76.635 | 73.050 | 81.345 | 69.841 | 68.198 | 72.815 | 86.271 | 86.476 | 27.059 | 96.576 | 98.353 | 74.859 | 91.287 | 95.145 | 98.434 | 99.306 | 76.619 | 2295.000 |
| WhoWeave | TEST | fit_seed | 7 | 76.021 | 72.076 | 81.213 | 68.831 | 67.077 | 71.184 | 85.922 | 85.436 | 27.794 | 97.226 | 98.830 | 73.125 | 91.461 | 95.145 | 98.418 | 99.263 | 76.029 | 2295.000 |
| WhoWeave | TEST | fit_seed | 21 | 75.903 | 72.397 | 80.524 | 69.950 | 67.963 | 71.152 | 85.347 | 86.173 | 28.750 | 97.226 | 98.743 | 73.125 | 91.114 | 95.232 | 98.494 | 99.306 | 75.876 | 2295.000 |
| Initial retrieval | TEST | initial_reference_seed | 0 | 63.849 | 57.859 | 71.690 | 57.959 | 45.804 | 55.984 | 84.529 | 69.267 | — | — | — | 60.728 | — | — | 98.434 | 99.306 | 63.915 | 2295.000 |
| Initial retrieval | TEST | initial_reference_seed | 7 | 63.845 | 57.936 | 71.575 | 58.292 | 45.700 | 56.177 | 84.533 | 69.614 | — | — | — | 61.032 | — | — | 98.418 | 99.263 | 63.915 | 2295.000 |
| Initial retrieval | TEST | initial_reference_seed | 21 | 63.544 | 57.618 | 71.313 | 57.680 | 46.213 | 55.267 | 84.464 | 68.834 | — | — | — | 60.251 | — | — | 98.494 | 99.306 | 63.610 | 2295.000 |
| Initial retrieval | TEST | initial_reference | 3 | 63.746 ± 0.175 | 57.804 ± 0.166 | 71.526 ± 0.193 | 57.977 ± 0.306 | 45.906 ± 0.272 | 55.809 ± 0.479 | 84.509 ± 0.039 | 69.239 ± 0.391 | — | — | — | 60.670 ± 0.393 | — | — | 98.448 ± 0.040 | 99.292 ± 0.025 | 63.813 ± 0.176 | 2295.000 ± 0.000 |
| WhoWeave − condition reassignment | TEST | binding_diagnostic | — | 3.481 [2.917, 4.128] | 3.278 [2.504, 4.184] | 3.771 [3.087, 4.555] | 2.822 [1.377, 4.738] | 4.155 [2.114, 6.403] | 2.363 [1.037, 3.482] | — | — | — | — | — | — | — | — | — | — | — | — |

WhoWeave − condition reassignment (test): 107 album components; Macro valid draws 8000/8000, excluded 0.0000%. conditional on fitted seeds; cluster CI is not training-seed variability; few clusters or many invalid draws limit inference

| WhoWeave − Singleton membership swap | TEST | binding_diagnostic | — | 0.266 [0.172, 0.376] | 0.474 [0.324, 0.722] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.444 [0.726, 2.585] | 0.453 [-0.070, 0.894] | — | — | — | — | — | — | — | — | — | — | — | — |

WhoWeave − Singleton membership swap (test): 107 album components; Macro valid draws 8000/8000, excluded 0.0000%. conditional on fitted seeds; cluster CI is not training-seed variability; few clusters or many invalid draws limit inference

