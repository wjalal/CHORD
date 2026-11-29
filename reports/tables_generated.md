# Generated tables (test split, strict composable success)

Rebuilt by `scripts/report_tables.py` from pinned run directories. Seeded rows are mean ± std over seeds 42/43/44.

## Stage A: two-chart questions (B = 2, BM25+OCR top-20 pools)

| Method | WDI v1 (n=206) | Unemployment holdout (n=455) | OWID publisher holdout (n=756) |
|---|---:|---:|---:|
| Independent top-2 | 0.248 | 0.178 | 0.372 |
| MMR diversity | 0.267 | 0.229 | 0.394 |
| LLM listwise, Qwen2.5-VL-7B, numbers only (v1) | 0.398 | 0.365 | 0.234 |
| LLM listwise, Qwen2.5-VL-7B, reason + answer (v2) | 0.728 | 0.730 | 0.655 |
| LLM listwise, Qwen2.5-VL-32B, reason + answer (v2) | 0.927 | 0.914 | 0.886 |
| LLM listwise, phi-4 (text LLM), reason + answer (v2) | 0.956 | 0.921 | 0.906 |
| Learned pair, so400m/512 (image only) | 0.896 ± 0.027 | 0.892 ± 0.020 | 0.610 ± 0.026 |
| Learned pair, so400m/512 + OCR | 0.903 ± 0.026 | 0.886 ± 0.006 | 0.498 ± 0.019 |
| Derender-then-join, DePlot tables | 0.976 | 0.985 | 0.993 |
| Derender-then-join, Qwen2.5-VL-7B tables | 1.000 | 0.998 | 0.999 |
| Oracle compatibility (β = 1; not a ceiling) | 0.956 | 0.943 | 0.996 |

## Stage B: adaptive 2-3 chart bridge sets

| Method | v1 bridge, k = 50 (n=206): all / 2-chart / 3-chart | v2 bridge, k = 80 (n=334): all / 2-chart / 3-chart | OWID bridge, k = 40 (n=756): all / 2-chart / 3-chart |
|---|---:|---:|---:|
| Independent top-2 | 0.214 / 0.288 / 0.000 | 0.222 / 0.297 / 0.000 | 0.270 / 0.363 / 0.000 |
| Independent top-3 | 0.364 / 0.490 / 0.000 | 0.326 / 0.438 / 0.000 | 0.458 / 0.616 / 0.000 |
| LLM listwise, 7B (v1) | 0.320 / 0.431 / 0.000 | 0.299 / 0.398 / 0.012 | 0.228 / 0.306 / 0.000 |
| LLM listwise, 7B (v2) | 0.515 / 0.680 / 0.038 | 0.503 / 0.671 / 0.012 | 0.476 / 0.641 / 0.000 |
| LLM listwise, 32B (v2) | 0.709 / 0.882 / 0.208 | 0.680 / 0.876 / 0.106 | 0.649 / 0.819 / 0.160 |
| LLM listwise, phi-4 (v2) | 0.743 / 0.856 / 0.415 | 0.716 / 0.855 / 0.306 | 0.669 / 0.797 / 0.299 |
| Learned set model v3 | 0.817 ± 0.015 / 0.869 / 0.667 | — | 0.833 ± 0.009 / 0.896 / 0.653 |
| Learned set model v3 + pool negatives (top-40 pools) | 0.828 ± 0.030 / 0.869 / 0.711 | 0.821 ± 0.016 / 0.865 / 0.694 | 0.857 ± 0.013 / 0.906 / 0.715 |
| Learned set model v3 + pool negatives (top-50 pools) | 0.803 ± 0.006 / 0.861 / 0.635 | 0.835 ± 0.006 / 0.874 / 0.722 | — |
| Derender-then-join, DePlot tables | 0.825 / 0.895 / 0.623 | 0.859 / 0.920 / 0.682 | 0.851 / 0.918 / 0.655 |
| Derender-then-join, Qwen2.5-VL-7B tables | 0.922 / 0.961 / 0.811 | 0.946 / 0.976 / 0.859 | 0.894 / 0.945 / 0.747 |
| Derender-then-join, Qwen2.5-VL-32B tables | 0.922 / 0.961 / 0.811 | 0.946 / 0.976 / 0.859 | — |
| Oracle set (upper bound) | 0.942 / 0.974 / 0.849 | 0.961 / 0.984 / 0.894 | 0.931 / 0.957 / 0.856 |

## Stage B pool depth: strict success all / 3-chart (seed mean ± std / 3-chart mean)

| k | v1 bridge (n=206): top-40-trained | v1 bridge (n=206): top-50-trained | v1 bridge (n=206): oracle set | v2 bridge (n=334): top-40-trained | v2 bridge (n=334): top-50-trained | v2 bridge (n=334): oracle set |
|---:|---:|---:|---:|---:|---:|---:|
| 40 | 0.814 ± 0.030 / 0.660 | — | 0.922 / 0.774 | 0.798 ± 0.015 / 0.596 | — | 0.916 / 0.718 |
| 50 | 0.828 ± 0.030 / 0.711 | 0.803 ± 0.006 / 0.635 | 0.942 / 0.849 | 0.802 ± 0.014 / 0.616 | 0.806 ± 0.016 / 0.620 | 0.925 / 0.753 |
| 60 | 0.822 ± 0.037 / 0.698 | 0.803 ± 0.007 / 0.648 | 0.942 / 0.849 | 0.806 ± 0.018 / 0.631 | 0.813 ± 0.014 / 0.647 | 0.937 / 0.800 |
| 80 | 0.828 ± 0.044 / 0.736 | 0.809 ± 0.015 / 0.635 | 0.951 / 0.887 | 0.821 ± 0.016 / 0.694 | 0.835 ± 0.006 / 0.722 | 0.961 / 0.894 |
| 100 | 0.824 ± 0.052 / 0.736 | — | 0.951 / 0.887 | — | 0.841 ± 0.016 / 0.714 | 0.964 / 0.906 |

## Answer accuracy (table-qa, test): selection × reader

| Dataset | Reader | Top-2 | Learned set, top-40-trained | Learned set, top-50-trained | Oracle set | Gold evidence |
|---|---|---:|---:|---:|---:|---:|
| v1 bridge, k = 50 | Qwen2.5-VL-7B tables | 0.155 | 0.550 ± 0.012 | 0.540 ± 0.015 | 0.602 | 0.718 |
| v1 bridge, k = 80 | Qwen2.5-VL-7B tables | 0.155 | 0.549 ± 0.019 | 0.553 ± 0.008 | 0.607 | 0.718 |
| v1 bridge, k = 80 | DePlot | 0.141 | 0.511 ± 0.011 | 0.523 ± 0.003 | 0.578 | 0.617 |
| v1 bridge, k = 80 | Qwen2.5-VL-32B tables | 0.150 | 0.539 ± 0.022 | 0.555 ± 0.007 | 0.607 | 0.665 |
| v2 bridge, k = 80 | Qwen2.5-VL-7B tables | 0.165 | 0.599 ± 0.011 | 0.595 ± 0.017 | 0.623 | 0.728 |
| v2 bridge, k = 80 | DePlot | 0.129 | 0.498 ± 0.011 | 0.489 ± 0.012 | 0.527 | 0.620 |
| v2 bridge, k = 80 | Qwen2.5-VL-32B tables | 0.156 | 0.561 ± 0.014 | 0.559 ± 0.011 | 0.599 | 0.689 |
| OWID bridge, k = 40 | Qwen2.5-VL-7B tables | 0.200 | 0.584 ± 0.009 | — | 0.603 | 0.667 |
| OWID bridge, k = 40 | DePlot | 0.176 | 0.530 ± 0.011 | — | 0.534 | 0.575 |
