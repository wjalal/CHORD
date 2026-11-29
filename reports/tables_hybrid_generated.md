| Section | Join | Join alone | No joinable set | Learned | Learned alone | Hybrid (seed range) |
|---|---|---:|---:|---|---:|---|
| Clean v1 bridge (B, k = 50) | rule join, 7B tables | 0.922 | 16 / 206 | pool-negative set | 0.828 | **0.942** (0.942–0.942) |
| Clean v2 bridge (B, k = 80) | rule join, 7B tables | 0.946 | 18 / 334 | pool-negative set | 0.835 | **0.961** (0.961–0.961) |
| Clean OWID bridge (B, k = 40) | rule join, 7B tables | 0.894 | 87 / 756 | pool-negative set | 0.857 | **0.924** (0.914–0.931) |
| T4a Stage A (k = 20) | frozen rule join | 0.632 | 175 / 440 | image-only pair, zero-shot | 0.925 | **0.957** (0.948–0.966) |
| T4a Stage A (k = 20) | frozen rule join | 0.632 | 175 / 440 | image-only pair, N = 2 | 0.944 | **0.960** (0.955–0.968) |
| T4a Stage A (k = 20) | frozen rule join | 0.632 | 175 / 440 | image-only pair, N = 5 | 0.946 | **0.965** (0.952–0.973) |
| T4a Stage A (k = 20) | frozen rule join | 0.632 | 175 / 440 | image-only pair, N = 10 | 0.968 | **0.978** (0.975–0.982) |
| T4a Stage A (k = 20) | frozen parsed join | 0.373 | 8 / 440 | image-only pair, zero-shot | 0.925 | **0.386** (0.386–0.386) |
| T4a Stage A (k = 20) | frozen parsed join | 0.373 | 8 / 440 | image-only pair, N = 2 | 0.944 | **0.386** (0.386–0.386) |
| T4a Stage A (k = 20) | frozen parsed join | 0.373 | 8 / 440 | image-only pair, N = 5 | 0.946 | **0.386** (0.386–0.386) |
| T4a Stage A (k = 20) | frozen parsed join | 0.373 | 8 / 440 | image-only pair, N = 10 | 0.968 | **0.386** (0.386–0.386) |
| T4a Stage A (k = 20) | VLM-schema join | 0.784 | 101 / 440 | image-only pair, zero-shot | 0.925 | **0.961** (0.952–0.970) |
| T4a Stage A (k = 20) | VLM-schema join | 0.784 | 101 / 440 | image-only pair, N = 2 | 0.944 | **0.971** (0.968–0.975) |
| T4a Stage A (k = 20) | VLM-schema join | 0.784 | 101 / 440 | image-only pair, N = 5 | 0.946 | **0.973** (0.968–0.975) |
| T4a Stage A (k = 20) | VLM-schema join | 0.784 | 101 / 440 | image-only pair, N = 10 | 0.968 | **0.980** (0.977–0.982) |
| T4a Stage B (k = 40) | frozen rule join | 0.641 | 167 / 440 | image-only set, zero-shot | 0.352 | **0.722** (0.668–0.750) |
| T4a Stage B (k = 40) | frozen rule join | 0.641 | 167 / 440 | pool-negative set, zero-shot | 0.243 | **0.743** (0.677–0.873) |
| T4a Stage B (k = 40) | frozen rule join | 0.641 | 167 / 440 | pool-negative set, N = 2 | 0.471 | **0.940** (0.925–0.961) |
| T4a Stage B (k = 40) | frozen rule join | 0.641 | 167 / 440 | pool-negative set, N = 5 | 0.839 | **0.944** (0.895–0.982) |
| T4a Stage B (k = 40) | frozen rule join | 0.641 | 167 / 440 | pool-negative set, N = 10 | 0.915 | **0.967** (0.966–0.970) |
| T4a Stage B (k = 40) | frozen parsed join | 0.327 | 6 / 440 | image-only set, zero-shot | 0.352 | **0.328** (0.327–0.330) |
| T4a Stage B (k = 40) | frozen parsed join | 0.327 | 6 / 440 | pool-negative set, zero-shot | 0.243 | **0.327** (0.327–0.327) |
| T4a Stage B (k = 40) | frozen parsed join | 0.327 | 6 / 440 | pool-negative set, N = 2 | 0.471 | **0.327** (0.327–0.327) |
| T4a Stage B (k = 40) | frozen parsed join | 0.327 | 6 / 440 | pool-negative set, N = 5 | 0.839 | **0.327** (0.327–0.327) |
| T4a Stage B (k = 40) | frozen parsed join | 0.327 | 6 / 440 | pool-negative set, N = 10 | 0.915 | **0.327** (0.327–0.327) |
| T4a Stage B (k = 40) | VLM-schema join | 0.798 | 92 / 440 | image-only set, zero-shot | 0.352 | **0.841** (0.798–0.873) |
| T4a Stage B (k = 40) | VLM-schema join | 0.798 | 92 / 440 | pool-negative set, zero-shot | 0.243 | **0.864** (0.820–0.950) |
| T4a Stage B (k = 40) | VLM-schema join | 0.798 | 92 / 440 | pool-negative set, N = 2 | 0.471 | **0.975** (0.975–0.975) |
| T4a Stage B (k = 40) | VLM-schema join | 0.798 | 92 / 440 | pool-negative set, N = 5 | 0.839 | **0.976** (0.970–0.982) |
| T4a Stage B (k = 40) | VLM-schema join | 0.798 | 92 / 440 | pool-negative set, N = 10 | 0.915 | **0.977** (0.973–0.984) |

| Section | Rule join | VLM join | Rule abstains / then VLM abstains | Learned | Learned alone | Rule + learned | VLM + learned | Cascade (seed range) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Clean WDI v1 A (k = 20) | 1.000 | 0.913 | 0 / 0 of 206 | pair + OCR | 0.903 | 1.000 | 0.913 | **1.000** (1.000–1.000) |
| Clean WDI v1 A (k = 20) | 1.000 | 0.913 | 0 / 0 of 206 | image-only pair | 0.896 | 1.000 | 0.913 | **1.000** (1.000–1.000) |
| Clean v1 bridge (B, k = 50) | 0.922 | 0.718 | 16 / 11 of 206 | pool-negative set | 0.828 | 0.942 | 0.718 | **0.922** (0.922–0.922) |
| Clean OWID bridge (B, k = 40) | 0.894 | 0.812 | 87 / 34 of 756 | pool-negative set | 0.857 | 0.924 | 0.816 | **0.922** (0.921–0.922) |
| T4a Stage A (k = 20) | 0.632 | 0.784 | 175 / 101 of 440 | image-only pair, zero-shot | 0.925 | 0.957 | 0.961 | **0.961** (0.952–0.970) |
| T4a Stage A (k = 20) | 0.632 | 0.784 | 175 / 101 of 440 | image-only pair, N = 2 | 0.944 | 0.960 | 0.971 | **0.971** (0.968–0.975) |
| T4a Stage B (k = 40) | 0.641 | 0.798 | 167 / 92 of 440 | image-only set, zero-shot | 0.352 | 0.722 | 0.841 | **0.841** (0.798–0.873) |
| T4a Stage B (k = 40) | 0.641 | 0.798 | 167 / 92 of 440 | pool-negative set, zero-shot | 0.243 | 0.743 | 0.864 | **0.864** (0.820–0.950) |
| T4a Stage B (k = 40) | 0.641 | 0.798 | 167 / 92 of 440 | pool-negative set, N = 2 | 0.471 | 0.940 | 0.975 | **0.975** (0.975–0.975) |
| Clean OWID A (k = 20) | 0.999 | 0.919 | 1 / 1 of 756 | image-only pair | 0.610 | 0.999 | 0.919 | **0.999** (0.999–0.999) |
| T1 WDI v1 A | 0.359 | 0.631 | 141 / 59 of 206 | pair + OCR | 0.531 | 0.558 | 0.631 | **0.665** (0.665–0.665) |
| T1 OWID A | 0.393 | 0.943 | 619 / 3 of 756 | image-only pair | 0.585 | 0.649 | 0.943 | **0.947** (0.947–0.947) |
| T1 v1 bridge | 0.354 | 0.563 | 144 / 43 of 206 | pool-negative set | 0.524 | 0.576 | 0.563 | **0.665** (0.665–0.665) |
| T1 OWID bridge | 0.329 | 0.828 | 632 / 36 of 756 | pool-negative set | 0.790 | 0.818 | 0.828 | **0.844** (0.844–0.844) |
| 32B reader: clean WDI v1 A | 1.000 | 0.913 | 0 / 0 of 206 | pair + OCR | 0.903 | 1.000 | 0.913 | **1.000** (1.000–1.000) |
| 32B reader: clean v1 bridge | 0.922 | 0.675 | 16 / 10 of 206 | pool-negative set | 0.828 | 0.942 | 0.675 | **0.922** (0.922–0.922) |
| 32B reader: clean OWID bridge | 0.894 | 0.640 | 87 / 17 of 756 | pool-negative set | 0.857 | 0.924 | 0.640 | **0.902** (0.902–0.902) |
| 32B reader: clean OWID A | 0.999 | 0.858 | 1 / 0 of 756 | image-only pair | 0.610 | 0.999 | 0.858 | **0.999** (0.999–0.999) |
| 32B reader: T1 WDI v1 A | 0.359 | 0.631 | 141 / 59 of 206 | pair + OCR | 0.531 | 0.558 | 0.631 | **0.665** (0.665–0.665) |
| 32B reader: T1 OWID A | 0.393 | 0.889 | 619 / 3 of 756 | image-only pair | 0.585 | 0.649 | 0.889 | **0.914** (0.914–0.914) |
| 32B reader: T1 v1 bridge | 0.354 | 0.534 | 144 / 38 of 206 | pool-negative set | 0.524 | 0.576 | 0.534 | **0.641** (0.641–0.641) |
| 32B reader: T1 OWID bridge | 0.329 | 0.667 | 632 / 17 of 756 | pool-negative set | 0.790 | 0.818 | 0.667 | **0.720** (0.720–0.720) |
| 32B reader: T4a A | 0.632 | 0.927 | 175 / 14 of 440 | image-only pair, zero-shot | 0.925 | 0.957 | 0.981 | **0.982** (0.982–0.982) |
| 32B reader: T4a A | 0.632 | 0.927 | 175 / 14 of 440 | image-only pair, N = 2 | 0.944 | 0.960 | 0.982 | **0.982** (0.982–0.982) |
| 32B reader: T4a B | 0.641 | 0.957 | 167 / 6 of 440 | image-only set, zero-shot | 0.352 | 0.722 | 0.965 | **0.987** (0.986–0.989) |
| 32B reader: T4a B | 0.641 | 0.957 | 167 / 6 of 440 | pool-negative set, zero-shot | 0.243 | 0.743 | 0.958 | **0.986** (0.986–0.986) |
| 32B reader: T4a B | 0.641 | 0.957 | 167 / 6 of 440 | pool-negative set, N = 2 | 0.471 | 0.940 | 0.964 | **0.986** (0.986–0.986) |
| Frozen pipeline: clean v1 bridge | 0.922 | 0.942 | 16 / 12 of 206 | pool-negative set | 0.828 | 0.942 | 0.942 | **0.942** (0.942–0.942) |
| Frozen pipeline: clean OWID bridge | 0.885 | 0.927 | 94 / 55 of 756 | pool-negative set | 0.857 | 0.923 | 0.931 | **0.931** (0.930–0.931) |
| Frozen pipeline: T4a B | 0.641 | 0.957 | 167 / 6 of 440 | pool-negative set, zero-shot | 0.243 | 0.743 | 0.958 | **0.986** (0.986–0.986) |
| T4a x paraphrase B, 7B reader | 0.120 | 0.605 | 416 / 179 of 440 | pool-negative set, zero-shot | 0.266 | 0.312 | 0.710 | **0.708** (0.618–0.827) |
| T4a x paraphrase B, 32B reader | 0.120 | 0.911 | 416 / 50 of 440 | pool-negative set, zero-shot | 0.266 | 0.312 | 0.916 | **0.914** (0.909–0.918) |
| Frozen pipeline: T4a x paraphrase B | 0.120 | 0.920 | 416 / 45 of 440 | pool-negative set, zero-shot | 0.266 | 0.312 | 0.925 | **0.923** (0.918–0.927) |
