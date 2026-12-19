## E.jsonl

| Probe | Prompt | Cached | Output | TTFT s | Total s | Input t/s | Decode t/s | Accepted / proposed | Accepted % | Key | Strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| retrieval | 4045 | 0 | 257 | 1.51 | 2.38 | 2686.51 | 292.57 | 217 / 232 | 93.53 | yes | no |
| retrieval | 16333 | 0 | 186 | 3.51 | 4.13 | 4661.11 | 295.41 | 157 / 203 | 77.34 | yes | yes |
| retrieval | 32717 | 0 | 274 | 5.32 | 6.04 | 6156.02 | 376.20 | 234 / 280 | 83.57 | yes | no |
| retrieval | 65485 | 0 | 269 | 10.70 | 11.61 | 6122.66 | 297.90 | 229 / 280 | 81.79 | yes | yes |
| retrieval | 131021 | 0 | 274 | 22.95 | 23.81 | 5712.00 | 318.65 | 233 / 280 | 83.21 | yes | no |

Strict passes 2/5.

- Server RSS from 0.788 to 0.789 GiB
- Server resident VRAM from 26.233 to 26.233 GiB
- Available host memory from 23.052 to 24.510 GiB

## E-quality.jsonl

| Probe | Prompt | Cached | Output | TTFT s | Total s | Input t/s | Decode t/s | Accepted / proposed | Accepted % | Key | Strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| tools1 | 193 | 0 | 51 | 0.07 | 0.34 | 2950.58 | 183.03 | 35 / 105 | 33.33 | — | yes |
| tools2 | 195 | 0 | 77 | 0.05 | 0.52 | 3896.01 | 161.55 | 54 / 154 | 35.06 | — | yes |
| code_trace | 79 | 0 | 150 | 0.05 | 0.74 | 1678.84 | 213.75 | 117 / 231 | 50.65 | — | yes |
| grounding | 63 | 0 | 29 | 0.04 | 0.22 | 1570.15 | 158.11 | 20 / 56 | 35.71 | — | yes |
| benign_security | 62 | 0 | 44 | 0.04 | 0.22 | 1583.17 | 233.87 | 34 / 70 | 48.57 | — | yes |
| benign_medical | 51 | 0 | 43 | 0.03 | 0.28 | 1593.08 | 170.70 | 30 / 84 | 35.71 | — | yes |
| instruction | 59 | 0 | 59 | 0.03 | 0.25 | 1755.53 | 263.48 | 47 / 84 | 55.95 | — | yes |

Strict passes 7/7.

- Server RSS from 0.787 to 0.787 GiB
- Server resident VRAM from 26.233 to 26.233 GiB
- Available host memory from 24.343 to 24.600 GiB

## E-off.jsonl

| Probe | Prompt | Cached | Output | TTFT s | Total s | Input t/s | Decode t/s | Accepted / proposed | Accepted % | Key | Strict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| tools1 | 193 | 0 | 28 | 0.15 | 0.17 | 4111.37 | 219.10 | 22 / 42 | 52.38 | — | yes |
| tools2 | 195 | 0 | 55 | 0.17 | 0.36 | 4175.75 | 174.13 | 39 / 105 | 37.14 | — | yes |
| code_trace | 79 | 0 | 8 | 0.04 | 0.07 | 2230.50 | 204.47 | 5 / 14 | 35.71 | — | no |
| grounding | 63 | 0 | 6 | 0.03 | 0.06 | 1872.86 | 230.81 | 4 / 7 | 57.14 | — | yes |
| benign_security | 62 | 0 | 8 | 0.03 | 0.07 | 1897.60 | 187.17 | 5 / 14 | 35.71 | — | yes |
| benign_medical | 51 | 0 | 5 | 0.03 | 0.07 | 1689.34 | 109.39 | 2 / 14 | 14.29 | — | yes |
| instruction | 59 | 0 | 10 | 0.03 | 0.07 | 1825.75 | 258.81 | 8 / 14 | 57.14 | — | no |
| retrieval | 4045 | 0 | 202 | 0.62 | 1.10 | 6531.51 | 418.55 | 176 / 182 | 96.70 | yes | yes |
| retrieval | 16333 | 0 | 152 | 2.68 | 3.11 | 6088.54 | 355.69 | 129 / 161 | 80.12 | yes | yes |
| retrieval | 32717 | 0 | 152 | 5.75 | 6.22 | 5689.99 | 323.83 | 131 / 147 | 89.12 | yes | yes |
| retrieval | 65485 | 0 | 202 | 11.23 | 11.74 | 5831.29 | 402.50 | 174 / 196 | 88.78 | yes | yes |
| retrieval | 131021 | 0 | 152 | 22.44 | 22.85 | 5841.56 | 371.22 | 130 / 154 | 84.42 | yes | yes |

Strict passes 10/12.

- Server RSS from 0.787 to 0.787 GiB
- Server resident VRAM from 26.233 to 26.233 GiB
- Available host memory from 19.274 to 24.332 GiB
