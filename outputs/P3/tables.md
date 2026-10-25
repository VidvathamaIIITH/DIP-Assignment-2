Input: Q3/tunnel_image.jpg (3644, 3000) -> luma -> 4x4 block mean -> (911, 750); median 20.8, 1.16 % pixels >= 250.

### 3.2 Homomorphic sweep (c = 1, padded grid 1822 x 1500, mirror padding). CV = std/mean of the sigma=50 px blurred output (lower = flatter illumination); halo index = (brightest rim) - (mean inner half) of the radial profile inside the saturated, originally flat light opening (R_sat = 50.3 px), in units of 255

| gamma_L | gamma_H | D0 | CV (flatness) | halo rise | halo > 0.040? | local std shadow A | local std shadow B | local std bright | % sat. bright ROI |
|---|---|---|---|---|---|---|---|---|---|
| input | - | - | 1.4028 | 0 | - | 0.8413 | 0.7235 | 6.3249 | 31.0039 |
| 0.15 | 1.2 | 5 | 0.6418 | 0.0991 | YES | 4.9021 | 3.1945 | 9.3978 | 8.2812 |
| 0.15 | 1.6 | 5 | 0.6849 | 0.1235 | YES | 4.7651 | 2.9809 | 10.6847 | 7.0312 |
| 0.15 | 2.2 | 5 | 0.7808 | 0.1584 | YES | 4.3952 | 2.5497 | 12.3184 | 5.8828 |
| 0.35 | 1.2 | 5 | 0.877 | 0.0726 | YES | 3.1286 | 2.1706 | 8.4758 | 9.9492 |
| 0.35 | 1.6 | 5 | 0.9172 | 0.1005 | YES | 3.146 | 2.0956 | 9.9754 | 8.0195 |
| 0.35 | 2.2 | 5 | 1.0113 | 0.1394 | YES | 2.9751 | 1.8385 | 11.8063 | 6.3633 |
| 0.6 | 1.2 | 5 | 1.115 | 0.0466 | YES | 1.8736 | 1.4021 | 7.7776 | 13.0898 |
| 0.6 | 1.6 | 5 | 1.1658 | 0.0761 | YES | 1.9237 | 1.3828 | 9.36 | 9.2148 |
| 0.6 | 2.2 | 5 | 1.2726 | 0.1176 | YES | 1.8526 | 1.2377 | 11.3066 | 6.9961 |
| 0.15 | 1.2 | 15 | 0.363 | 0.1775 | YES | 9.5914 | 6.7541 | 12.4957 | 0.6289 |
| 0.15 | 1.6 | 15 | 0.3159 | 0.1975 | YES | 10.0472 | 6.9567 | 13.1128 | 0.0547 |
| 0.15 | 2.2 | 15 | 0.2785 | 0.2089 | YES | 10.0506 | 6.7405 | 13.0437 | 0.0039 |
| 0.35 | 1.2 | 15 | 0.6873 | 0.1154 | YES | 5.0751 | 3.744 | 9.9548 | 7.8672 |
| 0.35 | 1.6 | 15 | 0.6212 | 0.1604 | YES | 6.1469 | 4.4465 | 12.0339 | 5.9531 |
| 0.35 | 2.2 | 15 | 0.5601 | 0.217 | YES | 7.4317 | 5.1752 | 14.4282 | 3.3633 |
| 0.6 | 1.2 | 15 | 0.9957 | 0.0684 | YES | 2.5367 | 1.9806 | 8.3485 | 11.3594 |
| 0.6 | 1.6 | 15 | 0.9445 | 0.1126 | YES | 3.1514 | 2.4173 | 10.3894 | 7.8828 |
| 0.6 | 2.2 | 15 | 0.8801 | 0.1731 | YES | 3.9706 | 2.9349 | 12.9694 | 5.7031 |
| 0.15 | 1.2 | 50 | 0.4977 | 0.0657 | YES | 9.1769 | 8.831 | 14.6989 | 0.4961 |
| 0.15 | 1.6 | 50 | 0.3955 | 0.0751 | YES | 9.8284 | 9.5276 | 15.7824 | 0.1758 |
| 0.15 | 2.2 | 50 | 0.2897 | 0.0812 | YES | 10.045 | 9.7917 | 16.0856 | 0.0508 |
| 0.35 | 1.2 | 50 | 0.8076 | 0.0365 | no | 4.6099 | 4.3942 | 10.6216 | 8.2656 |
| 0.35 | 1.6 | 50 | 0.7619 | 0.054 | YES | 5.6502 | 5.5203 | 13.2343 | 4.1484 |
| 0.35 | 2.2 | 50 | 0.6937 | 0.0733 | YES | 6.64 | 6.6014 | 15.8006 | 1.0352 |
| 0.6 | 1.2 | 50 | 1.0436 | 0.0171 | no | 2.2917 | 2.1386 | 8.4283 | 17.3477 |
| 0.6 | 1.6 | 50 | 1.0163 | 0.0321 | no | 2.8257 | 2.755 | 10.7194 | 9.0938 |
| 0.6 | 2.2 | 50 | 0.9785 | 0.0548 | YES | 3.5763 | 3.6071 | 13.8183 | 5.6836 |

Selected (flattest halo-free): gamma_L=0.35, gamma_H=1.2, D0=50. Strongest halo: (0.35, 2.2, 15).

### 3.2 Local contrast: homomorphic vs global histogram equalisation (7x7 local std on the 0-255 output)

| method | local std shadow A | local std shadow B | local std bright ROI | % saturated (>=250) in bright ROI | CV (flatness) | halo rise |
|---|---|---|---|---|---|---|
| input (percentile stretch) | 0.8413 | 0.7235 | 6.3249 | 31.0039 | 1.4028 | 0 |
| global histogram equalisation | 6.7652 | 4.0722 | 0.726 | 58.2812 | 0.4813 | 0 |
| homomorphic (0.35, 1.2, 50) | 4.6099 | 4.3942 | 10.6216 | 8.2656 | 0.8076 | 0.0365 |
| homomorphic (0.35, 2.2, 15) (halo case) | 7.4317 | 5.1752 | 14.4282 | 3.3633 | 0.5601 | 0.217 |

### 3.2 How much of the shadow local std is structure vs amplified sensor noise (local std before/after a sigma=1.5 blur)

| method | shadow B raw | shadow B after blur | shadow A raw | shadow A after blur |
|---|---|---|---|---|
| HE | 4.0722 | 1.3808 | 6.7652 | 4.6978 |
| homomorphic best | 4.3942 | 1.2862 | 4.6099 | 2.7734 |

### 3.1 Why log first: same H, different domains

| variant | CV (flatness) | local std shadow A | % sat. bright ROI | halo rise |
|---|---|---|---|---|
| correct homomorphic | 0.8076 | 4.6099 | 8.2656 | 0.0365 |
| no log (linear filter on I) | 1.0289 | 1.8759 | 5.6445 | 0.0621 |
| filter on log-magnitude spectrum | 0.0057 | 2.453 | 1.1211 | 0.0675 |

