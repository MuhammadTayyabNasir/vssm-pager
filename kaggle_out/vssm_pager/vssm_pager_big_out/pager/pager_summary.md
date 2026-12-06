# vSSM-Pager (training-free) on Gated DeltaNet 1.3B

Calibration (needle-free haystack): drift tau = 0.6622 (15.0 anchors/layer), forget lam = 218 (15.1); target 15 (= fixed).


## multikey (kc): gamma 0.5, gate2 gate q0.9, question fusion; ctrl = anchors from the prompt without the queried needle(s); [d] = share answering a distractor

| condition | 8K (n=40) | 16K (n=40) |
|---|---|---|
| base | 0.17 [d 0.45] | 0.00 [d 0.33] |
| mean4_state | 0.17 (+2/-2, p=1.000) [d 0.70] | 0.20 (+8/-0, p=0.008) [d 0.72] |
| mean4_state_ctrl | 0.03 (+0/-6, p=0.031) [d 0.85] | 0.05 (+2/-0, p=0.500) [d 0.85] |
| max1_state | 0.15 (+4/-5, p=1.000) [d 0.40] | 0.03 (+1/-0, p=1.000) [d 0.15] |
| max1_state_ctrl | 0.05 (+0/-5, p=0.062) [d 0.50] | 0.03 (+1/-0, p=1.000) [d 0.25] |
| max1_delta | 0.15 (+5/-6, p=1.000) [d 0.40] | 0.03 (+1/-0, p=1.000) [d 0.12] |
| max1_delta_ctrl | 0.05 (+0/-5, p=0.062) [d 0.47] | 0.00 (+0/-0, p=1.000) [d 0.17] |
| mean4_delta | 0.17 (+1/-1, p=1.000) [d 0.68] | 0.12 (+5/-0, p=0.062) [d 0.78] |
| mean4_delta_ctrl | 0.03 (+0/-6, p=0.031) [d 0.88] | 0.03 (+1/-0, p=1.000) [d 0.93] |
| max2_delta | 0.17 (+2/-2, p=1.000) [d 0.47] | 0.15 (+6/-0, p=0.031) [d 0.40] |
| max2_delta_ctrl | 0.10 (+0/-3, p=0.250) [d 0.55] | 0.00 (+0/-0, p=1.000) [d 0.55] |

Route hit (first anchor after the target needle in the top-k): 8K mean4_state 0.96, max1_state 0.30, max1_delta 0.30, mean4_delta 0.94, max2_delta 0.56; 16K mean4_state 0.90, max1_state 0.16, max1_delta 0.17, mean4_delta 0.89, max2_delta 0.40
- 8K by depth: base 0.00/0.00/0.25/0.25/0.38; mean4_state 0.00/0.00/0.50/0.25/0.12; mean4_state_ctrl 0.00/0.00/0.00/0.12/0.00; max1_state 0.25/0.12/0.12/0.25/0.00; max1_state_ctrl 0.00/0.00/0.12/0.12/0.00; max1_delta 0.12/0.12/0.38/0.12/0.00; max1_delta_ctrl 0.00/0.00/0.12/0.00/0.12; mean4_delta 0.00/0.00/0.38/0.25/0.25; mean4_delta_ctrl 0.00/0.00/0.12/0.00/0.00; max2_delta 0.00/0.00/0.50/0.25/0.12; max2_delta_ctrl 0.00/0.00/0.12/0.25/0.12
- 16K by depth: base 0.00/0.00/0.00/0.00/0.00; mean4_state 0.25/0.25/0.12/0.25/0.12; mean4_state_ctrl 0.00/0.00/0.00/0.12/0.12; max1_state 0.00/0.00/0.00/0.00/0.12; max1_state_ctrl 0.00/0.00/0.00/0.00/0.12; max1_delta 0.00/0.12/0.00/0.00/0.00; max1_delta_ctrl 0.00/0.00/0.00/0.00/0.00; mean4_delta 0.00/0.00/0.12/0.25/0.25; mean4_delta_ctrl 0.00/0.00/0.00/0.12/0.00; max2_delta 0.12/0.00/0.12/0.25/0.25; max2_delta_ctrl 0.00/0.00/0.00/0.00/0.00

## passkey (kc): gamma 0.5, gate2 gate q0.9, question fusion; ctrl = anchors from the prompt without the queried needle(s); [d] = share answering a distractor

| condition | 16K (n=40) |
|---|---|
| base | 0.25 |
| mean4_state | 1.00 (+30/-0, p=0.000) |
| mean4_state_ctrl | 0.28 (+1/-0, p=1.000) |
| max1_state | 0.47 (+9/-0, p=0.004) |
| max1_state_ctrl | 0.30 (+2/-0, p=0.500) |
| max1_delta | 0.60 (+14/-0, p=0.000) |
| max1_delta_ctrl | 0.30 (+2/-0, p=0.500) |
| mean4_delta | 1.00 (+30/-0, p=0.000) |
| mean4_delta_ctrl | 0.28 (+1/-0, p=1.000) |
| max2_delta | 1.00 (+30/-0, p=0.000) |
| max2_delta_ctrl | 0.25 (+0/-0, p=1.000) |

Route hit (first anchor after the target needle in the top-k): 16K mean4_state 0.95, max1_state 0.44, max1_delta 0.43, mean4_delta 0.96, max2_delta 0.98
- 16K by depth: base 0.00/0.00/0.00/0.25/1.00; mean4_state 1.00/1.00/1.00/1.00/1.00; mean4_state_ctrl 0.00/0.00/0.00/0.38/1.00; max1_state 0.00/0.00/0.38/1.00/1.00; max1_state_ctrl 0.00/0.00/0.00/0.50/1.00; max1_delta 0.12/0.38/0.50/1.00/1.00; max1_delta_ctrl 0.00/0.00/0.00/0.50/1.00; mean4_delta 1.00/1.00/1.00/1.00/1.00; mean4_delta_ctrl 0.00/0.00/0.00/0.38/1.00; max2_delta 1.00/1.00/1.00/1.00/1.00; max2_delta_ctrl 0.00/0.00/0.00/0.25/1.00

## vartrack (kc): gamma 0.5, gate2 gate q0.9, question fusion; ctrl = anchors from the prompt without the queried needle(s); [d] = share answering a distractor

| condition | 8K (n=40) | 16K (n=40) |
|---|---|---|
| base | 0.33 [d 0.10] | 0.23 [d 0.03] |
| mean4_state | 0.30 (+7/-8, p=1.000) [d 0.65] | 0.20 (+6/-7, p=1.000) [d 0.75] |
| mean4_state_ctrl | 0.00 (+0/-13, p=0.000) [d 0.95] | 0.03 (+0/-8, p=0.008) [d 0.93] |
| max1_state | 0.25 (+4/-7, p=0.549) [d 0.38] | 0.17 (+3/-5, p=0.727) [d 0.12] |
| max1_state_ctrl | 0.03 (+0/-12, p=0.000) [d 0.68] | 0.05 (+0/-7, p=0.016) [d 0.17] |
| max1_delta | 0.12 (+2/-10, p=0.039) [d 0.07] | 0.12 (+1/-5, p=0.219) [d 0.03] |
| max1_delta_ctrl | 0.12 (+2/-10, p=0.039) [d 0.15] | 0.12 (+1/-5, p=0.219) [d 0.05] |
| mean4_delta | 0.38 (+9/-7, p=0.804) [d 0.53] | 0.30 (+8/-5, p=0.581) [d 0.65] |
| mean4_delta_ctrl | 0.00 (+0/-13, p=0.000) [d 0.95] | 0.03 (+0/-8, p=0.008) [d 0.90] |
| max2_delta | 0.25 (+5/-8, p=0.581) [d 0.17] | 0.07 (+0/-6, p=0.031) [d 0.07] |
| max2_delta_ctrl | 0.07 (+0/-10, p=0.002) [d 0.30] | 0.07 (+0/-6, p=0.031) [d 0.15] |

Route hit (first anchor after the target needle in the top-k): 8K mean4_state 0.68, max1_state 0.17, max1_delta 0.17, mean4_delta 0.76, max2_delta 0.40; 16K mean4_state 0.51, max1_state 0.05, max1_delta 0.04, mean4_delta 0.76, max2_delta 0.17
- 8K by depth: base 0.00/0.00/0.25/0.62/0.75; mean4_state 0.75/0.12/0.00/0.12/0.50; mean4_state_ctrl 0.00/0.00/0.00/0.00/0.00; max1_state 0.38/0.12/0.25/0.12/0.38; max1_state_ctrl 0.00/0.00/0.00/0.12/0.00; max1_delta 0.12/0.00/0.00/0.00/0.50; max1_delta_ctrl 0.00/0.00/0.00/0.25/0.38; mean4_delta 0.50/0.50/0.12/0.25/0.50; mean4_delta_ctrl 0.00/0.00/0.00/0.00/0.00; max2_delta 0.50/0.00/0.00/0.12/0.62; max2_delta_ctrl 0.00/0.00/0.00/0.12/0.25
- 16K by depth: base 0.00/0.00/0.00/0.38/0.75; mean4_state 0.38/0.25/0.00/0.12/0.25; mean4_state_ctrl 0.00/0.00/0.00/0.00/0.12; max1_state 0.00/0.25/0.12/0.12/0.38; max1_state_ctrl 0.00/0.00/0.00/0.00/0.25; max1_delta 0.00/0.00/0.00/0.00/0.62; max1_delta_ctrl 0.00/0.00/0.00/0.00/0.62; mean4_delta 0.50/0.25/0.00/0.25/0.50; mean4_delta_ctrl 0.00/0.00/0.00/0.00/0.12; max2_delta 0.00/0.00/0.00/0.00/0.38; max2_delta_ctrl 0.00/0.00/0.00/0.00/0.38

## multikey (kc2): gamma 0.5, gate2 gate q0.9, question fusion; ctrl = anchors from the prompt without the queried needle(s); [d] = share answering a distractor

| condition | 8K (n=40) | 16K (n=40) |
|---|---|---|
| base | 0.17 [d 0.45] | 0.00 [d 0.33] |
| z1_state | 0.20 (+2/-1, p=1.000) [d 0.42] | 0.05 (+2/-0, p=0.500) [d 0.30] |
| z1_state_ctrl | 0.07 (+0/-4, p=0.125) [d 0.47] | 0.07 (+3/-0, p=0.250) [d 0.25] |
| z1_delta | 0.12 (+2/-4, p=0.688) [d 0.45] | 0.07 (+3/-0, p=0.250) [d 0.33] |
| z1_delta_ctrl | 0.10 (+1/-4, p=0.375) [d 0.45] | 0.05 (+2/-0, p=0.500) [d 0.40] |
| z2_delta | 0.07 (+0/-4, p=0.125) [d 0.50] | 0.05 (+2/-0, p=0.500) [d 0.38] |
| z2_delta_ctrl | 0.07 (+0/-4, p=0.125) [d 0.62] | 0.00 (+0/-0, p=1.000) [d 0.57] |
| z4_delta | 0.17 (+1/-1, p=1.000) [d 0.65] | 0.07 (+3/-0, p=0.250) [d 0.80] |
| z4_delta_ctrl | 0.03 (+0/-6, p=0.031) [d 0.82] | 0.03 (+1/-0, p=1.000) [d 0.93] |

Route hit (first anchor after the target needle in the top-k): 8K z1_state 0.23, z1_delta 0.23, z2_delta 0.56, z4_delta 0.99; 16K z1_state 0.04, z1_delta 0.04, z2_delta 0.39, z4_delta 0.87
- 8K by depth: base 0.00/0.00/0.25/0.25/0.38; z1_state 0.25/0.00/0.12/0.25/0.38; z1_state_ctrl 0.00/0.00/0.00/0.12/0.25; z1_delta 0.12/0.00/0.00/0.25/0.25; z1_delta_ctrl 0.00/0.00/0.00/0.25/0.25; z2_delta 0.00/0.00/0.25/0.12/0.00; z2_delta_ctrl 0.00/0.00/0.12/0.12/0.12; z4_delta 0.00/0.00/0.38/0.25/0.25; z4_delta_ctrl 0.00/0.00/0.12/0.00/0.00
- 16K by depth: base 0.00/0.00/0.00/0.00/0.00; z1_state 0.00/0.00/0.00/0.00/0.25; z1_state_ctrl 0.00/0.00/0.00/0.12/0.25; z1_delta 0.00/0.00/0.00/0.00/0.38; z1_delta_ctrl 0.00/0.00/0.00/0.12/0.12; z2_delta 0.00/0.00/0.00/0.00/0.25; z2_delta_ctrl 0.00/0.00/0.00/0.00/0.00; z4_delta 0.00/0.00/0.00/0.12/0.25; z4_delta_ctrl 0.00/0.00/0.00/0.12/0.00

## passkey (kc2): gamma 0.5, gate2 gate q0.9, question fusion; ctrl = anchors from the prompt without the queried needle(s); [d] = share answering a distractor

| condition | 16K (n=40) |
|---|---|
| base | 0.25 |
| z1_state | 0.38 (+5/-0, p=0.062) |
| z1_state_ctrl | 0.30 (+2/-0, p=0.500) |
| z1_delta | 0.47 (+9/-0, p=0.004) |
| z1_delta_ctrl | 0.30 (+2/-0, p=0.500) |
| z2_delta | 1.00 (+30/-0, p=0.000) |
| z2_delta_ctrl | 0.35 (+4/-0, p=0.125) |
| z4_delta | 1.00 (+30/-0, p=0.000) |
| z4_delta_ctrl | 0.35 (+4/-0, p=0.125) |

Route hit (first anchor after the target needle in the top-k): 16K z1_state 0.32, z1_delta 0.31, z2_delta 1.00, z4_delta 1.00
- 16K by depth: base 0.00/0.00/0.00/0.25/1.00; z1_state 0.00/0.00/0.00/0.88/1.00; z1_state_ctrl 0.00/0.00/0.00/0.50/1.00; z1_delta 0.00/0.00/0.38/1.00/1.00; z1_delta_ctrl 0.00/0.00/0.00/0.50/1.00; z2_delta 1.00/1.00/1.00/1.00/1.00; z2_delta_ctrl 0.00/0.00/0.00/0.75/1.00; z4_delta 1.00/1.00/1.00/1.00/1.00; z4_delta_ctrl 0.00/0.00/0.00/0.75/1.00

## vartrack (kc2): gamma 0.5, gate2 gate q0.9, question fusion; ctrl = anchors from the prompt without the queried needle(s); [d] = share answering a distractor

| condition | 8K (n=40) | 16K (n=40) |
|---|---|---|
| base | 0.33 [d 0.10] | 0.23 [d 0.03] |
| z1_state | 0.30 (+6/-7, p=1.000) [d 0.30] | 0.07 (+0/-6, p=0.031) [d 0.20] |
| z1_state_ctrl | 0.12 (+0/-8, p=0.008) [d 0.35] | 0.12 (+0/-4, p=0.125) [d 0.17] |
| z1_delta | 0.25 (+6/-9, p=0.607) [d 0.35] | 0.07 (+0/-6, p=0.031) [d 0.20] |
| z1_delta_ctrl | 0.07 (+0/-10, p=0.002) [d 0.38] | 0.12 (+0/-4, p=0.125) [d 0.17] |
| z2_delta | 0.23 (+6/-10, p=0.454) [d 0.38] | 0.05 (+1/-8, p=0.039) [d 0.10] |
| z2_delta_ctrl | 0.05 (+0/-11, p=0.001) [d 0.47] | 0.03 (+0/-8, p=0.008) [d 0.25] |
| z4_delta | 0.30 (+7/-8, p=1.000) [d 0.42] | 0.17 (+3/-5, p=0.727) [d 0.25] |
| z4_delta_ctrl | 0.03 (+0/-12, p=0.000) [d 0.85] | 0.03 (+0/-8, p=0.008) [d 0.62] |

Route hit (first anchor after the target needle in the top-k): 8K z1_state 0.21, z1_delta 0.21, z2_delta 0.49, z4_delta 0.86; 16K z1_state 0.02, z1_delta 0.02, z2_delta 0.30, z4_delta 0.70
- 8K by depth: base 0.00/0.00/0.25/0.62/0.75; z1_state 0.75/0.00/0.00/0.25/0.50; z1_state_ctrl 0.00/0.00/0.00/0.25/0.38; z1_delta 0.75/0.00/0.00/0.12/0.38; z1_delta_ctrl 0.00/0.00/0.00/0.12/0.25; z2_delta 0.62/0.12/0.00/0.12/0.25; z2_delta_ctrl 0.00/0.00/0.00/0.12/0.12; z4_delta 0.50/0.38/0.00/0.25/0.38; z4_delta_ctrl 0.00/0.00/0.00/0.00/0.12
- 16K by depth: base 0.00/0.00/0.00/0.38/0.75; z1_state 0.00/0.00/0.00/0.00/0.38; z1_state_ctrl 0.00/0.00/0.00/0.12/0.50; z1_delta 0.00/0.00/0.00/0.00/0.38; z1_delta_ctrl 0.00/0.00/0.00/0.12/0.50; z2_delta 0.00/0.12/0.00/0.00/0.12; z2_delta_ctrl 0.00/0.00/0.00/0.00/0.12; z4_delta 0.00/0.25/0.00/0.12/0.50; z4_delta_ctrl 0.00/0.00/0.00/0.00/0.12
