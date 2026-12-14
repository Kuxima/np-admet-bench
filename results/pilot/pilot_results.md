# 试点实验：四类划分 × 三个基线

## solubility（regression）

| model        | split        | role    |    n |   spearman |   mae |     r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|-----:|-----------:|------:|-------:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    | 6998 |    nan     | 1.469 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | random       | test    | 6998 |      0.815 | 0.697 |  0.666 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | random       | test    | 6998 |      0.795 | 0.791 |  0.652 |     nan |     nan |   nan |        nan |
| dummy        | scaffold     | test    | 7315 |    nan     | 1.478 | -0.001 |     nan |     nan |   nan |        nan |
| knn_tanimoto | scaffold     | test    | 7315 |      0.701 | 0.900 |  0.490 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | scaffold     | test    | 7315 |      0.693 | 0.978 |  0.481 |     nan |     nan |   nan |        nan |
| dummy        | time         | test    | 7062 |    nan     | 1.471 | -0.057 |     nan |     nan |   nan |        nan |
| knn_tanimoto | time         | test    | 7062 |      0.106 | 1.607 | -0.346 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | time         | test    | 7062 |      0.143 | 1.491 | -0.095 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test    | 1259 |    nan     | 1.706 | -0.030 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test_id | 9164 |    nan     | 1.480 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test    | 1259 |      0.354 | 1.543 |  0.089 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test_id | 9164 |      0.818 | 0.700 |  0.676 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test    | 1259 |      0.456 | 1.450 |  0.189 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test_id | 9164 |      0.802 | 0.786 |  0.654 |     nan |     nan |   nan |        nan |

## logd（regression）

| model        | split        | role    |    n |   spearman |   mae |     r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|-----:|-----------:|------:|-------:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    | 4550 |    nan     | 1.157 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | random       | test    | 4550 |      0.756 | 0.679 |  0.617 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | random       | test    | 4550 |      0.838 | 0.565 |  0.729 |     nan |     nan |   nan |        nan |
| dummy        | scaffold     | test    | 4720 |    nan     | 1.196 | -0.009 |     nan |     nan |   nan |        nan |
| knn_tanimoto | scaffold     | test    | 4720 |      0.630 | 0.879 |  0.356 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | scaffold     | test    | 4720 |      0.778 | 0.699 |  0.602 |     nan |     nan |   nan |        nan |
| dummy        | time         | test    | 4606 |    nan     | 1.064 | -0.081 |     nan |     nan |   nan |        nan |
| knn_tanimoto | time         | test    | 4606 |      0.209 | 1.118 | -0.192 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | time         | test    | 4606 |      0.550 | 0.851 |  0.293 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test    | 1435 |    nan     | 1.595 | -0.247 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test_id | 5853 |    nan     | 1.138 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test    | 1435 |      0.476 | 1.351 |  0.041 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test_id | 5853 |      0.737 | 0.703 |  0.576 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test    | 1435 |      0.684 | 1.055 |  0.395 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test_id | 5853 |      0.827 | 0.581 |  0.704 |     nan |     nan |   nan |        nan |

## ppb（regression）

| model        | split        | role    |    n |   spearman |   mae |     r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|-----:|-----------:|------:|-------:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    | 1538 |    nan     | 0.162 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | random       | test    | 1538 |      0.652 | 0.098 |  0.480 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | random       | test    | 1538 |      0.650 | 0.106 |  0.493 |     nan |     nan |   nan |        nan |
| dummy        | scaffold     | test    | 1494 |    nan     | 0.180 | -0.007 |     nan |     nan |   nan |        nan |
| knn_tanimoto | scaffold     | test    | 1494 |      0.565 | 0.130 |  0.261 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | scaffold     | test    | 1494 |      0.574 | 0.135 |  0.335 |     nan |     nan |   nan |        nan |
| dummy        | time         | test    | 1569 |    nan     | 0.170 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | time         | test    | 1569 |      0.254 | 0.158 | -0.025 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | time         | test    | 1569 |      0.423 | 0.147 |  0.145 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test    |  936 |    nan     | 0.264 | -0.301 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test_id | 1904 |    nan     | 0.154 | -0.002 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test    |  936 |      0.317 | 0.237 | -0.072 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test_id | 1904 |      0.646 | 0.097 |  0.458 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test    |  936 |      0.522 | 0.220 |  0.210 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test_id | 1904 |      0.675 | 0.099 |  0.538 |     nan |     nan |   nan |        nan |

## t12_micro（regression）

| model        | split        | role    |    n |   spearman |   mae |     r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|-----:|-----------:|------:|-------:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    | 1782 |    nan     | 0.473 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | random       | test    | 1782 |      0.646 | 0.323 |  0.442 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | random       | test    | 1782 |      0.677 | 0.322 |  0.476 |     nan |     nan |   nan |        nan |
| dummy        | scaffold     | test    | 1631 |    nan     | 0.487 | -0.004 |     nan |     nan |   nan |        nan |
| knn_tanimoto | scaffold     | test    | 1631 |      0.561 | 0.365 |  0.367 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | scaffold     | test    | 1631 |      0.572 | 0.374 |  0.378 |     nan |     nan |   nan |        nan |
| dummy        | time         | test    | 1825 |    nan     | 0.474 | -0.029 |     nan |     nan |   nan |        nan |
| knn_tanimoto | time         | test    | 1825 |      0.129 | 0.505 | -0.232 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | time         | test    | 1825 |      0.254 | 0.442 |  0.043 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test    |  260 |    nan     | 0.490 | -0.015 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test_id | 2381 |    nan     | 0.481 | -0.000 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test    |  260 |      0.418 | 0.435 |  0.192 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test_id | 2381 |      0.680 | 0.312 |  0.498 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test    |  260 |      0.394 | 0.434 |  0.175 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test_id | 2381 |      0.690 | 0.318 |  0.514 |     nan |     nan |   nan |        nan |

## vdss（regression）

| model        | split        | role    |   n |   spearman |   mae |     r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|----:|-----------:|------:|-------:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    | 167 |    nan     | 0.540 | -0.020 |     nan |     nan |   nan |        nan |
| knn_tanimoto | random       | test    | 167 |      0.649 | 0.400 |  0.346 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | random       | test    | 167 |      0.579 | 0.428 |  0.287 |     nan |     nan |   nan |        nan |
| dummy        | scaffold     | test    | 144 |    nan     | 0.517 | -0.005 |     nan |     nan |   nan |        nan |
| knn_tanimoto | scaffold     | test    | 144 |      0.496 | 0.424 |  0.189 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | scaffold     | test    | 144 |      0.539 | 0.412 |  0.315 |     nan |     nan |   nan |        nan |
| dummy        | time         | test    | 165 |    nan     | 0.564 | -0.146 |     nan |     nan |   nan |        nan |
| knn_tanimoto | time         | test    | 165 |      0.216 | 0.546 | -0.128 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | time         | test    | 165 |      0.335 | 0.502 |  0.058 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test    | 671 |    nan     | 0.545 | -0.052 |     nan |     nan |   nan |        nan |
| dummy        | np_coldstart | test_id |  84 |    nan     | 0.469 | -0.005 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test    | 671 |      0.263 | 0.543 | -0.097 |     nan |     nan |   nan |        nan |
| knn_tanimoto | np_coldstart | test_id |  84 |      0.309 | 0.460 | -0.049 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test    | 671 |      0.352 | 0.490 |  0.111 |     nan |     nan |   nan |        nan |
| lgbm_ecfp4   | np_coldstart | test_id |  84 |      0.415 | 0.430 |  0.117 |     nan |     nan |   nan |        nan |

## herg（classification）

| model        | split        | role    |    n |   spearman |   mae |   r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|-----:|-----------:|------:|-----:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    | 2169 |        nan |   nan |  nan |   0.500 |   0.453 | 0.000 |      0.453 |
| knn_tanimoto | random       | test    | 2169 |        nan |   nan |  nan |   0.827 |   0.789 | 0.495 |      0.453 |
| lgbm_ecfp4   | random       | test    | 2169 |        nan |   nan |  nan |   0.852 |   0.837 | 0.548 |      0.453 |
| dummy        | scaffold     | test    | 2155 |        nan |   nan |  nan |   0.500 |   0.472 | 0.000 |      0.472 |
| knn_tanimoto | scaffold     | test    | 2155 |        nan |   nan |  nan |   0.779 |   0.755 | 0.419 |      0.472 |
| lgbm_ecfp4   | scaffold     | test    | 2155 |        nan |   nan |  nan |   0.814 |   0.817 | 0.466 |      0.472 |
| dummy        | time         | test    | 2219 |        nan |   nan |  nan |   0.500 |   0.373 | 0.000 |      0.373 |
| knn_tanimoto | time         | test    | 2219 |        nan |   nan |  nan |   0.582 |   0.444 | 0.111 |      0.373 |
| lgbm_ecfp4   | time         | test    | 2219 |        nan |   nan |  nan |   0.602 |   0.511 | 0.183 |      0.373 |
| dummy        | np_coldstart | test    |  331 |        nan |   nan |  nan |   0.500 |   0.435 | 0.000 |      0.435 |
| dummy        | np_coldstart | test_id | 2891 |        nan |   nan |  nan |   0.500 |   0.470 | 0.000 |      0.470 |
| knn_tanimoto | np_coldstart | test    |  331 |        nan |   nan |  nan |   0.749 |   0.675 | 0.361 |      0.435 |
| knn_tanimoto | np_coldstart | test_id | 2891 |        nan |   nan |  nan |   0.840 |   0.810 | 0.516 |      0.470 |
| lgbm_ecfp4   | np_coldstart | test    |  331 |        nan |   nan |  nan |   0.769 |   0.749 | 0.412 |      0.435 |
| lgbm_ecfp4   | np_coldstart | test_id | 2891 |        nan |   nan |  nan |   0.856 |   0.847 | 0.562 |      0.470 |

## cyp3a4（classification）

| model        | split        | role    |    n |   spearman |   mae |   r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|-----:|-----------:|------:|-----:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    | 1465 |        nan |   nan |  nan |   0.500 |   0.389 | 0.000 |      0.389 |
| knn_tanimoto | random       | test    | 1465 |        nan |   nan |  nan |   0.834 |   0.760 | 0.506 |      0.389 |
| lgbm_ecfp4   | random       | test    | 1465 |        nan |   nan |  nan |   0.857 |   0.808 | 0.563 |      0.389 |
| dummy        | scaffold     | test    | 1510 |        nan |   nan |  nan |   0.500 |   0.416 | 0.000 |      0.416 |
| knn_tanimoto | scaffold     | test    | 1510 |        nan |   nan |  nan |   0.766 |   0.708 | 0.381 |      0.416 |
| lgbm_ecfp4   | scaffold     | test    | 1510 |        nan |   nan |  nan |   0.774 |   0.723 | 0.392 |      0.416 |
| dummy        | time         | test    | 1488 |        nan |   nan |  nan |   0.500 |   0.362 | 0.000 |      0.362 |
| knn_tanimoto | time         | test    | 1488 |        nan |   nan |  nan |   0.598 |   0.466 | 0.166 |      0.362 |
| lgbm_ecfp4   | time         | test    | 1488 |        nan |   nan |  nan |   0.669 |   0.545 | 0.205 |      0.362 |
| dummy        | np_coldstart | test    |  414 |        nan |   nan |  nan |   0.500 |   0.348 | 0.000 |      0.348 |
| dummy        | np_coldstart | test_id | 1901 |        nan |   nan |  nan |   0.500 |   0.397 | 0.000 |      0.397 |
| knn_tanimoto | np_coldstart | test    |  414 |        nan |   nan |  nan |   0.625 |   0.491 | 0.165 |      0.348 |
| knn_tanimoto | np_coldstart | test_id | 1901 |        nan |   nan |  nan |   0.832 |   0.769 | 0.512 |      0.397 |
| lgbm_ecfp4   | np_coldstart | test    |  414 |        nan |   nan |  nan |   0.734 |   0.641 | 0.346 |      0.348 |
| lgbm_ecfp4   | np_coldstart | test_id | 1901 |        nan |   nan |  nan |   0.857 |   0.814 | 0.568 |      0.397 |

## cyp2d6（classification）

| model        | split        | role    |    n |   spearman |   mae |   r2 |   auroc |   auprc |   mcc |   pos_rate |
|:-------------|:-------------|:--------|-----:|-----------:|------:|-----:|--------:|--------:|------:|-----------:|
| dummy        | random       | test    |  992 |        nan |   nan |  nan |   0.500 |   0.345 | 0.000 |      0.345 |
| knn_tanimoto | random       | test    |  992 |        nan |   nan |  nan |   0.872 |   0.817 | 0.617 |      0.345 |
| lgbm_ecfp4   | random       | test    |  992 |        nan |   nan |  nan |   0.894 |   0.841 | 0.653 |      0.345 |
| dummy        | scaffold     | test    |  966 |        nan |   nan |  nan |   0.500 |   0.334 | 0.000 |      0.334 |
| knn_tanimoto | scaffold     | test    |  966 |        nan |   nan |  nan |   0.848 |   0.708 | 0.538 |      0.334 |
| lgbm_ecfp4   | scaffold     | test    |  966 |        nan |   nan |  nan |   0.866 |   0.771 | 0.593 |      0.334 |
| dummy        | time         | test    | 1022 |        nan |   nan |  nan |   0.500 |   0.194 | 0.000 |      0.194 |
| knn_tanimoto | time         | test    | 1022 |        nan |   nan |  nan |   0.627 |   0.298 | 0.127 |      0.194 |
| lgbm_ecfp4   | time         | test    | 1022 |        nan |   nan |  nan |   0.676 |   0.346 | 0.175 |      0.194 |
| dummy        | np_coldstart | test    |  310 |        nan |   nan |  nan |   0.500 |   0.348 | 0.000 |      0.348 |
| dummy        | np_coldstart | test_id | 1300 |        nan |   nan |  nan |   0.500 |   0.308 | 0.000 |      0.308 |
| knn_tanimoto | np_coldstart | test    |  310 |        nan |   nan |  nan |   0.688 |   0.600 | 0.310 |      0.348 |
| knn_tanimoto | np_coldstart | test_id | 1300 |        nan |   nan |  nan |   0.851 |   0.762 | 0.552 |      0.308 |
| lgbm_ecfp4   | np_coldstart | test    |  310 |        nan |   nan |  nan |   0.792 |   0.715 | 0.463 |      0.348 |
| lgbm_ecfp4   | np_coldstart | test_id | 1300 |        nan |   nan |  nan |   0.877 |   0.810 | 0.599 |      0.308 |

