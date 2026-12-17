# Dataset summary

Built tiles: **4000** of 4000 sampled.

## Tiles per canton and split (built)

| canton   |   buffer |   test |   train |   val |   All |
|:---------|---------:|-------:|--------:|------:|------:|
| AG       |        7 |     87 |     360 |    43 |   497 |
| BE       |       30 |    199 |    1315 |   245 |  1789 |
| FR       |        3 |     44 |     482 |    33 |   562 |
| LU       |        0 |      0 |     468 |    15 |   483 |
| ZH       |       11 |     59 |     520 |    79 |   669 |
| All      |       51 |    389 |    3145 |   415 |  4000 |

## Split over all sampled tiles (planned)

| canton   |   buffer |   test |   train |   val |   All |
|:---------|---------:|-------:|--------:|------:|------:|
| AG       |        7 |     87 |     360 |    43 |   497 |
| BE       |       30 |    199 |    1315 |   245 |  1789 |
| FR       |        3 |     44 |     482 |    33 |   562 |
| LU       |        0 |      0 |     468 |    15 |   483 |
| ZH       |       11 |     59 |     520 |    79 |   669 |
| All      |       51 |    389 |    3145 |   415 |  4000 |

## Tile type per split (planned)

| tile_type   |   buffer |   test |   train |   val |   All |
|:------------|---------:|-------:|--------:|------:|------:|
| field       |       45 |    343 |    2765 |   367 |  3520 |
| low_field   |        6 |     46 |     380 |    48 |   480 |
| All         |       51 |    389 |    3145 |   415 |  4000 |

## Nested train subsets

- train_500: 500 tiles, {'BE': 202, 'ZH': 83, 'FR': 80, 'LU': 74, 'AG': 61}, {'field': 441, 'low_field': 59}
- train_1500: 1500 tiles, {'BE': 623, 'ZH': 242, 'FR': 231, 'LU': 226, 'AG': 178}, {'field': 1318, 'low_field': 182}
- train_3000: 3000 tiles, {'BE': 1254, 'ZH': 492, 'FR': 462, 'LU': 445, 'AG': 347}, {'field': 2637, 'low_field': 363}

## Class coverage (% of pixels, mean over tiles)

|                         |   field_pct |   hedge_pct |   ignore_pct |   nodata_pct |
|:------------------------|------------:|------------:|-------------:|-------------:|
| ('buffer', 'field')     |       73.32 |        0.36 |        26.32 |         0    |
| ('buffer', 'low_field') |       23.42 |        0    |        76.58 |         0    |
| ('test', 'field')       |       72.58 |        0.51 |        26.91 |         0.01 |
| ('test', 'low_field')   |       20.42 |        0.07 |        79.51 |         0    |
| ('train', 'field')      |       71.99 |        0.55 |        27.45 |         0.01 |
| ('train', 'low_field')  |       24.07 |        0.19 |        75.72 |         0.02 |
| ('val', 'field')        |       72.96 |        0.44 |        26.59 |         0.01 |
| ('val', 'low_field')    |       19.81 |        0.09 |        80.1  |         0    |

Instances per tile: mean 31.0, median 30, max 154; hedge instances in 57% of tiles.

## Year gap (label year - flight year)

|   year_gap |   tiles |
|-----------:|--------:|
|          0 |     695 |
|          1 |    2665 |
|          2 |     624 |
|          4 |       7 |

Flight years: {2021: 7, 2023: 625, 2024: 2669, 2025: 699}; tiles with mixed flight years: 0

## Disk usage

- tiles: 2.3G
- raw labels: 2.1G
- whole data/: 4.5G
