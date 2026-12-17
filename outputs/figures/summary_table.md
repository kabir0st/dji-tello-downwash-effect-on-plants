## Plant motion per cell (drone camera, mm/s), and hover / reference ratios

| plant | ref_wind_off_mm_s | hover_30_wind_off_mm_s | hover_50_wind_off_mm_s | ref_wind_on_mm_s | hover_30_wind_on_mm_s | hover_50_wind_on_mm_s | hover_30_vs_ref_wind_off_x | hover_50_vs_ref_wind_off_x | hover_30_vs_ref_wind_on_x | hover_50_vs_ref_wind_on_x |
|---|---|---|---|---|---|---|---|---|---|---|
| Perilla | 0.9 | 66.63 | 60.23 | 53.5 | 88.37 | 75.48 | 74.43 | 67.28 | 1.65 | 1.41 |
| Burdock | 0.49 | 18.3 | 18.27 | 1.69 | 16.38 |  | 37.64 | 37.57 | 9.7 |  |
| Lemon balm | 1.64 | 74.27 | 86.11 | 63.86 | 75.68 | 83.74 | 45.21 | 52.41 | 1.19 | 1.31 |
| Calendula | 0.63 | 23.39 | 29.99 | 33.16 | 36.89 | 37.3 | 37.15 | 47.63 | 1.11 | 1.12 |
| Wild strawberry | 0.41 | 39.52 | 39.89 | 28.68 | 55.94 | 62.19 | 95.92 | 96.82 | 1.95 | 2.17 |
| Avocado | 5.76 | 23.91 | 43.74 | 13.58 | 47.19 | 41.63 | 4.15 | 7.59 | 3.47 | 3.07 |
| Palledium | 0.48 | 22.25 | 18.23 | 9.08 | 28.25 | 28.4 | 45.98 | 37.67 | 3.11 | 3.13 |
| Asparagus | 2.95 | 23.8 | 16.41 | 7.13 | 29.36 | 18.85 | 8.07 | 5.56 | 4.12 | 2.64 |

## Across plants (ratio per plant; two-sided sign test)

| comparison | metric | plants | increased | median_x | min_x | max_x | p |
|---|---|---|---|---|---|---|---|
| hover 30 cm vs reference, fan off | flow_rel_s | 8 | 8 | 41.4277 | 4.1503 | 95.9227 | 0.0078 |
| hover 30 cm vs reference, fan off | shape_change | 8 | 8 | 10.6798 | 2.541 | 27.3908 | 0.0078 |
| hover 50 cm vs reference, fan off | flow_rel_s | 8 | 8 | 42.646 | 5.5641 | 96.8223 | 0.0078 |
| hover 50 cm vs reference, fan off | shape_change | 8 | 8 | 10.6139 | 2.5969 | 34.4895 | 0.0078 |
| fan on vs off, drone not flying | flow_rel_s | 8 | 8 | 28.8195 | 2.3568 | 69.6073 | 0.0078 |
| fan on vs off, drone not flying | shape_change | 8 | 8 | 4.821 | 1.1941 | 22.4773 | 0.0078 |
| hover 30 cm vs reference, fan on | flow_rel_s | 8 | 8 | 2.5306 | 1.1122 | 9.6986 | 0.0078 |
| hover 30 cm vs reference, fan on | shape_change | 8 | 8 | 2.0547 | 1.1957 | 3.4491 | 0.0078 |
| hover 50 cm vs reference, fan on | flow_rel_s | 7 | 7 | 2.1686 | 1.1247 | 3.1268 | 0.0156 |
| hover 50 cm vs reference, fan on | shape_change | 7 | 7 | 2.1494 | 1.0204 | 3.1501 | 0.0156 |
| hover 30 cm vs 50 cm, fan off | flow_rel_s | 8 | 4 | 0.9963 | 0.5467 | 1.4504 | 1.0 |
| hover 30 cm vs 50 cm, fan off | shape_change | 8 | 4 | 0.9993 | 0.5151 | 1.5446 | 1.0 |
