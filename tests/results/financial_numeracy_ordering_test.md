# Financial Numeracy Ordering Test — CLS (JEPA)

Weights: `_test_jepa_weights.pt`

- **Hard**: d(l,m) < d(l,h) AND d(m,h) < d(l,h)
- **Soft**: avg(d(l,m), d(m,h)) < d(l,h)

## Results

| Metric | l->m | m->h | l->h | |
|---|---|---|---|---|
| Revenue | 0.0540 | 0.0703 | 0.1111 | **HARD** |
| EBITDA | 0.1959 | 0.1967 | 0.1216 | - |
| Total debt | 0.0847 | 0.0978 | 0.0992 | **HARD** |
| Liquidity | 0.1650 | 0.1431 | 0.1102 | - |
| Interest expense | 0.6354 | 0.7224 | 0.9765 | **HARD** |
| R&D spend | 0.0689 | 0.0847 | 0.0482 | - |
| Operating cash flow | 0.1011 | 0.1623 | 0.1138 | - |
| Total assets | 0.0940 | 0.0653 | 0.1226 | **HARD** |
| Capital returned | 1.1054 | 0.9924 | 0.8605 | - |
| Gross profit | 0.3321 | 0.0652 | 0.4545 | **HARD** |
| Capex | 0.1793 | 0.0599 | 0.1995 | **HARD** |
| Goodwill | 0.0859 | 0.0555 | 0.0406 | - |
| SGA expense | 0.1134 | 0.1141 | 0.0419 | - |
| Net income | 0.0497 | 0.0953 | 0.1585 | **HARD** |
| EBITDA margin | 0.2232 | 0.2604 | 0.3416 | **HARD** |
| Net margin | 0.2753 | 0.1836 | 0.0372 | - |
| Revenue growth % | 0.0201 | 0.0219 | 0.0109 | - |
| Revenue decline % | 0.0424 | 0.0513 | 0.0399 | - |
| Dividend yield | 0.0300 | 0.0397 | 0.0769 | **HARD** |
| Debt-to-equity | 0.2764 | 0.4529 | 0.2267 | - |
| P/E ratio | 0.1095 | 0.0816 | 0.2450 | **HARD** |
| Current ratio | 1.3401 | 1.2263 | 0.0962 | - |
| EPS | 0.2087 | 0.6721 | 0.7372 | **HARD** |
| Book value/share | 0.9521 | 0.0479 | 0.9496 | soft |
| Headcount | 0.1263 | 0.0855 | 0.1784 | **HARD** |
| Tbl: income stmt | 0.2581 | 0.3589 | 0.2519 | - |
| Tbl: balance sheet | 0.0854 | 0.0237 | 0.0986 | **HARD** |
| Tbl: cash flow | 0.6762 | 0.0641 | 0.5351 | soft |
| Tbl: per share | 0.7461 | 0.6553 | 0.2032 | - |

## Summary

| | Count |
|---|---|
| **HARD** | 13/29 |
| **SOFT** | 15/29 |
