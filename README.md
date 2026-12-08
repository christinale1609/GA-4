# Estimating Neighbourhood Income from Housing Data

RSM8413 Machine Learning Analytics, Group Assignment 4 (Team 15), Rotman School of Management, Fall 2026.

A Canadian bank's branch and mortgage strategy team wants current income estimates for every census tract. Census income comes out every five years, but housing data is refreshed far more often. This project uses 2021 Statistics Canada census tract data to:

1. **Segment** 5,245 census tracts into five neighbourhood types with k-means, then compare them with BIRCH
2. **Predict** median household income for 855 test tracts using segmented kNN and decision tree models

## Files

| File | What it is |
|---|---|
| `Team15_Assignment4.ipynb` | All code, from data checks to the final predictions |
| `CensusCanada2021Training.csv` | 5,371 tracts with median household income |
| `CensusCanada2021Test.csv` | 855 tracts without income |
| `Team15predictions.txt` | 855 predicted incomes, one per line, no header |
| `requirements.txt` | Python packages used |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Team15_Assignment4.ipynb
```

Then **Kernel > Restart & Run All**. The notebook reads both CSVs from its own folder and rewrites `Team15predictions.txt`. A full run takes under a minute on a laptop.

## Approach in brief

* **Data prep:** dropped 126 tracts with no income (empty or tiny tracts), removed two duplicate total columns, and turned raw counts into shares of households. Shares track income far better than counts (owner share r = 0.76 vs owner count r = 0.36).
* **Part One:** k-means on household size, ownership, apartment share, housing age and income. Elbow and silhouette point to k = 5: Urban Renters, Older Core, Post-war Suburbs, 80s-90s Suburbs and New-Build Suburbs. BIRCH puts 80% of tracts in the same type.
* **Part Two:** the same housing traits without income. Forward selection picks 6 variables for kNN (CV MAE drops from $8,813 with all 17 to $7,994). Silhouette is flat at about 0.28 from 2 to 7 segments, so prediction accuracy picks 2 segments (mostly renters vs mostly owners). kNN and decision trees are each tried three ways (no segments, segment inputs, one model per segment), tuned with 5-fold CV on mean absolute error.

## Results (validation split, 1,049 tracts)

| Model | CV MAE | Validation MAE |
|---|---|---|
| Blend: 80% per-segment kNN + 20% per-segment decision tree | $7,895 | $7,663 |
| kNN, one model per segment | $7,969 | $7,812 |
| kNN, no segments (benchmark) | $7,994 | $7,815 |
| Decision tree, one model per segment | $8,842 | $8,302 |
| Guessing the median for every tract | $18,594 | $19,194 |

The blend is the recommended model and produces `Team15predictions.txt`.

## Data

Census tract extract from Statistics Canada, 2021 Census of Population, as provided for the course.
