# Country Clustering with Hierarchical Clustering

Groups 167 countries into development tiers using hierarchical (Ward) clustering,
to show which countries are most alike and which most need aid.
The script also shows where Nigeria falls and which countries are its closest peers.

## Dataset
Kaggle: "Unsupervised Learning on Country Data"
https://www.kaggle.com/datasets/rohan0301/unsupervised-learning-on-country-data

Extract the zip and put `Country-data.csv` in the `data/` folder.
(`data-dictionary.csv` is optional; it explains each column.)

## Project structure
```
country-clustering/
├── data/                  <- put Country-data.csv here
├── outputs/               <- results are saved here
├── country_clustering.py  <- main script
├── requirements.txt
└── README.md
```

## How to run
```
pip install -r requirements.txt
python country_clustering.py
```
(On Windows, use `py` if `python` is not recognized. On Mac, use `pip3` and `python3`.)

## Outputs (in outputs/)
- `dendrogram.png`    - the merge tree of all countries
- `clusters_pca.png`  - 2D map of the tiers, with Nigeria circled
- `country_tiers.csv` - every country with its assigned tier

## Method
1. Log-transform skewed columns (income, gdpp, child_mort, inflation)
2. Standardize all features
3. Ward hierarchical clustering + dendrogram
4. Choose number of tiers (3-8) with the silhouette score
5. Rank tiers by child mortality and income; visualize with PCA

Change `FOCUS_COUNTRY` in the script to examine a different country.