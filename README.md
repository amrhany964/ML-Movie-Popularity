# 🎬 Movie Popularity Prediction

> A machine learning project that predicts movie popularity scores using a comprehensive preprocessing pipeline and multiple regression & classification models.


**Members:**
- Amr Hany
- Ahmed Atta
- Mariam Sherif
- Malak Wael
- Menna Yasser
- Farida Waleed
--- 
Facualty Of Computer and information science Ain Shams University

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Pipeline Summary](#pipeline-summary)
- [Models](#models)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)

---

## Project Overview

This project predicts how popular a movie will be based on structured metadata. Raw movie data is messy — it has missing values, wrong formats, extreme numbers, and columns that ML models cannot understand. This project tackles all of that through a 17-step preprocessing pipeline before training regression and classification models.

**Target Variable:** `popularity` — a continuous score (regression) or popularity tier (classification)

---

## Pipeline Summary

The preprocessing pipeline consists of 17 steps:

| # | Step | What It Does |
|---|------|-------------|
| 1 | **Fix Column Types** | Converts `release_date` to datetime, `theatrical` to int, `adult` text to 0/1 |
| 2 | **OMDB API Enrichment** | Fills missing release dates by querying the OMDB API using IMDb IDs |
| 3 | **Clip Runtime** | Clips runtime to [3, 300] minutes to remove corrupt/impossible values |
| 4 | **Feature Engineering** | Creates 8 new features from existing columns (see table below) |
| 5 | **Handle Missing Values** | Drops columns with >50% missing; drops rows with <1% key fields missing |
| 6 | **Drop High-Cardinality Text** | Removes `overview`, `original_title`, `id`, `title`, `poster_path` |
| 7 | **TF-IDF on Overview** | Extracts 20 keyword features from plot descriptions before dropping the column |
| 8 | **Label Encode `quality`** | Encodes ordered quality categories as 0–4 |
| 9 | **Remove Impossible Records** | Drops rows where `status` and `release_date` logically contradict each other |
| 10 | **One-Hot Encode Language** | Keeps top 5 languages + "other", applies one-hot encoding |
| 11 | **Multi-Label Encode Genres** | Binary encodes top 5 genres/spoken languages + "other" column |
| 12 | **Countries → Count** | Replaces `production_countries` with `num_countries` |
| 13 | **Log Transform** | Applies `log1p` to `vote_count`, `weighted_rating`, `runtime_votes` |
| 14 | **Clip Popularity Outliers** | Clips target variable to the 5th–95th percentile range |
| 15 | **Remove Correlated Features** | Drops features with correlation > 0.9 to avoid redundancy |
| 16 | **Remove Low-Variance Features** | Uses `VarianceThreshold(0.01)` to remove near-constant columns |
| 17 | **Train/Test Split + Scaling** | 80/20 split, then `StandardScaler` fitted only on training data |

### Engineered Features

| Feature | How It's Made | Why It's Useful |
|---------|--------------|----------------|
| `year` | Extracted from `release_date` | Newer films tend to have higher digital popularity |
| `month` | Extracted from `release_date` | Release timing affects audience numbers |
| `is_summer` | 1 if month ∈ {June, July, August} | Summer is the biggest movie season |
| `is_holiday` | 1 if month ∈ {November, December} | Holiday releases attract huge audiences |
| `weighted_rating` | `vote_average × vote_count` | Combines quality and audience size |
| `vote_tier` | `vote_count` split into 5 equal groups | Groups movies by audience engagement level |
| `runtime_per_vote` | `runtime ÷ (vote_count + 1)` | Audience engagement per minute of film |
| `runtime_votes` | `runtime × vote_count` | Total "watch-time" generated across all voters |

---

## Models

### Milestone 1 — Regression

| Model | Train MSE | Train R² | Test MSE | Test R² |
|-------|-----------|----------|----------|---------|
| **XGBoost** | 0.2001 | 76.78% | 0.205 | 76.12% |
| **Linear Regression** | 0.286 | 66.73% | 0.288 | 66.48% |
| **Ridge Regression** | 0.286 | 66.73% | 0.288 | 66.48% |

XGBoost cross-validation mean R² (5-fold): **76.29%**

### Milestone 2 — Classification

Classification target: popularity tier (encoded with `LabelEncoder`).  
Hyperparameter tuning upgraded from `RandomizedSearchCV` → **Optuna**.

| Model | Accuracy | Notes |
|-------|----------|-------|
| **XGBoost** | 84.78% |  tuned with Optuna |
| **Logistic Regression** | 83.68% | Best CV F1: 69.12% with C=6.49 |
| **Naive Bayes** | 74.84% | Assumes feature independence — too simplistic here |

> **Evaluation metric:** F1 score (not accuracy) — the dataset is imbalanced, so accuracy alone would be misleading.

---

## Results

- **Best overall model:** XGBoost — handles complex non-linear relationships between features effectively.
- **Logistic Regression** performed well but cannot capture the non-linear boundaries between popularity classes.
- **Naive Bayes** underperformed because movie features are correlated, violating its independence assumption.

---

## Technologies Used

```
Python 3.4
pandas · numpy · scikit-learn · xgboost
matplotlib · seaborn
requests (OMDB API)
optuna (hyperparameter tuning)
```

---

## Project Structure

```
📦 movie-popularity-prediction
 ┣ 📓 Milestone1.ipynb          # Preprocessing pipeline + regression models
 ┣ 📓 Milestone2.ipynb          # Classification models + Optuna tuning
 ┣ 📄 Movie_Pop_Report_Final.pdf # Full preprocessing & modelling report
 ┗ 📄 README.md
```

---

## How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-amrhany964/ML-Movie-Popularity.git
   cd ML-Movie-Popularity
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn requests optuna
   ```

3. **Add your dataset**  
   Dataset is here==>


> **Note:** Step 2 of the pipeline uses the OMDB API to fill missing dates. You may need a free API key from [omdbapi.com](https://www.omdbapi.com/) and set it in the notebook.
