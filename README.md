# Netflix-Style Intelligence: Grouping TV Shows Using Unsupervised Learning

An unsupervised machine learning project that segments **2,408 TV shows** from a streaming catalogue snapshot into natural groups using only structural metadata—without relying on manual genre tags or text descriptions.

## Project Overview

Streaming catalogues often contain thousands of untagged titles. This analysis explores whether purely numerical metadata can uncover meaningful show archetypes, compares two clustering algorithms (**K-Means** and **Ward Hierarchical Clustering**), and evaluates how actionable those segments are for content curation.

### Dataset & Features
* **Source:** `netflix_titles_row_data.csv` (7,787 total titles; filtered to **2,410 TV shows**, with **2,408 retained** after dropping 2 shows missing age ratings)
* **Engineered Features (Standardized via `StandardScaler`):**
  1. `seasons` — Number of seasons (median: `1.0`, max: `16.0`)
  2. `release_year` — Original release year
  3. `maturity` — Ordinal age rating scale (`0` = Kids, `1` = Parental Guidance, `2` = Teens, `3` = Adults/NR)
  4. `n_genres` — Count of listed genre categories
  5. `n_countries` — Count of production countries

---

## Methodology & Key Findings

### 1. Why Feature Scaling Matters
Running K-Means ($k=4$) on unscaled features causes `release_year` (values ~2,000) to dominate Euclidean distance, grouping shows almost strictly by release era (sizes: `1,785`, `518`, `95`, `10`). Standardizing all five features to mean `0` and standard deviation `1` ensures every attribute contributes equally.

### 2. K-Means Clustering ($k = 4$)
Evaluating inertia across $k = 1 \dots 8$ (`12,040` down to `3,936`) shows a smooth curve without a sharp elbow; **$k = 4$** was selected to balance simplicity with distinct structural separation:

| Group | Segment Name | Shows | Avg Seasons | Avg Release Year | Avg Maturity | Avg Genres | Avg Countries | Kids' TV Share |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Modern Teen & Adult Multi-Genre Shows | 1,586 | 1.4 | 2017.0 | 2.5 | 2.6 | 1.1 | 0.9% |
| **1** | Kids & Family Programming | 596 | 1.7 | 2016.0 | 0.5 | 1.6 | 1.1 | 58.9% |
| **2** | Long-Running Multi-Season Series | 160 | 6.3 | 2010.4 | 2.1 | 2.2 | 1.1 | 8.8% |
| **3** | International Co-Productions | 66 | 2.0 | 2013.9 | 1.2 | 2.0 | 3.5 | 51.5% |

* ![Elbow Curve for K-Means](Elbow%20Curve%20for%20K-Means%20(k%20=%201%20to%208).png)

### 3. Hierarchical Clustering & Method Agreement
* **Sample Dendrogram (40 shows):** Ward linkage produces a final merge height of **`9.38`** and sample cluster sizes of `[19, 11, 5, 5]`.
* **Full Catalogue Comparison:** Ward agglomerative clustering yields group sizes of `[1,167, 1,009, 167, 65]`.
  * **Strong Agreement:** `65` of the `66` shows in K-Means **Group 3 (International Co-Productions)** align directly with Ward Group 3.
  * **Fuzzy Boundary:** `454` shows from K-Means **Group 0** shift into Ward Group 1, showing a softer boundary between mainstream teen/adult titles and general family programming.
  * *![Ward Hierarchical Clustering Dendrogram](Ward%20Hierarchical%20Clustering%20Dendrogram%20(40%20Sampled%20TV%20Shows).png)

### 4. Feature Sensitivity & Catalogue Recommendation
* **Impact of `n_countries`:** Removing `n_countries` shifts K-Means group sizes from `[1,586, 596, 160, 66]` to `[1,594, 593, 162, 59]`, confirming that country count isolates multi-country co-productions.
* **Actionable Use Case:** Automatically populate a *"Binge-Worthy Multi-Season"* homepage shelf using **Group 2** (`160` shows averaging `6.3` seasons).
* **Limitation:** Because clustering relies solely on catalogue metadata, it cannot capture viewer watch time, audience ratings, or plot similarity.

---

## Repository Contents
* `Netflix_Style_Intelligence.ipynb` — Complete Google Colab notebook with data preparation, K-Means modeling, Ward dendrogram, cross-tabulation, and analysis
* `netflix_titles_row_data.csv` — Streaming catalogue dataset
* `problem stattement.pdf` — Project brief and evaluation specifications

## Tech Stack
* **Python** (`pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`)
  
* ![Elbow Curve for K-Means](Elbow%20Curve%20for%20K-Means%20(k%20=%201%20to%208).png)
  
*![Ward Hierarchical Clustering Dendrogram](Ward%20Hierarchical%20Clustering%20Dendrogram%20(40%20Sampled%20TV%20Shows).png)
