# Data_Preprocessing_MissingData-Outliers
# Student Performance Data Preprocessing

Handling missing values and outliers in a student performance dataset, and measuring how each preprocessing choice changes the data and the analysis built on it.

---

## 1. Aim

- Handle missing values using mean imputation, median imputation and linear interpolation.
- Identify and handle outliers using the z-score and the modified z-score.
- Discuss how each preprocessing technique affects the dataset and later analysis.

## 2. Files

| File | Description |
|---|---|
| `student_performance_dirty.csv` | Input data: 81 rows, 10 columns, with missing values, outliers, a duplicate row and inconsistent labels |
| `preprocessing.py` | Python program that runs the whole experiment |
| `student_performance_clean.csv` | Output: cleaned dataset (pipeline P5) |
| `comparison_table.csv` | Statistics for all seven pipelines |
| `fig_boxplots.png`, `fig_hist.png`, `fig_r2.png` | Figures produced by the program |
| `Data_Preprocessing_Report.docx` | Full lab report (aim, apparatus, theory, methodology, program, observation, result) |

## 3. How to run

Requirements: Python 3.9+ with `pandas`, `numpy` and `matplotlib`.

```bash
pip install pandas numpy matplotlib
python preprocessing.py
```

Keep `preprocessing.py` and `student_performance_dirty.csv` in the same folder. The script prints a summary and writes the cleaned CSV, the comparison table, the figures and `results.json`.

## 4. Dataset

| Column | Type | Notes |
|---|---|---|
| `student_id` | text | S1001 to S1080 |
| `gender`, `branch`, `internet_access` | categorical | `branch` has inconsistent labels (`cse`, `C.S.E`, ` ECE`) |
| `age`, `attendance_pct`, `study_hours_per_week` | numeric | |
| `assignment_score`, `midterm_score`, `final_score` | numeric | |

**Problems built into the data (synthetic):**

- **Duplicates:** 1 exact duplicate row, leaving 80 students.
- **Missing values:** 35 cells across 8 columns.
- **Outliers:** 9 values, listed in section 6.2.

## 5. Methods

### Missing values

| Method | Idea | Strength | Weakness |
|---|---|---|---|
| Mean imputation | Fill with the column mean | Keeps the mean | Shrinks variance, pulled by outliers |
| Median imputation | Fill with the column median | Robust to outliers | Still shrinks variance |
| Linear interpolation | Fill on the line between neighbouring values | Good for ordered data | Rows here are ordered only by ID, so it adds noise |

Categorical columns (`gender`, `internet_access`) are filled with the mode in every pipeline.

### Outlier detection

| Method | Formula | Flag when |
|---|---|---|
| Z-score | `Z = (x - mean) / std` | `\|Z\| > 3` |
| Modified z-score | `M = 0.6745 (x - median) / MAD` | `\|M\| > 3.5` |

The z-score depends on the mean and standard deviation, which outliers distort, so one extreme value can hide others (masking). The modified z-score uses the median and MAD, which barely move.

Flagged values are set to missing and then imputed together with the genuinely missing cells. Detection always comes before imputation.

### Pipelines compared

| ID | Treatment |
|---|---|
| P0 | No cleaning, drop rows with missing values |
| P1 | Mean imputation |
| P2 | Median imputation |
| P3 | Linear interpolation |
| P4 | Z-score outlier removal, then mean imputation |
| P5 | Modified z-score outlier removal, then median imputation |
| P6 | Modified z-score outlier removal, then linear interpolation |

Each pipeline is judged on mean, standard deviation and skewness, the correlation between study hours and final score, and the R² of a linear regression predicting `final_score` from attendance, study hours, assignment score and midterm score.

## 6. Results

### 6.1 Missing values

| Column | Missing |
|---|---|
| gender | 3 |
| age | 4 |
| attendance_pct | 6 |
| study_hours_per_week | 5 |
| assignment_score | 5 |
| midterm_score | 6 |
| final_score | 2 |
| internet_access | 4 |
| **Total** | **35** |

### 6.2 Outliers flagged

| Student | Column | Value | Z | Modified Z | Flagged by Z | Flagged by modified Z |
|---|---|---|---|---|---|---|
| S1008 | age | 150 | 8.57 | 87.68 | Yes | Yes |
| S1020 | age | 5 | -1.11 | -10.12 | **No** | Yes |
| S1013 | attendance_pct | 250 | 6.75 | 14.11 | Yes | Yes |
| S1034 | attendance_pct | -20 | -4.05 | -8.24 | Yes | Yes |
| S1026 | study_hours_per_week | 120 | 7.86 | 23.17 | Yes | Yes |
| S1061 | assignment_score | -15 | -5.59 | -8.23 | Yes | Yes |
| S1042 | midterm_score | 999 | 8.48 | 60.06 | Yes | Yes |
| S1004 | final_score | 2 | -3.77 | -7.98 | Yes | Yes |
| S1071 | final_score | 185 | 6.59 | 14.46 | Yes | Yes |

The z-score missed the age of 5 because the age of 150 inflates the standard deviation. The modified z-score caught it.

### 6.3 Pipeline comparison

| Pipeline | n | Midterm std | Final std | Final skew | Corr(study, final) | R² |
|---|---|---|---|---|---|---|
| P0 drop rows | 50 | 14.56 | 18.89 | 4.895 | 0.305 | 0.115 |
| P1 mean | 80 | 105.00 | 17.55 | 3.108 | -0.052 | 0.005 |
| P2 median | 80 | 105.05 | 17.56 | 3.114 | -0.051 | 0.005 |
| P3 interpolation | 80 | 105.08 | 17.58 | 3.102 | -0.049 | 0.005 |
| P4 z-score + mean | 80 | 13.30 | 8.94 | 0.390 | 0.507 | 0.589 |
| **P5 modified z + median** | 80 | 13.31 | 8.95 | 0.404 | 0.508 | **0.592** |
| P6 modified z + interpolation | 80 | 13.57 | 9.11 | 0.331 | 0.518 | 0.547 |

Age standard deviation after cleaning: 2.13 for P4 (the age of 5 stayed in) against 1.30 for P5.

![Box plots before and after](fig_boxplots.png)
![Histograms](fig_hist.png)
![R-squared by pipeline](fig_r2.png)

## 7. Discussion

1. **Outliers matter more than the imputation method.** P1, P2 and P3 behave almost identically, and all are badly distorted. A single midterm score of 999 pushes its standard deviation from about 13 to 105.
2. **Outliers hide real relationships.** The study-hours correlation is -0.05 with outliers left in and 0.51 after cleaning. Regression R² goes from 0.005 to 0.59.
3. **Dropping rows is not a fix.** P0 loses 30 of 80 students (38%) and its R² is still only 0.115.
4. **The modified z-score is more reliable here.** It found all 9 outliers. The z-score found 8 and left the age of 5 in place.
5. **Interpolation does not suit this data.** P6 has a lower R² (0.547) than P5 (0.592) because neighbouring student IDs have no real relationship. Use interpolation for time series.
6. **Order matters.** Detect and treat outliers first, then impute. Otherwise the outliers contaminate the means used for imputation.

## 8. Conclusion

The modified z-score with median imputation (P5) is the most reliable pipeline in this experiment. It keeps all 80 records, finds every planted outlier and restores the underlying relationships in the data.

## 9. Limitations

- The data is synthetic with errors inserted on purpose, so the effect sizes are larger than they would be on real data.
- Real outliers should be checked against domain knowledge before being treated as errors. An age of 5 is certainly invalid here, but an unusual yet plausible value (such as 0 study hours, which neither method flagged) may be genuine.
- R² is computed on the same data used to fit the model and is used only to compare pipelines.
