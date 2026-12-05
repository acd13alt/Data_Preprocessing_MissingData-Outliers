# Data_Preprocessing_MissingData-Outliers
# Student Performance Data Preprocessing

# Handling Missing Values and Outliers

Student performance dataset | CSD3009, VIT Bhopal

## Aim

Clean a student performance dataset by handling missing values and outliers, and study how each technique changes the data and the analysis.

## Files

- `student_performance_dirty.csv`: input data (81 rows, 10 columns)
- `preprocessing.py`: the full Python program
- `student_performance_clean.csv`: cleaned output
- `comparison_table.csv`: statistics for all pipelines
- `Data_Preprocessing_Report_Short.docx`: short report
- `Data_Preprocessing_Report.docx`: detailed report

## How to run

```bash
pip install pandas numpy matplotlib
python preprocessing.py
```

Keep `preprocessing.py` and `student_performance_dirty.csv` in the same folder.

## Methods

- **Mean / median imputation:** fill a missing value with the column mean or median.
- **Linear interpolation:** fill a missing value on the line between its two neighbours.
- **Z-score:** `Z = (x - mean) / std`. Outlier if `|Z| > 3`.
- **Modified z-score:** `M = 0.6745 (x - median) / MAD`. Outlier if `|M| > 3.5`.

Outliers are detected first, set to missing, and then imputed together with the genuinely missing values.

## Data problems

- 1 duplicate row (80 students remain)
- 35 missing cells in 8 columns
- 9 outliers, such as age 150, attendance 250% and a midterm score of 999
- Inconsistent branch labels (`cse`, `C.S.E`, ` ECE`)

## Results

- The z-score found 8 of the 9 outliers. It missed an age of 5 (z = -1.11) because the age of 150 inflated the standard deviation. The modified z-score found all 9.
- With outliers left in, the midterm standard deviation was about 105. After cleaning it was 13.3.
- Correlation of study hours with final score: -0.05 with outliers, 0.51 after cleaning.
- Regression R²: 0.005 with outliers, 0.59 after cleaning.
- Dropping incomplete rows lost 30 of 80 students and gave R² of only 0.115.
- Interpolation gave R² of 0.55, lower than median imputation (0.59), because the rows are not in time order.

## Conclusion

Detect outliers first, then impute. Modified z-score removal with median imputation was the most reliable method here. Outliers affected the results far more than the choice of imputation method.

## Note

The data is synthetic, with errors added on purpose, so the effects are larger than they would be on real data.
