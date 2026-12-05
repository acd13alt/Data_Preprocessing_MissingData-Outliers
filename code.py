"""
Handling Missing Values and Outliers - Student Performance Dataset
Methods: mean / median imputation, linear interpolation,
         z-score and modified z-score outlier detection.
Run:  python student_data_cleaning.py
(keep student_performance_dirty.csv in the same folder)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

NUM = ["age", "attendance_pct", "study_hours_per_week",
       "assignment_score", "midterm_score", "final_score"]
FEATURES = ["attendance_pct", "study_hours_per_week",
            "assignment_score", "midterm_score"]


# ---------------------------------------------------------------
# 1. Load and tidy the data
# ---------------------------------------------------------------
df = pd.read_csv("student_performance_dirty.csv")
print("Rows in file          :", len(df))

df = df.drop_duplicates().reset_index(drop=True)
print("Rows after duplicates :", len(df))

# fix inconsistent branch labels: 'cse', 'C.S.E', ' ECE' -> 'CSE', 'ECE'
df["branch"] = (df["branch"].str.strip().str.upper()
                .str.replace(".", "", regex=False))

print("\nMissing values per column:")
print(df.isna().sum()[df.isna().sum() > 0])


# ---------------------------------------------------------------
# 2. Outlier detection
# ---------------------------------------------------------------
def z_score(s):
    """Z = (x - mean) / std"""
    return (s - s.mean()) / s.std(ddof=0)


def modified_z_score(s):
    """M = 0.6745 * (x - median) / MAD"""
    median = s.median()
    mad = (s - median).abs().median()
    return 0.6745 * (s - median) / mad


def find_outliers(data, method):
    """Return a True/False table: True = outlier."""
    mask = pd.DataFrame(False, index=data.index, columns=NUM)
    for col in NUM:
        if method == "z":
            mask[col] = z_score(data[col]).abs() > 3
        else:
            mask[col] = modified_z_score(data[col]).abs() > 3.5
    return mask


out_z = find_outliers(df, "z")
out_m = find_outliers(df, "m")

print("\nOutliers found      Z-score   Modified Z")
for col in NUM:
    print(f"{col:<22}{out_z[col].sum():>5}{out_m[col].sum():>11}")

print("\nOutlier details:")
for col in NUM:
    for i in df.index[out_z[col] | out_m[col]]:
        print(f"  {df.loc[i, 'student_id']}  {col:<22} value = {df.loc[i, col]:>7.1f}"
              f"   Z = {z_score(df[col])[i]:>6.2f}   M = {modified_z_score(df[col])[i]:>7.2f}")


# ---------------------------------------------------------------
# 3. Missing value handling
# ---------------------------------------------------------------
def fill_missing(data, how):
    data = data.copy()
    for col in NUM:
        if how == "mean":
            data[col] = data[col].fillna(data[col].mean())
        elif how == "median":
            data[col] = data[col].fillna(data[col].median())
        elif how == "interpolate":
            data[col] = data[col].interpolate(method="linear", limit_direction="both")
    for col in ["gender", "internet_access"]:           # categorical -> mode
        data[col] = data[col].fillna(data[col].mode()[0])
    return data


def remove_outliers(data, mask):
    """Set outliers to NaN so they get filled like missing values."""
    data = data.copy()
    for col in NUM:
        data.loc[mask[col], col] = np.nan
    return data


# ---------------------------------------------------------------
# 4. Build the pipelines
# ---------------------------------------------------------------
pipelines = {
    "P0 Drop rows with NaN":          df.dropna(),
    "P1 Mean imputation":             fill_missing(df, "mean"),
    "P2 Median imputation":           fill_missing(df, "median"),
    "P3 Linear interpolation":        fill_missing(df, "interpolate"),
    "P4 Z-score + mean":              fill_missing(remove_outliers(df, out_z), "mean"),
    "P5 Modified Z + median":         fill_missing(remove_outliers(df, out_m), "median"),
    "P6 Modified Z + interpolation":  fill_missing(remove_outliers(df, out_m), "interpolate"),
}


# ---------------------------------------------------------------
# 5. Compare the pipelines
# ---------------------------------------------------------------
def r_squared(data):
    """R-squared of a linear regression: final_score ~ FEATURES"""
    d = data[FEATURES + ["final_score"]].dropna()
    X = np.column_stack([np.ones(len(d)), d[FEATURES].values])
    y = d["final_score"].values
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ beta) ** 2).sum() / ((y - y.mean()) ** 2).sum()


print("\n" + "=" * 86)
print(f"{'Pipeline':<32}{'n':>4}{'MidStd':>9}{'FinStd':>9}{'Skew':>8}{'Corr':>8}{'R2':>8}")
print("=" * 86)
for name, d in pipelines.items():
    corr = d["study_hours_per_week"].corr(d["final_score"])
    print(f"{name:<32}{len(d):>4}{d['midterm_score'].std():>9.2f}"
          f"{d['final_score'].std():>9.2f}{d['final_score'].skew():>8.2f}"
          f"{corr:>8.2f}{r_squared(d):>8.3f}")
print("MidStd = midterm std, FinStd = final std, Corr = corr(study hours, final score)")


# ---------------------------------------------------------------
# 6. Save the cleaned data and plots (best pipeline = P5)
# ---------------------------------------------------------------
clean = pipelines["P5 Modified Z + median"]
clean.to_csv("student_performance_clean.csv", index=False)

fig, axes = plt.subplots(2, 3, figsize=(11, 6))
for ax, col in zip(axes.ravel(), NUM):
    ax.boxplot([df[col].dropna(), clean[col]])
    ax.set_xticklabels(["Raw", "Cleaned"])
    ax.set_title(col, fontsize=9)
plt.suptitle("Box plots before and after cleaning")
plt.tight_layout()
plt.savefig("boxplots.png", dpi=150)

print("\nSaved: student_performance_clean.csv, boxplots.png")
