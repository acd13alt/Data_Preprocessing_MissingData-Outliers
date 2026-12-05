
"""
Data Preprocessing: Missing-Value Handling and Outlier Treatment
Dataset : student_performance_dirty.csv
Methods : Mean / Median imputation, Linear interpolation,
          Z-score and Modified Z-score outlier detection
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
NUM_COLS = ["age", "attendance_pct", "study_hours_per_week",
            "assignment_score", "midterm_score", "final_score"]
CAT_COLS = ["gender", "branch", "internet_access"]
FEATURES = ["attendance_pct", "study_hours_per_week",
            "assignment_score", "midterm_score"]
TARGET = "final_score"
Z_THRESH, MZ_THRESH = 3.0, 3.5
 
 
# ---------------------------------------------------------------- Step 1
def load_and_tidy(path):
    df = pd.read_csv(path)
    info = {"rows_raw": len(df), "duplicates": int(df.duplicated().sum())}
    df = df.drop_duplicates().reset_index(drop=True)
    # fix inconsistent category labels
    df["branch"] = (df["branch"].str.strip().str.upper()
                    .str.replace(".", "", regex=False))
    info["rows_after_dedup"] = len(df)
    info["branch_labels"] = sorted(df["branch"].unique().tolist())
    return df, info
 
 
# ---------------------------------------------------------------- Step 2
def zscore(s):
    return (s - s.mean()) / s.std(ddof=0)
 
 
def modified_zscore(s):
    med = s.median()
    mad = (s - med).abs().median()
    return 0.6745 * (s - med) / mad
 
 
def detect_outliers(df, method):
    mask = pd.DataFrame(False, index=df.index, columns=NUM_COLS)
    for c in NUM_COLS:
        s = df[c]
        sc = zscore(s) if method == "z" else modified_zscore(s)
        thr = Z_THRESH if method == "z" else MZ_THRESH
        mask[c] = sc.abs() > thr
    return mask
 
 
# ---------------------------------------------------------------- Step 3
def impute(df, numeric="mean"):
    out = df.copy()
    for c in NUM_COLS:
        if numeric == "mean":
            out[c] = out[c].fillna(out[c].mean())
        elif numeric == "median":
            out[c] = out[c].fillna(out[c].median())
        elif numeric == "interp":
            out[c] = out[c].interpolate(method="linear", limit_direction="both")
    for c in ["gender", "internet_access"]:
        out[c] = out[c].fillna(out[c].mode()[0])
    return out
 
 
def remove_outliers(df, mask):
    out = df.copy()
    for c in NUM_COLS:
        out.loc[mask[c], c] = np.nan
    return out
 
 
# ---------------------------------------------------------------- Step 4
def r_squared(df):
    d = df[FEATURES + [TARGET]].dropna()
    X = np.column_stack([np.ones(len(d)), d[FEATURES].values])
    y = d[TARGET].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    ss_res = ((y - X @ beta) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot
 
 
def summarise(name, df):
    row = {"Pipeline": name, "n": len(df)}
    for c in ["age", "attendance_pct", "study_hours_per_week", "midterm_score", "final_score"]:
        row[f"{c}_mean"] = df[c].mean()
        row[f"{c}_std"] = df[c].std()
    row["final_skew"] = df["final_score"].skew()
    row["corr_study_final"] = df["study_hours_per_week"].corr(df["final_score"])
    row["R2"] = r_squared(df)
    row["max_age"] = df["age"].max()
    row["max_attendance"] = df["attendance_pct"].max()
    row["min_attendance"] = df["attendance_pct"].min()
    return row
 
 
# ---------------------------------------------------------------- Main
if __name__ == "__main__":
    raw, info = load_and_tidy("student_performance_dirty.csv")
    results = {"info": info}
 
    missing = raw.isna().sum()
    results["missing"] = missing[missing > 0].to_dict()
    results["missing_total"] = int(missing.sum())
 
    # outlier detection on raw data
    mz_z = detect_outliers(raw, "z")
    mz_m = detect_outliers(raw, "m")
    results["outliers_z"] = mz_z.sum().to_dict()
    results["outliers_mz"] = mz_m.sum().to_dict()
    flag = []
    for c in NUM_COLS:
        for i in raw.index[mz_z[c] | mz_m[c]]:
            flag.append({"id": raw.loc[i, "student_id"], "col": c,
                         "value": float(raw.loc[i, c]),
                         "z": float(zscore(raw[c])[i]),
                         "mz": float(modified_zscore(raw[c])[i]),
                         "by_z": bool(mz_z.loc[i, c]), "by_mz": bool(mz_m.loc[i, c])})
    results["flagged"] = flag
 
    # preprocessing pipelines
    P = {}
    P["P0 Raw, drop missing rows"] = raw.dropna()
    P["P1 Mean imputation"] = impute(raw, "mean")
    P["P2 Median imputation"] = impute(raw, "median")
    P["P3 Linear interpolation"] = impute(raw, "interp")
    P["P4 Z-score removal + mean imp."] = impute(remove_outliers(raw, mz_z), "mean")
    P["P5 Mod. Z removal + median imp."] = impute(remove_outliers(raw, mz_m), "median")
    P["P6 Mod. Z removal + interpolation"] = impute(remove_outliers(raw, mz_m), "interp")
 
    table = pd.DataFrame([summarise(k, v) for k, v in P.items()])
    results["table"] = table.round(3).to_dict(orient="records")
    table.round(3).to_csv("comparison_table.csv", index=False)
 
    final = P["P5 Mod. Z removal + median imp."]
    final.to_csv("student_performance_clean.csv", index=False)
 
    # ---- plots
    fig, ax = plt.subplots(2, 3, figsize=(11, 6))
    for a, c in zip(ax.ravel(), NUM_COLS):
        a.boxplot([raw[c].dropna(), final[c]], tick_labels=["Raw", "Cleaned"])
        a.set_title(c, fontsize=9)
    plt.suptitle("Box plots before and after preprocessing")
    plt.tight_layout(); plt.savefig("fig_boxplots.png", dpi=150); plt.close()
 
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, c in zip(ax, ["midterm_score", "final_score"]):
        a.hist(raw[c].dropna(), bins=20, alpha=.6, label="Raw")
        a.hist(final[c], bins=20, alpha=.6, label="Cleaned")
        a.set_title(c); a.legend()
    plt.tight_layout(); plt.savefig("fig_hist.png", dpi=150); plt.close()
 
    fig, a = plt.subplots(figsize=(6.2, 4))
    a.bar(range(len(table)), table["R2"], color="#2E5C8A")
    a.set_xticks(range(len(table)))
    a.set_xticklabels([f"P{i}" for i in range(len(table))])
    a.set_ylabel("R-squared"); a.set_title("Regression fit by pipeline")
    plt.tight_layout(); plt.savefig("fig_r2.png", dpi=150); plt.close()
 
    json.dump(results, open("results.json", "w"), indent=1, default=float)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(json.dumps({k: results[k] for k in ["info","missing","missing_total","outliers_z","outliers_mz"]}, indent=1, default=float))
    print(pd.DataFrame(flag).round(2).to_string())
    print(table.round(2).T.to_string())
 

