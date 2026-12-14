from pathlib import Path
import pandas as pd

REQUIRED = {
    "employee_id", "age", "department", "job_role", "years_at_company",
    "monthly_salary_inr", "job_satisfaction", "overtime",
    "years_since_promotion", "commute_minutes", "performance_rating", "attrition"
}

def load_employee_data(path):
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    numeric = ["age", "years_at_company", "monthly_salary_inr", "job_satisfaction",
               "years_since_promotion", "commute_minutes", "performance_rating"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["employee_id", *numeric, "department", "attrition"]).copy()
    df = df.drop_duplicates(subset=["employee_id"])
    df["attrition"] = df["attrition"].astype(str).str.strip().str.title()
    df = df[df["attrition"].isin(["Yes", "No"])]
    return df
