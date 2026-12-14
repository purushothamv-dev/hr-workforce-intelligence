import pandas as pd

def workforce_kpis(df):
    total = len(df)
    leavers = int((df["attrition"] == "Yes").sum())
    return {
        "employees": total,
        "attrition_rate": (leavers / total * 100) if total else 0.0,
        "average_salary": float(df["monthly_salary_inr"].mean()) if total else 0.0,
        "average_satisfaction": float(df["job_satisfaction"].mean()) if total else 0.0,
    }

def attrition_by_department(df):
    return (df.assign(left=df["attrition"].eq("Yes"))
              .groupby("department", as_index=False)
              .agg(employees=("employee_id", "count"), leavers=("left", "sum"))
              .assign(attrition_rate=lambda x: x["leavers"] / x["employees"] * 100)
              .sort_values("attrition_rate", ascending=False))

def salary_by_department(df):
    return df.groupby("department", as_index=False)["monthly_salary_inr"].mean()
