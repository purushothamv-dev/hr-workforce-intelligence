import pandas as pd
from src.analytics import workforce_kpis, attrition_by_department

def fixture_df():
    return pd.DataFrame({
        "employee_id": ["E1", "E2", "E3"],
        "department": ["Sales", "Sales", "HR"],
        "monthly_salary_inr": [30000, 40000, 50000],
        "job_satisfaction": [4.0, 2.0, 3.0],
        "attrition": ["No", "Yes", "No"]
    })

def test_workforce_kpis():
    result = workforce_kpis(fixture_df())
    assert result["employees"] == 3
    assert round(result["attrition_rate"], 2) == 33.33
    assert result["average_salary"] == 40000

def test_department_attrition_rate():
    result = attrition_by_department(fixture_df())
    sales = result[result["department"] == "Sales"].iloc[0]
    assert sales["attrition_rate"] == 50
