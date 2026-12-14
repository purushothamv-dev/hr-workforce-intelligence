from pathlib import Path
import streamlit as st
import plotly.express as px
import pandas as pd

from src.data import load_employee_data
from src.analytics import workforce_kpis, attrition_by_department, salary_by_department
from src.model import train_attrition_model

ROOT = Path(__file__).parent
st.set_page_config(page_title="HR Workforce Intelligence", page_icon="👥", layout="wide")
st.title("👥 HR Workforce Intelligence")
st.caption("A workforce analytics demo for exploring employee trends and attrition patterns.")

@st.cache_data
def get_data():
    return load_employee_data(ROOT / "data" / "employee_workforce.csv")

df = get_data()
with st.sidebar:
    st.header("Explore workforce")
    dept_options = sorted(df["department"].unique())
    selected_depts = st.multiselect("Departments", dept_options, default=dept_options)
    overtime_options = sorted(df["overtime"].unique())
    selected_overtime = st.multiselect("Overtime", overtime_options, default=overtime_options)
    st.caption("Filters apply to dashboard analytics. Model training uses the full demo dataset.")

view = df[df.department.isin(selected_depts) & df.overtime.isin(selected_overtime)]
k = workforce_kpis(view)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Employees", f"{k['employees']:,}")
c2.metric("Attrition rate", f"{k['attrition_rate']:.1f}%")
c3.metric("Avg. monthly salary", f"₹{k['average_salary']:,.0f}")
c4.metric("Avg. job satisfaction", f"{k['average_satisfaction']:.2f}/5")

left, right = st.columns(2)
with left:
    st.subheader("Attrition by department")
    dept = attrition_by_department(view)
    st.plotly_chart(px.bar(dept, x="department", y="attrition_rate", color="attrition_rate",
                           labels={"attrition_rate": "Attrition rate (%)"}), use_container_width=True)
with right:
    st.subheader("Average salary by department")
    salary = salary_by_department(view)
    st.plotly_chart(px.bar(salary, x="department", y="monthly_salary_inr",
                           labels={"monthly_salary_inr": "Average monthly salary (₹)"}), use_container_width=True)

st.subheader("Job satisfaction distribution")
st.plotly_chart(px.histogram(view, x="job_satisfaction", color="attrition",
                              barmode="overlay", nbins=12), use_container_width=True)

st.subheader("Employee data explorer")
st.dataframe(view, use_container_width=True, hide_index=True)

st.subheader("Attrition prediction model")
st.write("Train a baseline Logistic Regression model and review holdout metrics.")
if st.button("Train model", type="primary"):
    try:
        model, metrics = train_attrition_model(df)
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        b.metric("Precision", f"{metrics['precision']:.1%}")
        c.metric("Recall", f"{metrics['recall']:.1%}")
        d.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        st.info("Demo model only. Do not use this score to make employment decisions. Validate carefully for fairness, privacy, and job-related relevance before any real-world use.")
    except ValueError as exc:
        st.error(str(exc))

st.caption("Demo data: 800 synthetic employee records. No real employee information is included.")
