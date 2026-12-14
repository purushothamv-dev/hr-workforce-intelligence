
# Project 008 — HR Workforce Intelligence

An interactive workforce analytics application that explores employee composition, salary patterns, job satisfaction and attrition trends. It includes a baseline machine-learning model for educational analysis.

## Features
- Workforce KPIs: employee count, attrition rate, average monthly salary and satisfaction.
- Department and overtime filters.
- Attrition rate by department.
- Average salary comparisons.
- Job satisfaction distribution.
- Employee data explorer.
- Logistic Regression baseline with accuracy, precision, recall and ROC-AUC metrics.
- Input validation and unit tests.

## Technology
Python, Pandas, Streamlit, Plotly, scikit-learn and pytest.

## Dataset
`data/employee_workforce.csv` contains 800 synthetic employee records generated for this portfolio project. It contains no real employee data.

## Run locally (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Run tests
```powershell
pytest -q
```

## Important responsible-use note
This dataset is synthetic and the model is a learning demonstration. Attrition predictions can encode bias and must never be used as the sole basis for employment, promotion, termination or other decisions affecting people. Real deployment would require lawful data handling, privacy controls, fairness assessment, job-related validation and human oversight.

## Suggested repository
`008-hr-workforce-intelligence`
