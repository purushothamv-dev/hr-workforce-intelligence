from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

CAT = ["department", "job_role", "overtime"]
NUM = ["age", "years_at_company", "monthly_salary_inr", "job_satisfaction",
       "years_since_promotion", "commute_minutes", "performance_rating"]

def train_attrition_model(df):
    features = CAT + NUM
    X = df[features]
    y = df["attrition"].eq("Yes").astype(int)
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("The dataset must contain at least two examples of each attrition class.")
    prep = ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), CAT),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), NUM)
    ])
    pipeline = Pipeline([
        ("preprocess", prep),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=42))
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    probability = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability))
    }
    return pipeline, metrics
