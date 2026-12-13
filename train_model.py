from pathlib import Path
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "student_data.csv"
MODEL_PATH = ROOT / "model.pkl"

df = pd.read_csv(DATA_PATH)
features = ["study_hours", "attendance", "previous_score",
            "assignments_completed", "sleep_hours"]
X = df[features]
y = df["performance"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ))
])
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Test accuracy:", round(accuracy_score(y_test, predictions), 3))
print(classification_report(y_test, predictions, zero_division=0))

joblib.dump(model, MODEL_PATH)
print(f"Saved trained model to: {MODEL_PATH}")
