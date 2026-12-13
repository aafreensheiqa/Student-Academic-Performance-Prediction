import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model.pkl"
FEATURES = ["study_hours", "attendance", "previous_score", "assignments_completed", "sleep_hours"]

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Academic Performance Prediction")
st.write("Enter a student's learning details to estimate their likely academic performance.")
st.caption("Educational demo only. Predictions are estimates, not decisions about a student.")

if not MODEL_PATH.exists():
    st.error("Model file is missing. Run `python train_model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        study_hours = st.slider("Study hours per day", 0.0, 12.0, 3.0, 0.5)
        attendance = st.slider("Attendance (%)", 0, 100, 80)
        previous_score = st.slider("Previous exam score (%)", 0, 100, 65)
    with col2:
        assignments_completed = st.slider("Assignments completed (%)", 0, 100, 75)
        sleep_hours = st.slider("Sleep hours per day", 0.0, 12.0, 7.0, 0.5)
    submitted = st.form_submit_button("Predict performance", type="primary")

if submitted:
    row = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments_completed,
        "sleep_hours": sleep_hours
    }], columns=FEATURES)
    prediction = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]
    st.subheader(f"Predicted performance: {prediction}")
    st.write("Estimated class probabilities:")
    st.bar_chart(pd.DataFrame({"Probability": probabilities}, index=model.classes_))
    if prediction == "At Risk":
        st.warning("Consider supportive steps: check-in with the student, identify learning barriers, and offer tutoring.")
    elif prediction == "Average":
        st.info("Encourage steady study habits, assignment completion, and regular feedback.")
    else:
        st.success("Encourage the student to maintain their positive learning habits.")
    st.caption("Use this result as a conversation starter, not as a label or grade.")
