"""
Streamlit app for student placement prediction.
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
from pathlib import Path

from pipeline import (
    load_data,
    train_pipeline,
    save_pipeline,
    load_pipeline,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MODEL_PATH,
)

st.set_page_config(page_title="Student Placement Predictor", page_icon="🎓", layout="centered")
st.title("🎓 Student Placement Predictor")
st.markdown("Predict whether a student will be **placed** based on academic and profile features.")

# Sidebar: train model or use existing
st.sidebar.header("Model")
if st.sidebar.button("Train / Retrain model"):
    with st.spinner("Training model..."):
        try:
            df = load_data()
            pipeline, _, _ = train_pipeline(df)
            save_pipeline(pipeline)
            st.sidebar.success("Model trained and saved.")
        except Exception as e:
            st.sidebar.error(str(e))

if MODEL_PATH.exists():
    st.sidebar.success("Using saved model")
else:
    st.sidebar.warning("No saved model. Click **Train / Retrain model** or run `python pipeline.py`.")

# Main: input form and prediction
st.header("Enter student details")

col1, col2 = st.columns(2)

with col1:
    cgpa = st.number_input("CGPA (0–10)", min_value=5.0, max_value=10.0, value=7.5, step=0.1)
    ssc_percentage = st.number_input("SSC %", min_value=40, max_value=99, value=72, step=1)
    hsc_percentage = st.number_input("HSC %", min_value=40, max_value=99, value=70, step=1)
    internships = st.selectbox("Number of internships", [0, 1, 2, 3], index=1)
    projects = st.selectbox("Number of projects", [0, 1, 2, 3, 4], index=1)

with col2:
    specialization = st.selectbox(
        "Specialization",
        ["Mkt&HR", "Mkt&Fin", "Sci&Tech"],
        index=2,
    )
    gender = st.selectbox("Gender", ["M", "F"], index=0)
    work_experience = st.selectbox("Work experience", ["No", "Yes"], index=0)

if st.button("Predict placement"):
    if not MODEL_PATH.exists():
        st.error("No model available. Train the model from the sidebar or run `python pipeline.py`.")
    else:
        pipeline = load_pipeline()
        row = pd.DataFrame(
            [
                {
                    "cgpa": cgpa,
                    "ssc_percentage": ssc_percentage,
                    "hsc_percentage": hsc_percentage,
                    "internships": internships,
                    "projects": projects,
                    "specialization": specialization,
                    "gender": gender,
                    "work_experience": work_experience,
                }
            ]
        )
        X = row[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        pred = pipeline.predict(X)[0]
        proba = pipeline.predict_proba(X)[0]
        placed_prob = proba[1]

        st.subheader("Prediction")
        if pred == 1:
            st.success(f"**Placed** — probability: {placed_prob:.1%}")
        else:
            st.info(f"**Not placed** — probability of placement: {placed_prob:.1%}")
        st.caption(f"Class probabilities: Not placed {proba[0]:.2f} | Placed {proba[1]:.2f}")

# Data preview in expander
with st.expander("View sample data"):
    try:
        df = load_data()
        st.dataframe(df.head(20), use_container_width=True)
        st.caption(f"Total rows: {len(df)} | Placed: {df['placed'].sum()} | Not placed: {len(df) - df['placed'].sum()}")
    except Exception as e:
        st.error(str(e))
