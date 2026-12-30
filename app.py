
import streamlit as st
def safe_df(data):
    data = data.copy()
    for col in data.columns:
        if data[col].dtype == object:
            data[col] = data[col].astype(str)
    return data
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="PCB Fault Detection",
    page_icon="🔧",
    layout="wide"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

st.title("PCB Fault Detection and Diagnosis")
st.caption("AI-Based PCB Board Classification Using Statistical Pattern Recognition")

@st.cache_resource
def load_files():
    scaler = joblib.load(os.path.join(APP_DIR, "Dataset_B_Scaler.pkl"))
    features = joblib.load(os.path.join(APP_DIR, "feature_columns.pkl"))

    models = {
        "Gaussian Naive Bayes": joblib.load(os.path.join(APP_DIR, "GaussianNB.pkl")),
        "K-Nearest Neighbors": joblib.load(os.path.join(APP_DIR, "KNN.pkl")),
        "Neural Network (MLP)": joblib.load(os.path.join(APP_DIR, "MLP.pkl")),
        "Minimum Distance": joblib.load(os.path.join(APP_DIR, "Minimum_Distance.pkl"))
    }

    return scaler, features, models

scaler, FEATURES, models = load_files()

st.subheader("Upload PCB Board Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing 40 board-level numerical features",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.write("Uploaded Dataset Preview")
    st.dataframe(safe_df(df.head()))

    missing = [col for col in FEATURES if col not in df.columns]

    if missing:
        st.error(f"Missing required features: {missing}")

    else:
        try:
            X = df[FEATURES].apply(pd.to_numeric, errors="coerce")

            if X.isnull().any().any():
                st.error("Missing or non-numeric values found in the required features.")

            else:
                X_scaled = scaler.transform(X)

                model_name = st.selectbox(
                    "Select Classification Model",
                    list(models.keys())
                )

                if st.button("Classify PCB Boards"):

                    if model_name == "Minimum Distance":

                        centroids = models[model_name]

                        distances = np.column_stack([
                            np.linalg.norm(
                                X_scaled - centroids[label],
                                axis=1
                            )
                            for label in centroids
                        ])

                        predictions = np.array(
                            list(centroids.keys())
                        )[np.argmin(distances, axis=1)]

                    else:
                        predictions = models[model_name].predict(X_scaled)

                    results = df.copy()
                    results["Predicted_Status"] = predictions

                    good = int(np.sum(predictions == "Good"))
                    bad = int(np.sum(predictions == "Bad"))

                    st.subheader("Classification Summary")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Boards", len(predictions))
                    col2.metric("Predicted Good", good)
                    col3.metric("Predicted Bad", bad)

                    st.subheader("Prediction Results")
                    st.dataframe(results, use_container_width=True)

                    csv = results.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv,
                        file_name="PCB_Prediction_Results.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()
st.caption("Academic Project | PCB Fault Detection and Diagnosis")
