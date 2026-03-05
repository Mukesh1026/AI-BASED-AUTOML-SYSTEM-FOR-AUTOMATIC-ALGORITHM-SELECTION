import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import time

from modules.data_analysis import analyze_dataset
from modules.algorithm_selector import detect_problem_type
from modules.model_training import train_models
from modules.visualization import plot_model_performance, plot_confusion_matrix, plot_feature_importance


st.markdown("""
<style>
.main {
    background-color: #f5f7fa;
}

h1 {
    color: #1f77b4;
}

.stButton>button {
    background-color: #1f77b4;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(file):
    return pd.read_csv(file)


st.title("AI Based Algorithm Identification System")

st.write("Upload a dataset and the system will analyze it automatically.")

uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])


if uploaded_file is not None:

    data = load_data(uploaded_file)

    analysis = analyze_dataset(data)

    problem_type = detect_problem_type(data)

    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    st.subheader("Dataset Shape")
    st.write("Rows:", analysis["rows"])
    st.write("Columns:", analysis["columns"])

    st.subheader("Numerical Features")
    st.write(analysis["numerical_features"])

    st.subheader("Categorical Features")
    st.write(analysis["categorical_features"])

    st.subheader("Detected Problem Type")
    st.success(problem_type)

    st.subheader("Target Distribution")

    target = data.iloc[:, -1]

    fig, ax = plt.subplots()

    target.value_counts().plot.pie(
        autopct="%1.1f%%",
        ax=ax
    )

    ax.set_ylabel("")

    st.pyplot(fig)

    st.subheader("Feature Correlation Heatmap")

    numeric_data = data.select_dtypes(include=["int64", "float64"])

    if not numeric_data.empty:

        fig, ax = plt.subplots(figsize=(8,5))

        sns.heatmap(
            numeric_data.corr(),
            annot=True,
            cmap="coolwarm",
            ax=ax
        )

        st.pyplot(fig)

    st.subheader("Feature Distribution")

    column = st.selectbox("Select feature", data.columns)

    fig, ax = plt.subplots()

    data[column].hist(ax=ax)

    ax.set_title(f"Distribution of {column}")

    st.pyplot(fig)

    if st.button("Train Models"):

        with st.spinner("Training models... Please wait"):

            start = time.time()

            results, best_model, best_model_name, X_test, y_test, X = train_models(data, problem_type)

            end = time.time()

        st.success(f"Training completed in {round(end-start,2)} seconds")

        st.session_state["model"] = best_model

        if hasattr(X, "columns"):
            st.session_state["features"] = list(X.columns)
        else:
            st.session_state["features"] = [f"feature_{i}" for i in range(X.shape[1])]

        st.subheader("Algorithm Ranking")

        performance_df = pd.DataFrame(
            list(results.items()),
            columns=["Algorithm", "Score"]
        )

        performance_df = performance_df.sort_values(
            by="Score",
            ascending=False
        ).reset_index(drop=True)

        performance_df.index = performance_df.index + 1
        performance_df.index.name = "Rank"

        st.dataframe(performance_df)

        st.subheader("Model Performance Graph")

        fig = plot_model_performance(results)

        st.pyplot(fig)

        st.subheader("Recommended Algorithm")

        st.success(f"Best Algorithm: {best_model_name}")

        if problem_type == "Classification":

            st.subheader("Confusion Matrix")

            fig2 = plot_confusion_matrix(best_model, X_test, y_test)

            st.pyplot(fig2)

        st.subheader("Feature Importance")

        fig3 = plot_feature_importance(best_model, X)

        if fig3:

            st.pyplot(fig3)

        else:

            st.info("Feature importance not available for this algorithm.")

        st.subheader("Download Best Model")

        model_bytes = pickle.dumps(best_model)

        st.download_button(
            label="Download Trained Model (.pkl)",
            data=model_bytes,
            file_name=f"{best_model_name.replace(' ', '_')}_model.pkl",
            mime="application/octet-stream"
        )


if "model" in st.session_state:

    st.subheader("Predict New Data")

    feature_inputs = {}

    for feature in st.session_state["features"]:

        value = st.number_input(f"Enter value for {feature}", value=0.0)

        feature_inputs[feature] = value

    if st.button("Predict"):

        input_df = pd.DataFrame([feature_inputs])

        prediction = st.session_state["model"].predict(input_df)

        st.success(f"Prediction: {prediction[0]}")


    st.subheader("Batch Prediction (Upload CSV)")

    prediction_file = st.file_uploader("Upload CSV for prediction", type=["csv"])

    if prediction_file is not None:

        pred_data = pd.read_csv(prediction_file)

        preds = st.session_state["model"].predict(pred_data)

        pred_data["Prediction"] = preds

        st.dataframe(pred_data)

        csv = pred_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Predictions",
            csv,
            "predictions.csv",
            "text/csv"
        )
