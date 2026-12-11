import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="R&D Survey Predictor", layout="wide")
st.title("Research & Development Survey — Prediction App")

# ==========================================
# 1. CONFIGURATION (EDIT FILENAMES IF NEEDED)
# ==========================================
PKL_PATH = "best_rd_model.pkl"  # e.g. "lasso_model.pkl" or "best_rd_model.pkl"
CSV_PATH = "research-and-development-survey-2025.csv"


@st.cache_resource
def load_model(pkl_path: str):
    if not os.path.exists(pkl_path):
        return None, f"Model file '{pkl_path}' not found in current directory."
    try:
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        # If someone pickled a dict containing {'model': estimator}, extract it
        if isinstance(obj, dict) and "model" in obj:
            obj = obj["model"]
        if not hasattr(obj, "predict"):
            return None, f"Loaded object of type {type(obj)} does not have a .predict() method."
        return obj, None
    except Exception as e:
        return None, f"Error loading '{pkl_path}': {e}"


@st.cache_data
def load_and_prepare_reference_data(csv_path: str):
    df = pd.read_csv(csv_path).drop_duplicates().copy()

    df["RD_Value_Num"] = pd.to_numeric(df["RD_Value"], errors="coerce")
    df["RSE_Num"] = pd.to_numeric(df["Relative_Sampling_Error"], errors="coerce")

    valid_df = df.dropna(subset=["RD_Value_Num"]).copy()
    rse_mean = float(valid_df["RSE_Num"].mean()) if valid_df["RSE_Num"].notna().any() else 0.0
    valid_df["RSE_Num"] = valid_df["RSE_Num"].fillna(rse_mean)
    valid_df["Year_Since_2016"] = valid_df["Year"] - 2016

    encoders = {}
    for col in ["Variable", "Breakdown", "Breakdown_category", "Unit"]:
        le = LabelEncoder()
        valid_df[col + "_Code"] = le.fit_transform(valid_df[col].astype(str))
        encoders[col] = le

    return valid_df, encoders, rse_mean


def encode_with_fallback(le: LabelEncoder, value: str) -> int:
    val_str = str(value)
    classes = list(le.classes_)
    if val_str in classes:
        return int(le.transform([val_str])[0])
    # Fallback if an unseen label appears
    return 0


# ==========================================
# 2. LOAD MODEL & DATASET
# ==========================================
model, model_err = load_model(PKL_PATH)

# Allow file upload fallback if running on a fresh machine/cloud
if not os.path.exists(CSV_PATH):
    uploaded_csv = st.file_uploader("Upload research-and-development-survey-2025.csv", type=["csv"])
    if uploaded_csv is not None:
        with open(CSV_PATH, "wb") as f:
            f.write(uploaded_csv.getbuffer())

if not os.path.exists(CSV_PATH):
    st.warning(f"Please place '{CSV_PATH}' next to app.py or upload it above.")
    st.stop()

df_ref, encoders, rse_mean = load_and_prepare_reference_data(CSV_PATH)

if model_err:
    st.error(model_err)
    st.info(
        "Tip: Make sure your `.pkl` file is saved in the same folder as `app.py` and contains "
        "a fitted scikit-learn model (such as `Lasso` or `RandomForestRegressor`)."
    )
    st.stop()

st.success(f"Loaded model: `{type(model).__name__}`")

# ==========================================
# 3. SIDEBAR INPUTS
# ==========================================
st.sidebar.header("Input Features")

variable_options = sorted(df_ref["Variable"].dropna().astype(str).unique().tolist())
breakdown_options = sorted(df_ref["Breakdown"].dropna().astype(str).unique().tolist())
unit_options = sorted(df_ref["Unit"].dropna().astype(str).unique().tolist())

selected_var = st.sidebar.selectbox("Variable", variable_options)
selected_brk = st.sidebar.selectbox("Breakdown", breakdown_options)

# Filter Breakdown_category to match selected Breakdown when possible
filtered_cats = sorted(
    df_ref.loc[df_ref["Breakdown"].astype(str) == selected_brk, "Breakdown_category"]
    .dropna()
    .astype(str)
    .unique()
    .tolist()
)
if not filtered_cats:
    filtered_cats = sorted(df_ref["Breakdown_category"].dropna().astype(str).unique().tolist())

selected_cat = st.sidebar.selectbox("Breakdown Category", filtered_cats)
selected_unit = st.sidebar.selectbox("Unit", unit_options)

min_year = int(df_ref["Year"].min())
max_year = int(df_ref["Year"].max())
selected_year = st.sidebar.slider("Year", min_value=min_year, max_value=max_year + 5, value=max_year)
selected_rse = st.sidebar.number_input(
    "Relative Sampling Error (RSE)",
    min_value=0.0,
    max_value=500.0,
    value=round(rse_mean, 2),
    step=0.5,
)

# ==========================================
# 4. BUILD FEATURE ROW & ALIGN TO MODEL
# ==========================================
full_feature_map = {
    "Variable_Code": encode_with_fallback(encoders["Variable"], selected_var),
    "Breakdown_Code": encode_with_fallback(encoders["Breakdown"], selected_brk),
    "Breakdown_Cat_Code": encode_with_fallback(encoders["Breakdown_category"], selected_cat),
    "Unit_Code": encode_with_fallback(encoders["Unit"], selected_unit),
    "Year": int(selected_year),
    "Year_Since_2016": int(selected_year) - 2016,
    "RSE_Num": float(selected_rse),
}

# Standard 7-feature order used in our training code
default_order = [
    "Variable_Code",
    "Breakdown_Code",
    "Breakdown_Cat_Code",
    "Unit_Code",
    "Year",
    "Year_Since_2016",
    "RSE_Num",
]

# If the model was trained with a different number of features, trim/pad cleanly to avoid shape errors
expected_n_features = getattr(model, "n_features_in_", len(default_order))
active_cols = default_order[:expected_n_features]
input_df = pd.DataFrame([[full_feature_map[c] for c in active_cols]], columns=active_cols)

# ==========================================
# 5. PREDICT & DISPLAY RESULTS
# ==========================================
col1, col2 = st.columns(2)

with col1:
    st.subheader("Encoded Input Summary")
    st.dataframe(input_df, use_container_width=True)

with col2:
    st.subheader("Prediction")
    if st.button("Predict RD_Value", type="primary"):
        try:
            pred_val = float(model.predict(input_df)[0])
            st.metric(
                label=f"Predicted RD_Value ({selected_unit})",
                value=f"{pred_val:,.2f}",
            )
        except Exception as e:
            st.error(f"Prediction error: {e}")

# Show matching historical rows from the dataset for context
st.subheader("Matching Historical Records")
history_mask = (
    (df_ref["Variable"].astype(str) == selected_var)
    & (df_ref["Breakdown"].astype(str) == selected_brk)
    & (df_ref["Unit"].astype(str) == selected_unit)
)
hist_df = df_ref.loc[history_mask, ["Year", "Breakdown_category", "RD_Value", "Relative_Sampling_Error"]].sort_values("Year")
st.dataframe(hist_df, use_container_width=True)