import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Risk Assessment | Health Analytics",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Professional medical-style interface
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --navy: #10243A;
    --blue: #176B87;
    --teal: #159A91;
    --ink: #203247;
    --muted: #65778A;
    --line: #E3EAF0;
    --soft: #F4F8FB;
    --white: #FFFFFF;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--ink);
}

.stApp {
    background: #F5F8FB;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

#MainMenu, footer, header { visibility: hidden; }

.hero {
    background: linear-gradient(120deg, #10243A 0%, #15536A 58%, #159A91 100%);
    border-radius: 22px;
    padding: 34px 38px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 12px 30px rgba(16, 36, 58, 0.13);
}
.hero-kicker {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.7px;
    text-transform: uppercase;
    color: #BFE9E6;
    margin-bottom: 12px;
}
.hero h1 {
    font-family: 'Manrope', sans-serif;
    color: white !important;
    font-size: clamp(28px, 4vw, 42px);
    line-height: 1.15;
    margin: 0 0 12px 0;
    font-weight: 800;
}
.hero p {
    color: #E2F1F5 !important;
    font-size: 15px;
    line-height: 1.65;
    max-width: 760px;
    margin: 0;
}
.hero-chip {
    display: inline-block;
    margin-top: 20px;
    margin-right: 8px;
    padding: 7px 12px;
    border: 1px solid rgba(255,255,255,.28);
    border-radius: 999px;
    color: #F1FFFF;
    font-size: 12px;
    background: rgba(255,255,255,.09);
}
.section-heading {
    font-family: 'Manrope', sans-serif;
    font-size: 20px;
    font-weight: 800;
    color: var(--navy);
    margin: 4px 0 5px 0;
}
.section-sub {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 17px;
}
.panel {
    background: white;
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 21px 23px;
    margin-bottom: 17px;
    box-shadow: 0 4px 16px rgba(16, 36, 58, .035);
}
.panel-title {
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 4px;
}
.panel-caption {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 14px;
}
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label {
    color: #30465B !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    border-radius: 10px !important;
}
div[data-testid="stButton"] > button {
    background: linear-gradient(100deg, #176B87, #159A91);
    color: white;
    border: 0;
    border-radius: 11px;
    min-height: 48px;
    font-weight: 700;
    font-size: 15px;
    box-shadow: 0 6px 15px rgba(21, 126, 137, .18);
}
div[data-testid="stButton"] > button:hover {
    background: #12566D;
    color: white;
    border: 0;
}
.metric-card {
    background: white;
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 17px 18px;
    min-height: 102px;
}
.metric-label {
    color: #6B7D8F;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .8px;
}
.metric-value {
    color: var(--navy);
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    margin-top: 6px;
}
.result {
    border-radius: 16px;
    padding: 22px 24px;
    border: 1px solid #CFE7E3;
    background: #F0FAF8;
    margin-top: 12px;
}
.result-label {
    color: #50716F;
    font-size: 11px;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-weight: 800;
}
.result-value {
    color: #11665F;
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    margin-top: 5px;
}
.notice {
    background: #FFF8E9;
    border: 1px solid #F2DFB2;
    border-radius: 12px;
    padding: 13px 16px;
    color: #765A1E;
    font-size: 12px;
    line-height: 1.55;
    margin-top: 18px;
}
.footer-note {
    text-align: center;
    color: #8291A0;
    font-size: 11px;
    padding-top: 22px;
}
div[data-testid="stProgress"] > div > div > div {
    background: #159A91;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load saved model and feature list
# ---------------------------------------------------------
@st.cache_resource
def load_assets():
    base_dir = Path(__file__).parent
    model = joblib.load(base_dir / "models" / "best_diabetes_model.joblib")
    feature_columns = joblib.load(base_dir / "models" / "feature_columns.joblib")
    # Decision threshold tuned in the notebook (falls back to 0.5 if the file is missing)
    threshold_path = base_dir / "models" / "decision_threshold.joblib"
    decision_threshold = float(joblib.load(threshold_path)) if threshold_path.exists() else 0.5
    return model, feature_columns, decision_threshold

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-kicker">Health analytics · Machine learning demonstration</div>
    <h1>Diabetes Risk<br>Assessment</h1>
    <p>
        An intelligent decision-support demonstration that analyses selected
        demographic, lifestyle and health indicators to estimate diabetes
        status (diabetes / no diabetes) using a trained machine-learning model.
    </p>
    <span class="hero-chip">Binary classification</span>
    <span class="hero-chip">CDC health indicators</span>
    <span class="hero-chip">Educational prototype</span>
</div>
""", unsafe_allow_html=True)

try:
    model, feature_columns, decision_threshold = load_assets()
except Exception:
    st.error(
        "The trained model files could not be loaded. Run all cells in "
        "`Diabetes_Binary_Mini_Project.ipynb` first to create "
        "`models/best_diabetes_model.joblib` and `models/feature_columns.joblib`."
    )
    st.stop()

# Feature descriptions and valid CDC-style input ranges
binary_features = {
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"
}
feature_help = {
    "HighBP": "Ever told by a health professional that you have high blood pressure?",
    "HighChol": "Ever told that you have high blood cholesterol?",
    "CholCheck": "Cholesterol check within the last five years.",
    "Smoker": "Smoked at least 100 cigarettes in your lifetime.",
    "Stroke": "Ever told that you had a stroke.",
    "HeartDiseaseorAttack": "History of coronary heart disease or heart attack.",
    "PhysActivity": "Physical activity in the past 30 days, outside regular work.",
    "Fruits": "Consume fruit one or more times per day.",
    "Veggies": "Consume vegetables one or more times per day.",
    "HvyAlcoholConsump": "Heavy alcohol consumption indicator as defined in the dataset.",
    "AnyHealthcare": "Have any kind of healthcare coverage.",
    "NoDocbcCost": "There was a time in the past 12 months when you needed to see a doctor but could not because of cost.",
    "DiffWalk": "Serious difficulty walking or climbing stairs.",
    "Sex": "Dataset-coded sex field: 0 or 1.",
    "BMI": "Body Mass Index (BMI) value.",
    "GenHlth": "General health: 1 = excellent, 5 = poor.",
    "MentHlth": "Number of days mental health was not good, in the past 30 days.",
    "PhysHlth": "Number of days physical health was not good, in the past 30 days.",
    "Age": "Age category used by the CDC dataset (1–13), not age in years.",
    "Education": "Education category used by the CDC dataset (1–6).",
    "Income": "Income category used by the CDC dataset (1–8)."
}

st.markdown('<div class="section-heading">Health and lifestyle information</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Enter values that match the coding used in the CDC dataset. '
    'Fields are grouped to make data entry easier.</div>',
    unsafe_allow_html=True
)

# Organize available features into groups while preserving model feature order
groups = [
    ("Demographic information", ["Sex", "Age", "Education", "Income", "BMI"]),
    ("Health indicators", ["HighBP", "HighChol", "CholCheck", "GenHlth",
                           "Stroke", "HeartDiseaseorAttack", "DiffWalk"]),
    ("Lifestyle indicators", ["Smoker", "PhysActivity", "Fruits", "Veggies",
                              "HvyAlcoholConsump"]),
    ("Healthcare access and health days", ["AnyHealthcare", "NoDocbcCost",
                                           "MentHlth", "PhysHlth"])
]

values = {}
for group_title, group_features in groups:
    available = [f for f in group_features if f in feature_columns]
    if not available:
        continue

    st.markdown(
        f'<div class="panel"><div class="panel-title">{group_title}</div>'
        f'<div class="panel-caption">Provide the information for the fields shown below.</div>',
        unsafe_allow_html=True
    )
    columns = st.columns(2)
    for i, feature in enumerate(available):
        with columns[i % 2]:
            help_text = feature_help.get(feature, "")
            if feature in binary_features:
                values[feature] = st.selectbox(
                    feature,
                    options=[0, 1],
                    format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
                    help=help_text,
                    key=f"input_{feature}"
                )
            elif feature == "BMI":
                values[feature] = st.number_input(
                    feature, min_value=10.0, max_value=100.0,
                    value=25.0, step=0.5, help=help_text, key=f"input_{feature}"
                )
            elif feature == "GenHlth":
                values[feature] = st.select_slider(
                    feature, options=[1, 2, 3, 4, 5],
                    value=3, help=help_text, key=f"input_{feature}"
                )
            elif feature in ("MentHlth", "PhysHlth"):
                values[feature] = st.slider(
                    feature, min_value=0, max_value=30, value=0,
                    help=help_text, key=f"input_{feature}"
                )
            elif feature == "Age":
                values[feature] = st.slider(
                    feature, 1, 13, 8, help=help_text, key=f"input_{feature}"
                )
            elif feature == "Education":
                values[feature] = st.slider(
                    feature, 1, 6, 4, help=help_text, key=f"input_{feature}"
                )
            elif feature == "Income":
                values[feature] = st.slider(
                    feature, 1, 8, 4, help=help_text, key=f"input_{feature}"
                )
            else:
                values[feature] = st.number_input(
                    feature, value=0.0, help=help_text, key=f"input_{feature}"
                )
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    '<div class="notice"><b>Before you continue:</b> Use the dataset coding accurately. '
    'For example, Age is an age-group code (1–13), not a number of years. '
    'The prediction is a statistical model output and is not a clinical assessment.</div>',
    unsafe_allow_html=True
)

st.write("")
predict_col, _ = st.columns([1, 2])
with predict_col:
    predict_clicked = st.button("Generate assessment", width="stretch")

if predict_clicked:
    # Ensure columns are in exactly the same order as during training.
    input_df = pd.DataFrame(
        [[values[feature] for feature in feature_columns]],
        columns=feature_columns
    )

    if hasattr(model, "predict_proba"):
        positive_probability = model.predict_proba(input_df)[0][list(model.classes_).index(1)]
        prediction = int(positive_probability >= decision_threshold)
    else:
        prediction = int(model.predict(input_df)[0])
    class_labels = {
        0: "No diabetes",
        1: "Diabetes"
    }
    prediction_label = class_labels.get(prediction, f"Class {prediction}")

    st.markdown('<div class="section-heading">Assessment result</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result"><div class="result-label">Model-predicted status</div>'
        f'<div class="result-value">{prediction_label}</div></div>',
        unsafe_allow_html=True
    )

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        class_names = [class_labels.get(int(c), str(c)) for c in model.classes_]
        probability_df = pd.DataFrame({
            "Category": class_names,
            "Estimated model probability": probabilities
        }).sort_values("Estimated model probability", ascending=False)

        st.markdown("#### Model probability estimates")
        st.caption(
            "These are model probability estimates, not the probability that a person "
            "clinically has diabetes. The predicted category uses a tuned decision "
            f"threshold of {decision_threshold:.2f} instead of 0.50."
        )
        st.bar_chart(
            probability_df.set_index("Category"),
            horizontal=True
        )

        with st.expander("View numerical probability estimates"):
            display_df = probability_df.copy()
            display_df["Estimated model probability"] = (
                display_df["Estimated model probability"] * 100
            ).round(2).astype(str) + "%"
            st.dataframe(display_df, hide_index=True, width="stretch")

st.markdown("""
<div class="notice">
    <b>Medical disclaimer:</b> This application is an academic machine-learning
    prototype developed for educational purposes. It is not validated for clinical
    use, does not diagnose diabetes, and must not be used to make treatment or
    healthcare decisions. Anyone concerned about diabetes should consult a qualified
    healthcare professional and undergo appropriate clinical testing.
</div>
<div class="footer-note">
    Intelligent Healthcare Analytics · Student Mini Project · Machine Learning Prototype
</div>
""", unsafe_allow_html=True)
