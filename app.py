import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("new_decision.pkl")

FEATURE_NAMES = [
    "loan_id",
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

st.set_page_config(
    page_title="Loan Decision Studio",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .stApp {
            background:
                radial-gradient(circle at 10% 8%, rgba(37, 99, 235, 0.10), transparent 36%),
                radial-gradient(circle at 92% 14%, rgba(14, 165, 233, 0.10), transparent 34%),
                linear-gradient(180deg, #f8fafc 0%, #eef2f7 100%);
        }

        .hero-banner {
            position: relative;
            overflow: hidden;
            background: linear-gradient(125deg, #090d16 0%, #172554 52%, #1d4ed8 100%);
            color: #ffffff;
            padding: 1.9rem 2.2rem;
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow: 0 18px 38px rgba(15, 23, 42, 0.18);
            margin-bottom: 1.35rem;
            animation: fadeUp 0.45s ease-out;
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: rgba(255, 255, 255, 0.14);
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 2.1rem;
            font-weight: 750;
            letter-spacing: -0.025em;
        }
        .hero-banner p {
            margin: 0;
            color: #dbeafe;
            font-size: 1rem;
        }

        .glass-card {
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(10px);
            border: 1px solid #e2e8f0;
            border-radius: 18px;
            padding: 1.35rem 1.5rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            animation: fadeUp 0.45s ease-out;
        }
        .glass-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 14px 30px rgba(15, 23, 42, 0.08);
        }

        .verdict-approved {
            background: linear-gradient(135deg, #ecfdf5 0%, #a7f3d0 100%);
            border: 1px solid #10b981;
            color: #064e3b;
            padding: 1.35rem 1.5rem;
            border-radius: 16px;
            box-shadow: 0 10px 22px rgba(16, 185, 129, 0.16);
        }
        .verdict-rejected {
            background: linear-gradient(135deg, #fef2f2 0%, #fecaca 100%);
            border: 1px solid #ef4444;
            color: #7f1d1d;
            padding: 1.35rem 1.5rem;
            border-radius: 16px;
            box-shadow: 0 10px 22px rgba(239, 68, 68, 0.14);
        }
        .verdict-title {
            font-size: 1.5rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
        }

        .stButton > button[kind="primary"] {
            width: 100%;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 1.25rem;
            font-weight: 650;
            background: linear-gradient(90deg, #1d4ed8 0%, #0284c7 100%);
            box-shadow: 0 8px 18px rgba(29, 78, 216, 0.25);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 12px 24px rgba(29, 78, 216, 0.34);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def clean_label(raw) -> str:
    return str(raw).strip()


def render_table(df: pd.DataFrame):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">DecisionTreeClassifier · scikit-learn 1.6.1</div>
        <h1>🏦 Loan Decision Studio</h1>
        <p>Interactive underwriting workspace powered by <strong>new_decision.pkl</strong> with instant scoring, batch CSV support, and feature diagnostics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(f"Missing `{MODEL_PATH}` in `{Path.cwd()}`. Put `new_decision.pkl` next to `app.py`.")
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load `{MODEL_PATH}`: {exc}")
    st.stop()

with st.sidebar:
    st.header("Control Panel")
    st.metric("Tree Depth", model.get_depth())
    st.metric("Leaf Nodes", model.get_n_leaves())
    st.caption(f"Classes: `{[clean_label(c) for c in model.classes_]}`")

    st.divider()
    edu_mode = st.selectbox(
        "Education encoding",
        ["Graduate = 1, Not Graduate = 0", "Graduate = 0, Not Graduate = 1"],
    )
    emp_mode = st.selectbox(
        "Self-employed encoding",
        ["Yes = 1, No = 0", "Yes = 0, No = 1"],
    )

    st.divider()
    preset = st.radio(
        "Sample preset",
        ["Balanced", "Prime Applicant", "High Risk"],
        horizontal=False,
    )

presets = {
    "Prime Applicant": {
        "loan_id": 1042,
        "no_of_dependents": 1,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 8500000,
        "loan_amount": 18000000,
        "loan_term": 12,
        "cibil_score": 810,
        "residential_assets_value": 12000000,
        "commercial_assets_value": 6000000,
        "luxury_assets_value": 4500000,
        "bank_asset_value": 5500000,
    },
    "High Risk": {
        "loan_id": 2088,
        "no_of_dependents": 4,
        "education": "Not Graduate",
        "self_employed": "Yes",
        "income_annum": 2400000,
        "loan_amount": 19500000,
        "loan_term": 20,
        "cibil_score": 520,
        "residential_assets_value": 1500000,
        "commercial_assets_value": 0,
        "luxury_assets_value": 400000,
        "bank_asset_value": 500000,
    },
    "Balanced": {
        "loan_id": 1500,
        "no_of_dependents": 2,
        "education": "Graduate",
        "self_employed": "No",
        "income_annum": 5500000,
        "loan_amount": 12000000,
        "loan_term": 10,
        "cibil_score": 720,
        "residential_assets_value": 7000000,
        "commercial_assets_value": 2000000,
        "luxury_assets_value": 1500000,
        "bank_asset_value": 2500000,
    },
}
defaults = presets[preset]

tab_single, tab_batch, tab_insights = st.tabs(
    ["✨ Single Application", "📄 Batch CSV Scoring", "📊 Feature Insights"]
)

with tab_single:
    col_inputs, col_result = st.columns([1.45, 1], gap="large")

    with col_inputs:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Applicant & Loan Profile")

        r1c1, r1c2, r1c3 = st.columns(3)
        loan_id = r1c1.number_input("Loan ID", min_value=0, value=int(defaults["loan_id"]), step=1)
        dependents = r1c2.number_input("Dependents", min_value=0, max_value=15, value=int(defaults["no_of_dependents"]), step=1)
        loan_term = r1c3.number_input("Loan Term (yrs)", min_value=1, max_value=40, value=int(defaults["loan_term"]), step=1)

        r2c1, r2c2, r2c3 = st.columns(3)
        education_label = r2c1.selectbox("Education", ["Graduate", "Not Graduate"], index=0 if defaults["education"] == "Graduate" else 1)
        self_emp_label = r2c2.selectbox("Self Employed", ["No", "Yes"], index=0 if defaults["self_employed"] == "No" else 1)
        cibil_score = r2c3.slider("CIBIL Score", min_value=300, max_value=900, value=int(defaults["cibil_score"]), step=5)

        r3c1, r3c2 = st.columns(2)
        income_annum = r3c1.number_input("Annual Income", min_value=0, value=int(defaults["income_annum"]), step=100000)
        loan_amount = r3c2.number_input("Loan Amount", min_value=0, value=int(defaults["loan_amount"]), step=100000)

        st.caption("Asset Valuation")
        a1, a2 = st.columns(2)
        res_assets = a1.number_input("Residential Assets", min_value=0, value=int(defaults["residential_assets_value"]), step=100000)
        com_assets = a2.number_input("Commercial Assets", min_value=0, value=int(defaults["commercial_assets_value"]), step=100000)
        lux_assets = a1.number_input("Luxury Assets", min_value=0, value=int(defaults["luxury_assets_value"]), step=100000)
        bank_assets = a2.number_input("Bank Assets", min_value=0, value=int(defaults["bank_asset_value"]), step=100000)

        evaluate_btn = st.button("Evaluate Application", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    edu_val = (1 if education_label == "Graduate" else 0) if edu_mode.startswith("Graduate = 1") else (0 if education_label == "Graduate" else 1)
    emp_val = (1 if self_emp_label == "Yes" else 0) if emp_mode.startswith("Yes = 1") else (0 if self_emp_label == "Yes" else 1)

    payload = {
        "loan_id": loan_id,
        "no_of_dependents": dependents,
        "education": edu_val,
        "self_employed": emp_val,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": res_assets,
        "commercial_assets_value": com_assets,
        "luxury_assets_value": lux_assets,
        "bank_asset_value": bank_assets,
    }
    input_df = pd.DataFrame([[payload[col] for col in FEATURE_NAMES]], columns=FEATURE_NAMES)

    with col_result:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("Decision Summary")

        total_assets = res_assets + com_assets + lux_assets + bank_assets
        lti = (loan_amount / income_annum) if income_annum > 0 else np.inf

        k1, k2 = st.columns(2)
        k1.metric("Total Assets", f"{total_assets:,.0f}")
        k2.metric("Loan / Income", f"{lti:.2f}x" if np.isfinite(lti) else "N/A")

        pred_label = clean_label(model.predict(input_df)[0])
        probs = model.predict_proba(input_df)[0] if hasattr(model, "predict_proba") else None

        if pred_label.lower() == "approved":
            st.markdown(
                """
                <div class="verdict-approved">
                    <div class="verdict-title">✅ Approved</div>
                    <div>Model classifies this application as eligible.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="verdict-rejected">
                    <div class="verdict-title">❌ Rejected</div>
                    <div>Model classifies this application as high risk.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if probs is not None:
            st.markdown("")
            for cls, p in zip(model.classes_, probs):
                st.progress(float(p), text=f"{clean_label(cls)}: {p * 100:.1f}%")

        if evaluate_btn:
            st.toast(f"Decision: {pred_label}", icon="🏦")

        with st.expander("Model Input Vector"):
            render_table(input_df)
        st.markdown("</div>", unsafe_allow_html=True)

with tab_batch:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Batch Scoring")
    st.write("Upload a CSV with all 12 numeric feature columns in any order (extra target columns are ignored during prediction).")

    st.download_button(
        "Download Sample CSV Template",
        data=input_df.to_csv(index=False).encode("utf-8"),
        file_name="loan_batch_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_NAMES if c not in batch_df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            scored = batch_df.copy()
            scored["prediction"] = [clean_label(x) for x in model.predict(batch_df[FEATURE_NAMES])]
            c_ok, c_no = st.columns(2)
            c_ok.metric("Approved", int((scored["prediction"].str.lower() == "approved").sum()))
            c_no.metric("Rejected", int((scored["prediction"].str.lower() == "rejected").sum()))
            render_table(scored)
            st.download_button(
                "Download Scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="loan_predictions.csv",
                mime="text/csv",
            )
    st.markdown("</div>", unsafe_allow_html=True)

with tab_insights:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Feature Importances")
    imp_df = (
        pd.DataFrame({"feature": FEATURE_NAMES, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    st.bar_chart(imp_df.set_index("feature")["importance"], height=340)
    render_table(imp_df)
    st.markdown("</div>", unsafe_allow_html=True)
