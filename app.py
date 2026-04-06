import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Roommate XAI Dashboard",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp, .stApp * {
        font-family: "Trebuchet MS", "Segoe UI", sans-serif;
    }
    .stApp {
        background: radial-gradient(circle at 5% 10%, #e9f2ff 0%, #eef9f2 35%, #fff4e9 100%);
        color: #0f172a;
    }
    .block-container {
        max-width: 1200px;
        padding-top: 3.4rem;
    }
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: 0.1px;
        margin-bottom: 0.1rem;
        color: #0b132b;
    }
    .sub-title {
        font-size: 1.02rem;
        color: #334155;
        margin-bottom: 0.8rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 60%, #0ea5a4 100%);
        color: #f8fafc;
        border-radius: 18px;
        padding: 16px 18px;
        margin-bottom: 14px;
        box-shadow: 0 10px 26px rgba(15, 23, 42, 0.24);
    }
    .hero-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .hero-sub {
        opacity: 0.95;
        font-size: 0.98rem;
    }
    .insight-box {
        background: #ffffff;
        border: 1px solid #dbe4f0;
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 10px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
    }
    div[data-baseweb="select"] > div {
        background-color: #1e2230;
        border: 1px solid #2f3b57;
        border-radius: 12px;
        color: #f8fafc;
    }
    div[data-baseweb="select"] * {
        color: #f8fafc !important;
    }
    .stSelectbox label,
    .stSlider label,
    .stNumberInput label,
    .stTextInput label,
    .stRadio label,
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stMarkdownContainer"] p {
        color: #0f172a !important;
        font-weight: 600 !important;
    }
    .stTabs [role="tab"] {
        font-weight: 700;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        color: #ef4444 !important;
    }
    .stButton > button {
        border-radius: 12px;
        border: 0;
        background: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
        color: #ffffff;
        font-weight: 700;
        padding: 0.6rem 1rem;
        box-shadow: 0 8px 20px rgba(239, 68, 68, 0.3);
    }
    div[data-testid="stExpander"] details summary p {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    div[data-testid="stExpander"] details {
        background: #f8fafc;
        border: 1px solid #d7e1ef;
        border-radius: 12px;
    }
    .score-chip {
        display: inline-block;
        padding: 8px 12px;
        margin-right: 8px;
        margin-bottom: 8px;
        background: #e2e8f0;
        border-radius: 999px;
        font-size: 0.9rem;
        color: #0f172a;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURES = [
    "budget1_mid",
    "budget2_mid",
    "budget_diff",
    "budget_min_diff",
    "budget_max_diff",
    "same_uni_tier",
    "same_region",
    "region_distance",
    "same_course_group",
    "same_region_nationality",
    "property_match",
    "age_diff",
    "year_diff",
    "smoking_match",
    "pet_match",
    "cleanliness_match",
    "noise_match",
]

BINARY_FEATURES = [
    "same_uni_tier",
    "same_region",
    "same_course_group",
    "same_region_nationality",
    "property_match",
    "smoking_match",
    "pet_match",
    "cleanliness_match",
    "noise_match",
]

FEATURE_LABELS = {
    "budget1_mid": "Person A Budget Midpoint",
    "budget2_mid": "Person B Budget Midpoint",
    "budget_diff": "Budget Gap",
    "budget_min_diff": "Lower-Budget Gap",
    "budget_max_diff": "Upper-Budget Gap",
    "same_uni_tier": "Same University Tier",
    "same_region": "University Region Match",
    "region_distance": "Region Distance",
    "same_course_group": "Course Group Match",
    "same_region_nationality": "Nationality Region Match",
    "property_match": "Property Preference Match",
    "age_diff": "Age Gap",
    "year_diff": "Study Year Gap",
    "smoking_match": "Smoking Preference Match",
    "pet_match": "Pet Preference Match",
    "cleanliness_match": "Cleanliness Match",
    "noise_match": "Noise Tolerance Match",
}

BUDGET_LEVEL_MAP = {
    "Budget Saver": 600,
    "Balanced": 800,
    "Comfort": 1000,
    "Premium": 1200,
}

UNI_TIER_OPTIONS = ["Top Local", "Mid Local", "Private/Foreign"]
REGION_OPTIONS = ["West", "Central", "North", "Other"]
COURSE_OPTIONS = ["STEM", "Business", "Arts/Social", "Other"]
NATIONALITY_OPTIONS = ["Singapore", "ASEAN", "East Asia", "South Asia", "Western", "Other"]
PROPERTY_OPTIONS = ["HDB", "Condo", "Studio", "Any"]
AGE_OPTIONS = ["18-20", "21-23", "24-26", "27+"]
YEAR_OPTIONS = ["Year 1", "Year 2", "Year 3", "Year 4", "Postgrad"]
LEVEL_OPTIONS = ["Low", "Medium", "High"]
YN_OPTIONS = ["Yes", "No"]

REGION_TO_NUM = {"West": 0, "Central": 1, "North": 2, "Other": 3}
AGE_TO_NUM = {"18-20": 19, "21-23": 22, "24-26": 25, "27+": 28}
YEAR_TO_NUM = {"Year 1": 1, "Year 2": 2, "Year 3": 3, "Year 4": 4, "Postgrad": 5}
LEVEL_TO_NUM = {"Low": 1, "Medium": 2, "High": 3}
YN_TO_NUM = {"No": 0, "Yes": 1}
BUDGET_TO_SCORE = {"Budget Saver": 1, "Balanced": 2, "Comfort": 3, "Premium": 4}


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = [c for c in FEATURES + ["target"] if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")
    return data


@st.cache_resource
def train_model(data: pd.DataFrame):
    X = data[FEATURES].copy()
    y = data["target"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=2000, random_state=42)
    model.fit(X_train, y_train)

    perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
    perm_df = pd.DataFrame(
        {"feature": X_test.columns, "importance": perm.importances_mean}
    ).sort_values("importance", ascending=False)

    return model, X_train, X_test, y_train, y_test, perm_df


def build_input_form(data: pd.DataFrame):
    st.subheader("Roommate Scenario Builder")
    st.caption("Fill Person A and Person B profiles. The model computes compatibility from both profiles.")

    scenario = st.selectbox(
        "Quick scenario preset",
        [
            "Custom",
            "High compatibility example",
            "Medium compatibility example",
            "High conflict example",
        ],
    )

    default_a = {
        "budget": "Balanced",
        "uni_tier": "Top Local",
        "region": "Central",
        "course": "STEM",
        "nationality": "Singapore",
        "property": "Condo",
        "age": "21-23",
        "year": "Year 2",
        "smoking": "No",
        "pet": "No",
        "cleanliness": "High",
        "noise": "Medium",
    }
    default_b = default_a.copy()

    if scenario == "Medium compatibility example":
        default_b.update(
            {
                "budget": "Comfort",
                "region": "West",
                "smoking": "Yes",
                "cleanliness": "Medium",
                "noise": "High",
                "year": "Year 3",
            }
        )
    elif scenario == "High conflict example":
        default_a.update({"budget": "Budget Saver", "property": "HDB", "smoking": "No", "cleanliness": "High", "noise": "Low"})
        default_b.update(
            {
                "budget": "Premium",
                "uni_tier": "Private/Foreign",
                "region": "Other",
                "course": "Arts/Social",
                "nationality": "Other",
                "property": "Studio",
                "age": "27+",
                "year": "Postgrad",
                "smoking": "Yes",
                "pet": "Yes",
                "cleanliness": "Low",
                "noise": "High",
            }
        )

    st.markdown("### Person A Profile")
    a1, a2, a3 = st.columns(3)
    with a1:
        a_budget = st.selectbox("Budget preference", list(BUDGET_LEVEL_MAP.keys()), index=list(BUDGET_LEVEL_MAP.keys()).index(default_a["budget"]))
        a_uni_tier = st.selectbox("University tier", UNI_TIER_OPTIONS, index=UNI_TIER_OPTIONS.index(default_a["uni_tier"]))
        a_region = st.selectbox("University region", REGION_OPTIONS, index=REGION_OPTIONS.index(default_a["region"]))
        a_course = st.selectbox("Course group", COURSE_OPTIONS, index=COURSE_OPTIONS.index(default_a["course"]))
    with a2:
        a_nationality = st.selectbox("Nationality region", NATIONALITY_OPTIONS, index=NATIONALITY_OPTIONS.index(default_a["nationality"]))
        a_property = st.selectbox("Property preference", PROPERTY_OPTIONS, index=PROPERTY_OPTIONS.index(default_a["property"]))
        a_age = st.selectbox("Age bracket", AGE_OPTIONS, index=AGE_OPTIONS.index(default_a["age"]))
        a_year = st.selectbox("Year of study", YEAR_OPTIONS, index=YEAR_OPTIONS.index(default_a["year"]))
    with a3:
        a_smoking = st.selectbox("Smoking preference", YN_OPTIONS, index=1 if default_a["smoking"] == "No" else 0)
        a_pet = st.selectbox("Pet preference", YN_OPTIONS, index=1 if default_a["pet"] == "No" else 0)
        a_clean = st.selectbox("Cleanliness expectation", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_a["cleanliness"]))
        a_noise = st.selectbox("Noise tolerance", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_a["noise"]))

    st.markdown("### Person B Profile")
    b1c, b2c, b3c = st.columns(3)
    with b1c:
        b_budget = st.selectbox("Budget preference ", list(BUDGET_LEVEL_MAP.keys()), index=list(BUDGET_LEVEL_MAP.keys()).index(default_b["budget"]))
        b_uni_tier = st.selectbox("University tier ", UNI_TIER_OPTIONS, index=UNI_TIER_OPTIONS.index(default_b["uni_tier"]))
        b_region = st.selectbox("University region ", REGION_OPTIONS, index=REGION_OPTIONS.index(default_b["region"]))
        b_course = st.selectbox("Course group ", COURSE_OPTIONS, index=COURSE_OPTIONS.index(default_b["course"]))
    with b2c:
        b_nationality = st.selectbox("Nationality region ", NATIONALITY_OPTIONS, index=NATIONALITY_OPTIONS.index(default_b["nationality"]))
        b_property = st.selectbox("Property preference ", PROPERTY_OPTIONS, index=PROPERTY_OPTIONS.index(default_b["property"]))
        b_age = st.selectbox("Age bracket ", AGE_OPTIONS, index=AGE_OPTIONS.index(default_b["age"]))
        b_year = st.selectbox("Year of study ", YEAR_OPTIONS, index=YEAR_OPTIONS.index(default_b["year"]))
    with b3c:
        b_smoking = st.selectbox("Smoking preference ", YN_OPTIONS, index=1 if default_b["smoking"] == "No" else 0)
        b_pet = st.selectbox("Pet preference ", YN_OPTIONS, index=1 if default_b["pet"] == "No" else 0)
        b_clean = st.selectbox("Cleanliness expectation ", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_b["cleanliness"]))
        b_noise = st.selectbox("Noise tolerance ", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_b["noise"]))

    a_budget_num = float(BUDGET_LEVEL_MAP[a_budget])
    b_budget_num = float(BUDGET_LEVEL_MAP[b_budget])
    bdiff = abs(a_budget_num - b_budget_num)

    property_match = int(a_property == b_property or a_property == "Any" or b_property == "Any")
    region_distance = abs(REGION_TO_NUM[a_region] - REGION_TO_NUM[b_region])

    values = {
        "budget1_mid": a_budget_num,
        "budget2_mid": b_budget_num,
        "budget_diff": bdiff,
        "budget_min_diff": max(0.0, bdiff - 50.0),
        "budget_max_diff": bdiff + 50.0,
        "same_uni_tier": int(a_uni_tier == b_uni_tier),
        "same_region": int(a_region == b_region),
        "region_distance": region_distance,
        "same_course_group": int(a_course == b_course),
        "same_region_nationality": int(a_nationality == b_nationality),
        "property_match": property_match,
        "age_diff": abs(AGE_TO_NUM[a_age] - AGE_TO_NUM[b_age]),
        "year_diff": abs(YEAR_TO_NUM[a_year] - YEAR_TO_NUM[b_year]),
        "smoking_match": int(a_smoking == b_smoking),
        "pet_match": int(a_pet == b_pet),
        "cleanliness_match": int(a_clean == b_clean),
        "noise_match": int(a_noise == b_noise),
    }

    profile_plot = {
        "Dimension": ["Budget Level", "Cleanliness", "Noise Tolerance", "Lifestyle Openness"],
        "Person A": [
            BUDGET_TO_SCORE[a_budget],
            LEVEL_TO_NUM[a_clean],
            LEVEL_TO_NUM[a_noise],
            YN_TO_NUM[a_smoking] + YN_TO_NUM[a_pet] + 1,
        ],
        "Person B": [
            BUDGET_TO_SCORE[b_budget],
            LEVEL_TO_NUM[b_clean],
            LEVEL_TO_NUM[b_noise],
            YN_TO_NUM[b_smoking] + YN_TO_NUM[b_pet] + 1,
        ],
    }

    return pd.DataFrame([values]), profile_plot


def local_reasoning(model: LogisticRegression, x_input: pd.DataFrame) -> pd.DataFrame:
    coef = model.coef_[0]
    contrib = x_input.iloc[0].values * coef
    contrib_df = pd.DataFrame(
        {
            "feature": x_input.columns,
            "contribution": contrib,
            "abs_contribution": np.abs(contrib),
        }
    ).sort_values("abs_contribution", ascending=False)
    contrib_df["feature_label"] = contrib_df["feature"].map(FEATURE_LABELS).fillna(contrib_df["feature"])
    return contrib_df


def contribution_strength(value: float) -> str:
    v = abs(value)
    if v >= 0.30:
        return "strong"
    if v >= 0.12:
        return "moderate"
    return "slight"


def fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return buf.read()


def render_profile_comparison(profile_plot: dict):
    df_plot = pd.DataFrame(profile_plot)
    x = np.arange(len(df_plot["Dimension"]))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, df_plot["Person A"], width, label="Person A", color="#2563eb")
    ax.bar(x + width / 2, df_plot["Person B"], width, label="Person B", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["Dimension"], rotation=10)
    ax.set_ylim(0, 4.2)
    ax.set_ylabel("Relative Level")
    ax.set_title("Person A vs Person B Profile Snapshot")
    ax.legend()
    plt.tight_layout()
    return fig


def main():
    st.markdown('<div class="main-title">Roommate Compatibility XAI Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Interactive demo with clear prediction reasoning and assessor-ready XAI evidence</div>',
        unsafe_allow_html=True,
    )
    st.caption("Compatibility is scored between Person A and Person B based on the selected pair preferences below.")
    st.markdown(
        '<div class="hero-card"><div class="hero-title">Product Demo Mode</div><div class="hero-sub">Use plain-language inputs, get instant compatibility verdict, and explain decisions with transparent AI reasoning.</div></div>',
        unsafe_allow_html=True,
    )

    data_path = "clean_dataset_AJ.csv"
    try:
        data = load_data(data_path)
    except Exception as exc:
        st.error(f"Failed to load {data_path}: {exc}")
        return

    model, X_train, X_test, y_train, y_test, perm_df = train_model(data)

    tab1, tab2, tab3 = st.tabs(["Predict & Explain", "Global XAI", "Model Snapshot"])

    with tab1:
        x_input, profile_plot = build_input_form(data)

        st.markdown("### Pair Visual Summary")
        fig_pair = render_profile_comparison(profile_plot)
        st.image(fig_to_png_bytes(fig_pair))
        plt.close(fig_pair)

        match_cols = [
            "same_uni_tier",
            "same_region",
            "same_course_group",
            "same_region_nationality",
            "property_match",
            "smoking_match",
            "pet_match",
            "cleanliness_match",
            "noise_match",
        ]
        match_score = int(x_input[match_cols].sum(axis=1).iloc[0])
        st.progress(match_score / len(match_cols), text=f"Preference Match Score: {match_score}/{len(match_cols)}")

        if st.button("Get Compatibility Verdict", type="primary"):
            prob_high = float(model.predict_proba(x_input)[0, 1])
            pred = int(prob_high >= 0.5)
            verdict = "High Compatibility" if pred == 1 else "Low Compatibility"
            confidence = "High" if (prob_high >= 0.75 or prob_high <= 0.25) else "Medium"

            c1, c2 = st.columns(2)
            with c1:
                st.metric("Compatibility Verdict", verdict)
            with c2:
                st.metric("Prediction Confidence", confidence)

            if pred == 1:
                st.success("This roommate pairing is likely to work well.")
            else:
                st.warning("This pairing may face friction. Consider alternatives.")

            st.markdown(
                '<span class="score-chip">Lifestyle Fit</span><span class="score-chip">Budget Fit</span><span class="score-chip">Location Fit</span>',
                unsafe_allow_html=True,
            )

            reasons = local_reasoning(model, x_input)
            top = reasons.head(8)

            positives = top[top["contribution"] > 0].head(3)
            negatives = top[top["contribution"] < 0].head(3)

            st.markdown("### Why This Result")
            if len(positives) > 0:
                st.markdown("**Factors helping compatibility**")
                for _, row in positives.iterrows():
                    st.write(f"- {row['feature_label']} had a {contribution_strength(row['contribution'])} positive effect.")

            if len(negatives) > 0:
                st.markdown("**Factors hurting compatibility**")
                for _, row in negatives.iterrows():
                    st.write(f"- {row['feature_label']} had a {contribution_strength(row['contribution'])} negative effect.")

            show_tech = st.checkbox("Show technical XAI details (for assessor)", value=False)
            if show_tech:
                st.dataframe(top[["feature_label", "contribution"]], use_container_width=True)

                fig, ax = plt.subplots(figsize=(8, 4))
                plot_df = top.sort_values("contribution")
                colors = ["#2563eb" if v < 0 else "#dc2626" for v in plot_df["contribution"]]
                ax.barh(plot_df["feature_label"], plot_df["contribution"], color=colors)
                ax.axvline(0, color="black", linewidth=1)
                ax.set_title("Local Explanation: Pushes Prediction Up/Down")
                ax.set_xlabel("Contribution")
                st.image(fig_to_png_bytes(fig))
                plt.close(fig)

            st.markdown('<div class="insight-box">', unsafe_allow_html=True)
            st.markdown("**Decision Summary**")
            st.write(
                "High compatibility is driven by positive matches; negative bars indicate mismatch factors that reduce confidence."
            )
            st.markdown("</div>", unsafe_allow_html=True)

    with tab2:
        st.subheader("Global Feature Importance")
        show_df = perm_df.head(10).copy()
        show_df["feature"] = show_df["feature"].map(FEATURE_LABELS).fillna(show_df["feature"])
        st.dataframe(show_df, use_container_width=True)

        fig1, ax1 = plt.subplots(figsize=(8, 5))
        top10 = perm_df.head(10).copy().sort_values("importance")
        top10["feature"] = top10["feature"].map(FEATURE_LABELS).fillna(top10["feature"])
        ax1.barh(top10["feature"], top10["importance"], color="#0f766e")
        ax1.set_title("Permutation Importance (Top 10)")
        ax1.set_xlabel("Importance")
        st.image(fig_to_png_bytes(fig1))
        plt.close(fig1)

        pdp_feats = perm_df["feature"].head(3).tolist()
        st.subheader("Partial Dependence Plots")
        pdp_labels = [FEATURE_LABELS.get(f, f) for f in pdp_feats]
        st.caption(f"Top PDP features: {pdp_labels}")

        fig2, ax2 = plt.subplots(figsize=(14, 4 * len(pdp_feats)))
        PartialDependenceDisplay.from_estimator(
            model,
            X_test,
            features=pdp_feats,
            kind="average",
            ax=ax2,
        )
        st.image(fig_to_png_bytes(fig2))
        plt.close(fig2)

    with tab3:
        st.subheader("Model Snapshot")
        st.write("Dataset shape:", data.shape)
        st.write("Train size:", X_train.shape, "Test size:", X_test.shape)
        st.write("Model:", "LogisticRegression (baseline classifier)")
        st.caption(
            "Use this app for presentation/demo. Final grading still depends on notebook analysis and interpretation quality."
        )


if __name__ == "__main__":
    main()
