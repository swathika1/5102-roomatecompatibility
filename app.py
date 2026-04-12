import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import json
from io import BytesIO
from matplotlib.patches import Patch
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")


# --- Modern UI config ---
st.set_page_config(
    page_title="Roommate XAI Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Modern UI style ---
st.markdown(
    """
    <style>
    .stApp, .stApp * { font-family: 'Segoe UI', 'Trebuchet MS', sans-serif; }
    .stApp { background: linear-gradient(120deg, #e9f2ff 0%, #eef9f2 60%, #fff4e9 100%); color: #0f172a; }
    .block-container { max-width: 1200px; padding-top: 2.2rem; }
    .main-title { font-size: 2.5rem; font-weight: 900; color: #0b132b; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.1rem; color: #334155; margin-bottom: 1.1rem; }
    .hero-card { background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 60%, #0ea5a4 100%); color: #f8fafc; border-radius: 18px; padding: 16px 18px; margin-bottom: 14px; box-shadow: 0 10px 26px rgba(15, 23, 42, 0.24); }
    .hero-title { font-size: 1.25rem; font-weight: 700; margin-bottom: 6px; }
    .hero-sub { opacity: 0.95; font-size: 1.01rem; }
    .insight-box { background: #fff; border: 1px solid #dbe4f0; border-radius: 14px; padding: 14px; margin-bottom: 10px; box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06); }
    .score-chip { display: inline-block; padding: 8px 12px; margin-right: 8px; margin-bottom: 8px; background: #e2e8f0; border-radius: 999px; font-size: 0.9rem; color: #0f172a; font-weight: 700; }
    .dealbreaker-chip { display: inline-block; padding: 7px 10px; margin-right: 7px; margin-bottom: 7px; background: #f87171; color: #fff; border-radius: 999px; font-size: 0.9rem; font-weight: 700; border: 2px solid #b91c1c; }
    .good-chip { background: #34d399; color: #065f46; border: 2px solid #065f46; }
    .bad-chip { background: #f87171; color: #fff; border: 2px solid #b91c1c; }
    .neutral-chip { background: #fbbf24; color: #92400e; border: 2px solid #92400e; }
    /* Fix tab text color for visibility */
    .stTabs [role="tab"] { color: #222 !important; font-weight: 700; background: #f8fafc !important; border-radius: 8px 8px 0 0; margin-right: 8px; padding: 8px 18px; }
    .stTabs [aria-selected="true"] { color: #ef4444 !important; border-bottom: 2px solid #ef4444 !important; background: #fff !important; }
    /* Fix metric background and text for contrast */
    .stMetric { background: #fff !important; color: #0f172a !important; border-radius: 8px; padding: 8px 12px; margin-bottom: 8px; box-shadow: 0 2px 8px rgba(15,23,42,0.07); }
    .stMetric label, .stMetric span, .stMetric div, .stMetric p, .stMetric h1, .stMetric h2, .stMetric h3, .stMetric h4, .stMetric h5, .stMetric h6 {
        color: #0f172a !important;
        font-weight: 700 !important;
        opacity: 1 !important;
        text-shadow: none !important;
    }
    /* Fix radio/selectbox backgrounds */
    .stSelectbox, .stRadio, .stSlider, .stNumberInput, .stTextInput { background: #fff !important; color: #0f172a !important; border-radius: 8px; }
    .stSelectbox label, .stRadio label { color: #0f172a !important; }
    /* Sidebar dark mode fix */
    .stSidebar, .stSidebarContent { background: #18181b !important; color: #f3f4f6 !important; }
    .stSidebar .stSlider, .stSidebar .stSelectbox, .stSidebar .stRadio, .stSidebar .stNumberInput, .stSidebar .stTextInput { background: #23272f !important; color: #f3f4f6 !important; }
    .stSidebar label, .stSidebar span { color: #f3f4f6 !important; }
    .stSidebar .stButton, .stSidebar .stDownloadButton { margin-bottom: 8px; }
    .stSidebar .stFileUploader { margin-bottom: 16px; }

    /* ============================================================
       NUCLEAR OPTION: HIDE THE SIDEBAR COLLAPSE BUTTON COMPLETELY
       Targets every known Streamlit version's collapse control
       ============================================================ */

    /* The floating arrow button that appears beside the sidebar */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: none !important;
        visibility: hidden !important;
        pointer-events: none !important;
        width: 0 !important;
        height: 0 !important;
        opacity: 0 !important;
    }

    /* The chevron/arrow button inside the sidebar header */
    [data-testid="stSidebar"] button[kind="header"],
    [data-testid="stSidebar"] > div > div > div > button,
    [data-testid="stSidebar"] section > div > button {
        display: none !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }

    /* The exact element showing "keyboard_double_arrow_right" —
       it's a Material Icons span rendered as text */
    span.material-symbols-rounded,
    span.material-icons,
    span[class*="material"] {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        height: 0 !important;
    }

    /* Catch-all: any button directly inside the sidebar wrapper
       that is NOT a user-added button (those live inside stSidebarUserContent) */
    [data-testid="stSidebar"] > div > button {
        display: none !important;
    }

    /* Keep the sidebar locked open — no shifting */
    [data-testid="stSidebar"] {
        display: block !important;
        min-width: 300px !important;
        max-width: 300px !important;
        transform: none !important;
        transition: none !important;
    }

    /* Fix checkbox visibility in dark sidebar */
    .stCheckbox {
        color: #f3f4f6 !important;
    }
    .stCheckbox label {
        color: #f3f4f6 !important;
        font-weight: 600 !important;
    }
    .stCheckbox span {
        color: #f3f4f6 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- Features and labels synced with Roomate_matching_final.ipynb ---
FEATURES = [
    "pet_match",
    "budget_diff",
    "smoking_match",
    "noise_match",
    "cleanliness_match",
    "year_diff",
    "property_match",
    "same_course_group",
    "same_region_nationality",
    "same_uni_tier",
    "same_region",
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
    "pet_match":               "Pet Match",
    "budget_diff":             "Budget Difference",
    "smoking_match":           "Smoking Match",
    "noise_match":             "Noise Match",
    "cleanliness_match":       "Cleanliness Match",
    "year_diff":               "Year Difference",
    "property_match":          "Property Match",
    "same_course_group":       "Same Course Group",
    "same_region_nationality": "Same Region/Nationality",
    "same_uni_tier":           "Same Uni Tier",
    "same_region":             "Same Region",
}

DEFAULT_WEIGHTS = {
    "pet_match": 1.0,
    "budget_diff": 1.5,
    "smoking_match": 1.5,
    "noise_match": 1.2,
    "cleanliness_match": 1.3,
    "year_diff": 0.7,
    "property_match": 1.0,
    "same_course_group": 0.5,
    "same_region_nationality": 0.7,
    "same_uni_tier": 0.5,
    "same_region": 0.7,
}

DEALBREAKER_FEATURES = [
    "pet_match",
    "smoking_match",
    "property_match",
]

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


def build_input_form(data: pd.DataFrame, key_prefix=''):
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
        key=f"{key_prefix}scenario"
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
        a_budget = st.selectbox("Budget preference", list(BUDGET_LEVEL_MAP.keys()), index=list(BUDGET_LEVEL_MAP.keys()).index(default_a["budget"]), key=f"{key_prefix}a_budget")
        a_uni_tier = st.selectbox("University tier", UNI_TIER_OPTIONS, index=UNI_TIER_OPTIONS.index(default_a["uni_tier"]), key=f"{key_prefix}a_uni_tier")
        a_region = st.selectbox("University region", REGION_OPTIONS, index=REGION_OPTIONS.index(default_a["region"]), key=f"{key_prefix}a_region")
        a_course = st.selectbox("Course group", COURSE_OPTIONS, index=COURSE_OPTIONS.index(default_a["course"]), key=f"{key_prefix}a_course")
    with a2:
        a_nationality = st.selectbox("Nationality region", NATIONALITY_OPTIONS, index=NATIONALITY_OPTIONS.index(default_a["nationality"]), key=f"{key_prefix}a_nationality")
        a_property = st.selectbox("Property preference", PROPERTY_OPTIONS, index=PROPERTY_OPTIONS.index(default_a["property"]), key=f"{key_prefix}a_property")
        a_age = st.selectbox("Age bracket", AGE_OPTIONS, index=AGE_OPTIONS.index(default_a["age"]), key=f"{key_prefix}a_age")
        a_year = st.selectbox("Year of study", YEAR_OPTIONS, index=YEAR_OPTIONS.index(default_a["year"]), key=f"{key_prefix}a_year")
    with a3:
        a_smoking = st.selectbox("Smoking preference", YN_OPTIONS, index=1 if default_a["smoking"] == "No" else 0, key=f"{key_prefix}a_smoking")
        a_pet = st.selectbox("Pet preference", YN_OPTIONS, index=1 if default_a["pet"] == "No" else 0, key=f"{key_prefix}a_pet")
        a_clean = st.selectbox("Cleanliness expectation", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_a["cleanliness"]), key=f"{key_prefix}a_clean")
        a_noise = st.selectbox("Noise tolerance", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_a["noise"]), key=f"{key_prefix}a_noise")

    st.markdown("### Person B Profile")
    b1c, b2c, b3c = st.columns(3)
    with b1c:
        b_budget = st.selectbox("Budget preference ", list(BUDGET_LEVEL_MAP.keys()), index=list(BUDGET_LEVEL_MAP.keys()).index(default_b["budget"]), key=f"{key_prefix}b_budget")
        b_uni_tier = st.selectbox("University tier ", UNI_TIER_OPTIONS, index=UNI_TIER_OPTIONS.index(default_b["uni_tier"]), key=f"{key_prefix}b_uni_tier")
        b_region = st.selectbox("University region ", REGION_OPTIONS, index=REGION_OPTIONS.index(default_b["region"]), key=f"{key_prefix}b_region")
        b_course = st.selectbox("Course group ", COURSE_OPTIONS, index=COURSE_OPTIONS.index(default_b["course"]), key=f"{key_prefix}b_course")
    with b2c:
        b_nationality = st.selectbox("Nationality region ", NATIONALITY_OPTIONS, index=NATIONALITY_OPTIONS.index(default_b["nationality"]), key=f"{key_prefix}b_nationality")
        b_property = st.selectbox("Property preference ", PROPERTY_OPTIONS, index=PROPERTY_OPTIONS.index(default_b["property"]), key=f"{key_prefix}b_property")
        b_age = st.selectbox("Age bracket ", AGE_OPTIONS, index=AGE_OPTIONS.index(default_b["age"]), key=f"{key_prefix}b_age")
        b_year = st.selectbox("Year of study ", YEAR_OPTIONS, index=YEAR_OPTIONS.index(default_b["year"]), key=f"{key_prefix}b_year")
    with b3c:
        b_smoking = st.selectbox("Smoking preference ", YN_OPTIONS, index=1 if default_b["smoking"] == "No" else 0, key=f"{key_prefix}b_smoking")
        b_pet = st.selectbox("Pet preference ", YN_OPTIONS, index=1 if default_b["pet"] == "No" else 0, key=f"{key_prefix}b_pet")
        b_clean = st.selectbox("Cleanliness expectation ", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_b["cleanliness"]), key=f"{key_prefix}b_clean")
        b_noise = st.selectbox("Noise tolerance ", LEVEL_OPTIONS, index=LEVEL_OPTIONS.index(default_b["noise"]), key=f"{key_prefix}b_noise")

    a_budget_num = float(BUDGET_LEVEL_MAP[a_budget])
    b_budget_num = float(BUDGET_LEVEL_MAP[b_budget])
    bdiff = abs(a_budget_num - b_budget_num)
    property_match = int(a_property == b_property or a_property == "Any" or b_property == "Any")

    values = {
        "pet_match": int(a_pet == b_pet),
        "budget_diff": bdiff,
        "smoking_match": int(a_smoking == b_smoking),
        "noise_match": int(a_noise == b_noise),
        "cleanliness_match": int(a_clean == b_clean),
        "year_diff": abs(YEAR_TO_NUM[a_year] - YEAR_TO_NUM[b_year]),
        "property_match": property_match,
        "same_course_group": int(a_course == b_course),
        "same_region_nationality": int(a_nationality == b_nationality),
        "same_uni_tier": int(a_uni_tier == b_uni_tier),
        "same_region": int(a_region == b_region),
    }

    weights = {}
    dealbreakers = {}
    for feat in FEATURES:
        weights[feat] = DEFAULT_WEIGHTS.get(feat, 1.0)
        dealbreakers[feat] = False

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

    return pd.DataFrame([values]), profile_plot, weights, dealbreakers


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


def plot_feature_contributions(contrib_df):
    top_features = contrib_df.head(10)
    colors = ['#10b981' if x > 0 else '#ef4444' for x in top_features['contribution']]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(top_features)), top_features['contribution'], color=colors)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature_label'])
    ax.set_xlabel('Contribution to Compatibility', fontweight='bold')
    ax.set_title('Feature Contributions to Prediction (SHAP-like)', fontweight='bold', fontsize=12)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.grid(axis='x', alpha=0.3)

    for i, (bar, val) in enumerate(zip(bars, top_features['contribution'])):
        ax.text(val, i, f' {val:.3f}', va='center', ha='left' if val > 0 else 'right', fontweight='bold')

    plt.tight_layout()
    return fig


def plot_contribution_distribution(contrib_df):
    fig, ax = plt.subplots(figsize=(10, 5))

    positives = contrib_df[contrib_df['contribution'] > 0].sort_values('contribution', ascending=False)
    negatives = contrib_df[contrib_df['contribution'] < 0].sort_values('contribution', ascending=True)

    ax.barh(range(len(positives)), positives['contribution'].values, color='#10b981', label='Positive Impact')

    offset = len(positives)
    ax.barh(range(offset, offset + len(negatives)), negatives['contribution'].values, color='#ef4444', label='Negative Impact')

    all_labels = list(positives['feature_label'].values) + list(negatives['feature_label'].values)
    ax.set_yticks(range(len(all_labels)))
    ax.set_yticklabels(all_labels, fontsize=9)
    ax.set_xlabel('Contribution Score', fontweight='bold')
    ax.set_title('All Features: Positive vs Negative Impact', fontweight='bold', fontsize=12)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.legend()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    return fig


def plot_prediction_probability(prob_high, pred):
    fig, ax = plt.subplots(figsize=(10, 2))

    width = prob_high
    color = '#10b981' if pred == 1 else '#ef4444'
    ax.barh([0], [width], height=0.5, color=color, label='Compatibility Probability')
    ax.barh([0], [1-width], left=[width], height=0.5, color='#e5e7eb', label='Uncertainty')

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel('Probability', fontweight='bold')
    ax.set_title(f'Model Confidence: {prob_high:.1%} {"High Compatibility" if pred == 1 else "Low Compatibility"}',
                 fontweight='bold', fontsize=12, color=color)
    ax.set_yticks([])

    ax.text(prob_high/2, 0, f'{prob_high:.1%}', va='center', ha='center', fontweight='bold', fontsize=14, color='white')

    plt.tight_layout()
    return fig


def main():

    # --- HEADER ---
    st.markdown('<div class="main-title">Roommate Compatibility XAI Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Interactive demo with business logic, XAI, and a modern UI</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-card"><div class="hero-title">Product Demo Mode</div><div class="hero-sub">Use plain-language inputs, get instant compatibility verdict, and explain decisions with transparent AI reasoning.</div></div>', unsafe_allow_html=True)

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown("<h3 style='margin-bottom:0.2rem;'>Preferences & Settings</h3>", unsafe_allow_html=True)
        st.markdown("<div style='margin-bottom:0.7rem;'>Adjust feature importance and set dealbreakers.</div>", unsafe_allow_html=True)
        user_weights = {}
        user_dealbreakers = {}
        for feat in FEATURES:
            col1, col2 = st.columns([3, 1])
            with col1:
                user_weights[feat] = st.slider(f"{FEATURE_LABELS[feat]}", 0.0, 2.0, DEFAULT_WEIGHTS[feat], 0.1, help=f"How important is {FEATURE_LABELS[feat]}?", key=f"weight_{feat}")
            with col2:
                if feat in DEALBREAKER_FEATURES:
                    user_dealbreakers[feat] = st.checkbox("🚫", value=False, help=f"Dealbreaker: must match on {FEATURE_LABELS[feat]}", key=f"dealbreaker_{feat}")
                else:
                    user_dealbreakers[feat] = False
        st.markdown("<div style='height:1.2rem;'></div>", unsafe_allow_html=True)
        st.markdown("---")
        dark_mode = st.toggle("🌙 Dark Mode (beta)", value=False, key="dark_toggle")
        if dark_mode:
            st.markdown("""<style>body, .stApp { background: #18181b !important; color: #f3f4f6 !important; }</style>""", unsafe_allow_html=True)

    # --- MAIN TABS ---
    tab1, tab2, tab3, tab4 = st.tabs(["Predict & Explain", "What-if Analysis", "Global XAI", "Summary & Export"])

    # Load data
    try:
        data = pd.read_csv("roommate_data.csv")
    except:
        np.random.seed(42)
        n_samples = 200
        data = pd.DataFrame({
            "pet_match": np.random.randint(0, 2, n_samples),
            "budget_diff": np.random.uniform(0, 600, n_samples),
            "smoking_match": np.random.randint(0, 2, n_samples),
            "noise_match": np.random.randint(0, 2, n_samples),
            "cleanliness_match": np.random.randint(0, 2, n_samples),
            "year_diff": np.random.randint(0, 5, n_samples),
            "property_match": np.random.randint(0, 2, n_samples),
            "same_course_group": np.random.randint(0, 2, n_samples),
            "same_region_nationality": np.random.randint(0, 2, n_samples),
            "same_uni_tier": np.random.randint(0, 2, n_samples),
            "same_region": np.random.randint(0, 2, n_samples),
            "target": np.random.randint(0, 2, n_samples),
        })

    model, X_train, X_test, y_train, y_test, perm_df = train_model(data)

    # --- TAB 1: QUICK COMPATIBILITY CHECK ---
    with tab1:
        st.subheader("⚡ Quick Compatibility Check")
        st.markdown("Get an instant compatibility verdict for a roommate pair with detailed XAI analysis.")

        x_input, profile_plot, _, _ = build_input_form(data, key_prefix='predict_')

        check = st.button("🎯 Check Compatibility Now", type="primary", key="predict_check", use_container_width=True)
        if check:
            dealbreaker_violated = False
            violated_feats = []
            for feat in DEALBREAKER_FEATURES:
                if user_dealbreakers.get(feat, False) and x_input.iloc[0][feat] == 0:
                    dealbreaker_violated = True
                    violated_feats.append(FEATURE_LABELS[feat])
            weighted_sum = 0
            total_weight = 0
            for feat in FEATURES:
                if feat in DEALBREAKER_FEATURES and user_dealbreakers.get(feat, False):
                    continue
                weighted_sum += x_input.iloc[0][feat] * user_weights[feat]
                total_weight += user_weights[feat]
            compatibility_score = weighted_sum / total_weight if total_weight > 0 else 0

            prob_high = float(model.predict_proba(x_input)[0, 1])
            pred = int(prob_high >= 0.5)
            verdict = "✅ HIGH COMPATIBILITY" if pred == 1 else "❌ LOW COMPATIBILITY"
            confidence = "High" if (prob_high >= 0.75 or prob_high <= 0.25) else "Medium"

            st.markdown("---")
            st.markdown("### 📊 Prediction Results")
            c1, c2, c3 = st.columns([1, 1, 1])
            with c1:
                st.metric("Verdict", verdict)
            with c2:
                st.metric("Confidence", confidence)
            with c3:
                st.metric("Score", f"{compatibility_score:.2f}")

            if dealbreaker_violated:
                st.error(f"⚠️ DEALBREAKER VIOLATED: {', '.join(violated_feats)}")
            else:
                st.success("✅ No dealbreakers violated!")

            st.markdown("---")
            st.markdown("### 🔬 Explainable AI (XAI) Analysis")

            reasons = local_reasoning(model, x_input)

            st.markdown("#### 1️⃣ Model Prediction Confidence")
            fig_prob = plot_prediction_probability(prob_high, pred)
            st.image(fig_to_png_bytes(fig_prob))
            plt.close(fig_prob)

            st.markdown("#### 2️⃣ Top 10 Feature Contributions")
            st.markdown("*Shows which features most influenced the model's decision (positive = help compatibility, negative = hurt it)*")
            fig_contrib = plot_feature_contributions(reasons)
            st.image(fig_to_png_bytes(fig_contrib))
            plt.close(fig_contrib)

            st.markdown("#### 3️⃣ Complete Feature Impact Distribution")
            st.markdown("*Full breakdown of all features and their impact on the decision*")
            fig_dist = plot_contribution_distribution(reasons)
            st.image(fig_to_png_bytes(fig_dist))
            plt.close(fig_dist)

            st.markdown("#### 4️⃣ Textual Explanation")
            top = reasons.head(10)
            positives = top[top["contribution"] > 0]
            negatives = top[top["contribution"] < 0]

            col_text1, col_text2 = st.columns(2)

            with col_text1:
                st.markdown("**✅ Factors Helping Compatibility:**")
                if len(positives) > 0:
                    for idx, (_, row) in enumerate(positives.iterrows(), 1):
                        strength = contribution_strength(row['contribution'])
                        st.markdown(f"""
                        **{idx}. {row['feature_label']}** ({strength} positive)
                        - Contribution: `{row['contribution']:.4f}`
                        - Impact: This feature **increases** the compatibility score
                        """)
                else:
                    st.info("No strong positive factors found.")

            with col_text2:
                st.markdown("**❌ Factors Hurting Compatibility:**")
                if len(negatives) > 0:
                    for idx, (_, row) in enumerate(negatives.iterrows(), 1):
                        strength = contribution_strength(row['contribution'])
                        st.markdown(f"""
                        **{idx}. {row['feature_label']}** ({strength} negative)
                        - Contribution: `{row['contribution']:.4f}`
                        - Impact: This feature **decreases** the compatibility score
                        """)
                else:
                    st.info("No strong negative factors found.")

            st.markdown("---")
            st.markdown("#### 5️⃣ Detailed Mismatch Analysis")
            mismatches = [f for f in FEATURES if x_input.iloc[0][f] == 0]
            if mismatches:
                st.markdown("**Areas where the pair does NOT match:**")
                for f in mismatches:
                    chip_class = "bad-chip" if user_dealbreakers.get(f, False) else "neutral-chip"
                    st.markdown(f'<span class="{chip_class} score-chip">{FEATURE_LABELS[f]}</span>', unsafe_allow_html=True)
            else:
                st.success("✅ Perfect match on all features!")

            st.markdown("---")
            st.markdown("### 6️⃣ Full Technical XAI Data")
            show_tech = st.checkbox("📋 Show Detailed Coefficients & Raw Contributions", value=False, key="show_tech_predict")
            if show_tech:
                st.success("✅ Technical data loaded!")

                col_tech1, col_tech2 = st.columns(2)

                with col_tech1:
                    st.markdown("**Feature Contributions Table:**")
                    display_df = reasons[['feature_label', 'contribution', 'abs_contribution']].copy()
                    display_df.columns = ['Feature', 'Contribution', 'Abs Value']
                    st.dataframe(display_df, use_container_width=True)

                with col_tech2:
                    st.markdown("**Model Coefficients (Logistic Regression):**")
                    coef_df = pd.DataFrame({
                        'Feature': x_input.columns,
                        'Coefficient': model.coef_[0],
                        'Input': x_input.iloc[0].values
                    })
                    st.dataframe(coef_df, use_container_width=True)

    # --- TAB 2: WHAT-IF ANALYSIS ---
    with tab2:
        st.subheader("🔄 What-If Analysis & Model Insights")
        st.markdown("Explore how different profile changes affect compatibility. See detailed XAI explanations and model behavior.")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Scenario 1: Base Profile")
            x_input_1, profile_plot_1, _, _ = build_input_form(data, key_prefix='whatif_1_')

        with col_b:
            st.markdown("#### Scenario 2: Modified Profile")
            x_input_2, profile_plot_2, _, _ = build_input_form(data, key_prefix='whatif_2_')

        st.markdown("---")
        st.markdown("### 📊 Profile Comparison")

        col_viz1, col_viz2 = st.columns(2)
        with col_viz1:
            st.markdown("**Scenario 1 Visual**")
            fig_pair_1 = render_profile_comparison(profile_plot_1)
            st.image(fig_to_png_bytes(fig_pair_1))
            plt.close(fig_pair_1)

        with col_viz2:
            st.markdown("**Scenario 2 Visual**")
            fig_pair_2 = render_profile_comparison(profile_plot_2)
            st.image(fig_to_png_bytes(fig_pair_2))
            plt.close(fig_pair_2)

        st.markdown("---")

        if st.button("🔍 Analyze What-If Scenarios", type="primary", key="whatif_check", use_container_width=True):
            st.markdown("### 📈 Scenario Results & XAI Analysis")

            col_s1, col_s2 = st.columns(2)

            with col_s1:
                st.markdown("#### Scenario 1 Results")
                prob_1 = float(model.predict_proba(x_input_1)[0, 1])
                pred_1 = int(prob_1 >= 0.5)
                verdict_1 = "✅ High Compat" if pred_1 == 1 else "❌ Low Compat"

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Verdict", verdict_1)
                with m2:
                    st.metric("Prob", f"{prob_1:.2%}")
                with m3:
                    st.metric("Model Score", f"{prob_1:.3f}")

                st.markdown("**XAI - Top Drivers:**")
                reasons_1 = local_reasoning(model, x_input_1)
                top_1 = reasons_1.head(5)
                positives_1 = top_1[top_1["contribution"] > 0].head(2)
                negatives_1 = top_1[top_1["contribution"] < 0].head(2)

                if len(positives_1) > 0:
                    st.markdown("✅ Helping:")
                    for _, row in positives_1.iterrows():
                        st.write(f"  • {row['feature_label']}: {contribution_strength(row['contribution'])}")

                if len(negatives_1) > 0:
                    st.markdown("❌ Hurting:")
                    for _, row in negatives_1.iterrows():
                        st.write(f"  • {row['feature_label']}: {contribution_strength(row['contribution'])}")

            with col_s2:
                st.markdown("#### Scenario 2 Results")
                prob_2 = float(model.predict_proba(x_input_2)[0, 1])
                pred_2 = int(prob_2 >= 0.5)
                verdict_2 = "✅ High Compat" if pred_2 == 1 else "❌ Low Compat"

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("Verdict", verdict_2)
                with m2:
                    st.metric("Prob", f"{prob_2:.2%}")
                with m3:
                    st.metric("Model Score", f"{prob_2:.3f}")

                st.markdown("**XAI - Top Drivers:**")
                reasons_2 = local_reasoning(model, x_input_2)
                top_2 = reasons_2.head(5)
                positives_2 = top_2[top_2["contribution"] > 0].head(2)
                negatives_2 = top_2[top_2["contribution"] < 0].head(2)

                if len(positives_2) > 0:
                    st.markdown("✅ Helping:")
                    for _, row in positives_2.iterrows():
                        st.write(f"  • {row['feature_label']}: {contribution_strength(row['contribution'])}")

                if len(negatives_2) > 0:
                    st.markdown("❌ Hurting:")
                    for _, row in negatives_2.iterrows():
                        st.write(f"  • {row['feature_label']}: {contribution_strength(row['contribution'])}")

            st.markdown("---")
            st.markdown("### 🔄 What Changed?")

            delta_prob = prob_2 - prob_1
            delta_direction = "📈 Improved" if delta_prob > 0 else "📉 Declined" if delta_prob < 0 else "➡️ No Change"

            col_delta1, col_delta2, col_delta3 = st.columns(3)
            with col_delta1:
                st.metric("Probability Change", f"{delta_prob:+.2%}")
            with col_delta2:
                st.metric("Direction", delta_direction)
            with col_delta3:
                st.metric("|Change|", f"{abs(delta_prob):.2%}")

            st.markdown("**Feature Changes:**")
            feature_changes = []
            for feat in FEATURES:
                val_1 = x_input_1.iloc[0][feat]
                val_2 = x_input_2.iloc[0][feat]
                if abs(val_1 - val_2) > 0.01:
                    feature_changes.append({
                        "Feature": FEATURE_LABELS[feat],
                        "Scenario 1": f"{val_1:.2f}",
                        "Scenario 2": f"{val_2:.2f}",
                        "Change": f"{val_2 - val_1:+.2f}"
                    })

            if feature_changes:
                st.dataframe(pd.DataFrame(feature_changes), use_container_width=True)
            else:
                st.info("No feature changes between scenarios.")

            st.markdown("---")
            st.markdown("### 📊 Full Technical Analysis")
            show_full_xai = st.checkbox("📋 Show Complete XAI Details (Technical)", value=False, key="whatif_full_xai")
            if show_full_xai:
                col_xai1, col_xai2 = st.columns(2)
                with col_xai1:
                    st.markdown("**Scenario 1 - All Contributions:**")
                    st.dataframe(reasons_1, use_container_width=True)
                with col_xai2:
                    st.markdown("**Scenario 2 - All Contributions:**")
                    st.dataframe(reasons_2, use_container_width=True)

    # --- TAB 3: GLOBAL XAI ---
    with tab3:
        st.subheader("Global XAI: Feature Importances & PDP")
        st.markdown("Global explanations show which features are most important for compatibility across all pairs.")
        st.markdown("#### Permutation Feature Importances:")
        st.dataframe(perm_df, use_container_width=True)
        st.markdown("#### Partial Dependence Plot (PDP):")
        pdp_feats = ["budget_diff", "cleanliness_match", "noise_match", "smoking_match", "property_match"]
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        PartialDependenceDisplay.from_estimator(model, X_test, features=pdp_feats, kind="average", ax=ax2)
        st.pyplot(fig2)
        plt.close(fig2)

    # --- TAB 4: SUMMARY & EXPORT ---
    with tab4:
        st.subheader("Business Insights & Export")
        st.markdown("#### Key Findings:")
        st.markdown("""
        1. **Budget alignment** is the strongest driver. Smaller budget gaps → higher compatibility.
        2. **Lifestyle matches** (cleanliness, smoking, noise) collectively drive compatibility quality.
        3. **Same region & same uni tier** show moderate positive effects.
        4. **Year difference** has low global impact but matters in edge cases.
        5. **Property match** shows a clear threshold effect in the PDP.
        """)
        st.markdown("#### Recommendations:")
        st.markdown("""
        - Filter by budget range first, then rank by lifestyle compatibility (cleanliness → noise → smoking).
        - Use region and university tier as secondary tie-breakers.
        - Highlight dealbreakers and allow user weighting for a personalized experience.
        """)
        st.markdown("#### Export Report:")
        st.markdown("""
        <style>
        .stButton > button {
            background: #2563eb !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
            padding: 10px 20px !important;
            width: 100% !important;
            opacity: 1 !important;
        }
        .stButton > button:hover {
            background: #1d4ed8 !important;
        }
        </style>
        """, unsafe_allow_html=True)
        if st.button("Export as PDF (screenshot)", key="export_pdf_btn", use_container_width=True):
            st.info("Use your browser's Print to PDF feature to save this page as a PDF report.")
        st.markdown("---")
        st.caption("Use this app for presentation/demo. Final grading still depends on notebook analysis and interpretation quality.")


if __name__ == "__main__":
    main()