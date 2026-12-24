import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_URL = (
    "https://raw.githubusercontent.com/fuadhasyim6900/Portofolio-Fuad/main/"
    "Final%20Project%20Data%20Science/dataset/"
)
MODEL_PATH = "gradient_boosting_tuned_new.pkl"
PORTFOLIO_URL = "https://fuad-hasyim-portfolio.vercel.app/"
CODE_URL = "https://github.com/fuadhasyim6900/streamlit-credit-approval"

# Income range the model has actually seen (rows above the limit were removed as outliers in training)
INCOME_MIN, INCOME_MAX = 27_000, 535_000

# Label shown in the app -> value used in the dataset
MARITAL = {
    "Married": "Married",
    "Single / not married": "Single / not married",
    "Civil marriage": "Civil marriage",
    "Separated": "Separated",
    "Widowed": "Widow",
}
DWELLING = {
    "House / apartment": "House / apartment",
    "Living with parents": "With parents",
    "Municipal apartment": "Municipal apartment",
    "Rented apartment": "Rented apartment",
    "Office apartment": "Office apartment",
    "Co-op apartment": "Co-op apartment",
}
EMPLOYMENT = ["Working", "Commercial associate", "Pensioner", "State servant", "Student"]
EDUCATION = {
    "Secondary school": "Secondary / secondary special",
    "Higher education": "Higher education",
    "Incomplete higher": "Incomplete higher",
    "Lower secondary": "Lower secondary",
    "Academic degree": "Academic degree",
}

ONE_HOT = [
    "Gender", "Marital status", "Dwelling", "Employment status", "Has a car",
    "Has a property", "Has a work phone", "Has a phone", "Has an email",
]
OUTLIER = ["Family member count", "Income", "Employment length"]
UNUSED = ["Has a mobile phone", "Children count", "Job title", "Account age"]

st.set_page_config(page_title="Credit Card Approval", page_icon="💳", layout="wide")


# ---------------------------------------------------------------------------
# Data, preprocessing and model
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading reference data...")
def load_train():
    data = pd.concat(
        [pd.read_csv(DATA_URL + "train.csv"), pd.read_csv(DATA_URL + "test.csv")], ignore_index=True
    )
    train, _ = train_test_split(data, test_size=0.2, random_state=42)
    return train.reset_index(drop=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return joblib.load(MODEL_PATH)


def prepare(train, profile):
    """Apply the training-time preprocessing and return the one row for this applicant.

    The steps match the training notebook. SMOTE is left out because it only adds
    synthetic training rows and never changes the applicant's own row.
    """
    df = pd.concat([train, pd.DataFrame([profile], columns=train.columns)], ignore_index=True)

    q1, q3 = df[OUTLIER].quantile(0.25), df[OUTLIER].quantile(0.75)
    iqr = q3 - q1
    outlier = ((df[OUTLIER] < q1 - 3 * iqr) | (df[OUTLIER] > q3 + 3 * iqr)).any(axis=1)
    df = df[~outlier].drop(columns=UNUSED).copy()

    df[["Employment length", "Age"]] = df[["Employment length", "Age"]].abs()
    df.loc[df["Employment length"] == 365243, "Employment length"] = 0
    df[["Income", "Age"]] = np.cbrt(df[["Income", "Age"]])
    for col in ["Has a work phone", "Has a phone", "Has an email"]:
        df[col] = df[col].map({1: "Y", 0: "N"})

    encoder = OneHotEncoder().fit(df[ONE_HOT])
    one_hot = pd.DataFrame(
        encoder.transform(df[ONE_HOT]).toarray(),
        columns=encoder.get_feature_names_out(ONE_HOT),
        index=df.index,
    )
    df = pd.concat([one_hot, df.drop(columns=ONE_HOT)], axis=1)
    df["Education level"] = OrdinalEncoder().fit_transform(df[["Education level"]]).ravel()
    scale = ["Age", "Income", "Employment length"]
    df[scale] = MinMaxScaler().fit_transform(df[scale])
    return df.loc[df["ID"] == 0].drop(columns=["ID", "Is high risk"])


def predict(profile):
    row = prepare(load_train(), profile)
    model = load_model()
    return int(model.predict(row)[0]), float(model.predict_proba(row)[0, 1])


# ---------------------------------------------------------------------------
# Look and feel (same red / neutral identity as the portfolio)
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp h1, .stApp h2, .stApp h3,
.facts, .score, .foot, .stApp [data-baseweb] { font-family: 'Plus Jakarta Sans', sans-serif; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1140px; padding: 2.5rem 1.5rem 3rem; }

.hero { background: #18181B; border-radius: 24px; padding: 34px 38px; margin-bottom: 8px; }
.hero h1 { color: #fff; font-size: 2.3rem; font-weight: 800; letter-spacing: -.03em; line-height: 1.15; padding: 0; margin: 0 0 10px; }
.hero p { color: #C4C4CC; font-size: 1rem; line-height: 1.6; max-width: 72ch; margin: 0; }
.facts { display: flex; flex-wrap: wrap; gap: 14px 40px; margin-top: 24px; padding-top: 20px; border-top: 1px solid #3F3F46; }
.facts b, .facts span, .score span { font-family: inherit; }
.facts b { display: block; color: #fff; font-size: 1.15rem; font-weight: 800; }
.facts span { color: #A1A1AA; font-size: .82rem; }

[class*="st-key-card"] { background: #fff; border: 1px solid #E8E8EB; border-radius: 20px; padding: 22px 24px 26px; }
[class*="st-key-card"] * { max-width: 100%; }
[class*="st-key-card"] .stElementContainer, [class*="st-key-card"] .stElementContainer > div { width: 100% !important; }
.sec { font-size: 1.05rem; font-weight: 800; color: #18181B; margin: 0 0 6px; }
[data-testid="stWidgetLabel"] p { font-weight: 600; font-size: .88rem; color: #3F3F46; }
[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] { background: #F7F7F8; border-radius: 12px; border-color: #E4E4E7; }
[data-testid="stNumberInputContainer"] input { background: #F7F7F8; }

.stButton button { border-radius: 999px; font-weight: 700; padding: .75rem 1rem; }
.stButton button:focus-visible { outline: 3px solid #FCA5A5; outline-offset: 2px; }

.res { border-radius: 16px; padding: 22px; }
.res h2 { font-size: 1.5rem; font-weight: 800; letter-spacing: -.02em; padding: 0; margin: 0 0 6px; }
.res p { margin: 0; font-size: .92rem; line-height: 1.55; }
.res.ok { background: #ECFDF5; } .res.ok h2 { color: #047857; } .res.ok p { color: #065F46; }
.res.no { background: #FEF2F2; } .res.no h2 { color: #B91C1C; } .res.no p { color: #7F1D1D; }
.res.idle { background: #F7F7F8; } .res.idle h2 { color: #18181B; font-size: 1.15rem; } .res.idle p { color: #52525B; }
.score { display: flex; justify-content: space-between; font-size: .88rem; font-weight: 600; color: #3F3F46; margin: 18px 0 8px; }
.bar { height: 10px; border-radius: 99px; background: #E4E4E7; position: relative; }
.bar i { display: block; height: 100%; border-radius: 99px; }
.bar u { position: absolute; left: 50%; top: -4px; width: 2px; height: 18px; background: #18181B; }
.note { font-size: .8rem; line-height: 1.55; color: #63636B; margin: 12px 0 0; }
.foot { text-align: center; font-size: .85rem; color: #63636B; padding-top: 18px; }
.foot a { color: #DC2626; font-weight: 600; text-decoration: none; }

@media (min-width: 900px) { .st-key-card_result { position: sticky; top: 24px; } }
@media (max-width: 640px) { .hero { padding: 26px 22px; } .hero h1 { font-size: 1.75rem; } }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero">
  <h1>Credit Card Approval Prediction</h1>
  <p>Fill in an applicant's profile to see whether the model would approve them or flag them as high risk.</p>
  <div class="facts">
    <div><b>36,457</b><span>applicants in the dataset</span></div>
    <div><b>1.7%</b><span>of them are high risk</span></div>
    <div><b>Gradient Boosting</b><span>tuned classifier</span></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


def section(title):
    st.markdown(f'<p class="sec">{title}</p>', unsafe_allow_html=True)


YES_NO = ["Yes", "No"]
left, right = st.columns([1.75, 1], gap="medium")

with left:
    with st.container(key="card_personal"):
        section("Personal details")
        a, b = st.columns(2, gap="medium")
        gender = a.radio("Gender", ["Male", "Female"], horizontal=True)
        age = b.slider("Age", 21, 68, 42)
        marital = a.selectbox("Marital status", list(MARITAL))
        family = b.selectbox("Family members", [1, 2, 3, 4, 5, 6], index=1)
        education = a.selectbox("Education", list(EDUCATION))
        dwelling = b.selectbox("Housing", list(DWELLING))

    with st.container(key="card_finance"):
        section("Work and income")
        a, b = st.columns(2, gap="medium")
        employment = a.selectbox("Employment status", EMPLOYMENT)
        income = b.number_input(
            "Annual income",
            min_value=INCOME_MIN,
            max_value=INCOME_MAX,
            value=157_500,
            step=5_000,
            help=f"The model was trained on incomes from {INCOME_MIN:,} to about {INCOME_MAX:,}.",
        )
        if employment == "Pensioner":
            years = None
            st.caption("Years employed is not used for pensioners.")
        else:
            years = st.slider("Years employed", 0, 30, 6)

    with st.container(key="card_assets"):
        section("Assets and contact")
        a, b = st.columns(2, gap="medium")
        car = a.radio("Owns a car", YES_NO, horizontal=True)
        prop = b.radio("Owns a property", YES_NO, horizontal=True)
        a, b, c = st.columns(3)
        work_phone = a.radio("Work phone", YES_NO, index=1, horizontal=True)
        phone = b.radio("Home phone", YES_NO, index=1, horizontal=True)
        email = c.radio("Email", YES_NO, index=1, horizontal=True)

profile = {
    "ID": 0,
    "Gender": gender[0],
    "Has a car": car[0],
    "Has a property": prop[0],
    "Children count": 0,
    "Income": float(income),
    "Employment status": employment,
    "Education level": EDUCATION[education],
    "Marital status": MARITAL[marital],
    "Dwelling": DWELLING[dwelling],
    "Age": -age * 365.25,
    "Employment length": 365243 if years is None else -years * 365.25,
    "Has a mobile phone": 1,
    "Has a work phone": int(work_phone == "Yes"),
    "Has a phone": int(phone == "Yes"),
    "Has an email": int(email == "Yes"),
    "Job title": "",
    "Family member count": float(family),
    "Account age": 0.0,
    "Is high risk": 0,
}

with right:
    with st.container(key="card_result"):
        section("Result")
        if st.button("Check approval", type="primary", use_container_width=True):
            with st.spinner("Checking the profile..."):
                try:
                    st.session_state.result = (profile, *predict(profile))
                except Exception as error:
                    st.session_state.pop("result", None)
                    st.error(f"The prediction could not be completed: {error}")

        saved = st.session_state.get("result")
        if saved and saved[0] == profile:
            _, label, risk = saved
            css, title, text, color = (
                ("ok", "Approved", "The model sees this profile as low risk.", "#10B981")
                if label == 0
                else ("no", "Not approved", "The model flags this profile as high risk.", "#DC2626")
            )
            shown = "< 1%" if risk < 0.01 else "> 99%" if risk > 0.99 else f"{risk:.0%}"
            st.markdown(
                f"""
<div class="res {css}"><h2>{title}</h2><p>{text}</p></div>
<div class="score"><span>Model risk score</span><span>{shown}</span></div>
<div class="bar"><i style="width:{max(risk * 100, 2):.0f}%;background:{color}"></i><u></u></div>
<p class="note">Above the 50% mark, the application is not approved. The model was trained on balanced data,
so read the score as a ranking, not as a real-world default rate.</p>
""",
                unsafe_allow_html=True,
            )
        elif saved:
            st.markdown(
                '<div class="res idle"><h2>Profile changed</h2>'
                "<p>Select Check approval again to update the result.</p></div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="res idle"><h2>No result yet</h2>'
                "<p>Complete the profile, then select Check approval.</p></div>",
                unsafe_allow_html=True,
            )
        st.markdown(
            '<p class="note">Portfolio demo. Not a real credit decision.</p>', unsafe_allow_html=True
        )

st.markdown(
    f'<div class="foot">Built by Fuad Hasyim · <a href="{PORTFOLIO_URL}">Portfolio</a> · '
    f'<a href="{CODE_URL}">Source code</a></div>',
    unsafe_allow_html=True,
)
