import streamlit as st
import pandas as pd
import joblib
import shap
import sqlite3
import hashlib
from datetime import datetime
from pathlib import Path

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="CreditSight",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- DESIGN --------------------
st.markdown("""
<style>
.stApp { background: #f5f8ff; color: #172554; }
[data-testid="stSidebar"] { background: #102a56; }
[data-testid="stSidebar"] * { color: white !important; }
.hero {
    background: linear-gradient(115deg,#102a56,#2563eb);
    padding: 30px; border-radius: 18px; color: white; margin-bottom: 22px;
}
.hero h1 { color: white; margin: 0; }
.hero p { color: #e6efff; font-size: 16px; margin-bottom: 0; }
.panel {
    background: white; border: 1px solid #e2e8f0; border-radius: 15px;
    padding: 20px; margin-bottom: 15px;
}
.small-muted { color: #64748b; font-size: 14px; }
div.stButton > button {
    background: #2563eb; color: white; border: 0; border-radius: 9px;
    padding: 0.55rem 1.1rem; font-weight: 600;
}
div.stButton > button:hover { background: #1d4ed8; color: white; }
</style>
""", unsafe_allow_html=True)

# -------------------- DATABASE --------------------
DB_PATH = Path("creditsight.db")

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL,
                created_at TEXT NOT NULL,
                loan_amnt REAL,
                annual_inc REAL,
                dti_ratio REAL,
                credit_utilization REAL,
                open_acc INTEGER,
                total_acc INTEGER,
                credit_history_length INTEGER,
                result TEXT,
                probability REAL
            )
        """)

def hash_password(password):
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def create_user(name, email, password):
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users (name,email,password_hash) VALUES (?,?,?)",
                (name.strip(), email.strip().lower(), hash_password(password))
            )
        return True
    except sqlite3.IntegrityError:
        return False

def authenticate(email, password):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT name,email FROM users WHERE email=? AND password_hash=?",
            (email.strip().lower(), hash_password(password))
        ).fetchone()
    return row

def get_user_name(email):
    with get_connection() as conn:
        row = conn.execute("SELECT name FROM users WHERE email=?", (email,)).fetchone()
    return row[0] if row else "User"

def save_prediction(email, values, result, probability):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO predictions (
                email,created_at,loan_amnt,annual_inc,dti_ratio,
                credit_utilization,open_acc,total_acc,credit_history_length,
                result,probability
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
        """, (
            email, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            values["loan_amnt"], values["annual_inc"], values["dti_ratio"],
            values["credit_utilization"], values["open_acc"], values["total_acc"],
            values["credit_history_length"], result, probability
        ))

def load_history(email):
    with get_connection() as conn:
        return pd.read_sql_query(
            """SELECT created_at AS Date, loan_amnt AS Loan_Amount,
               annual_inc AS Annual_Income, result AS Prediction,
               probability AS Default_Probability
               FROM predictions WHERE email=? ORDER BY id DESC""",
            conn, params=(email,)
        )

init_db()

# -------------------- MODEL --------------------
@st.cache_resource
def load_model():
    model_path = Path("models/credit_default_model.pkl")
    if not model_path.exists():
        return None
    return joblib.load(model_path)

model = load_model()

# -------------------- SESSION STATE --------------------
for key, value in {
    "logged_in": False,
    "email": "",
    "page": "Home",
    "last_result": None
}.items():
    if key not in st.session_state:
        st.session_state[key] = value

# -------------------- AUTH SCREENS --------------------
def auth_screen():
    st.markdown("""
    <div class="hero">
      <h1>CreditSight</h1>
      <p>AI-Based Loan Default Risk Predictor</p>
    </div>
    """, unsafe_allow_html=True)

    login_tab, signup_tab = st.tabs(["Login", "Sign Up"])

    with login_tab:
        st.subheader("Welcome back")
        email = st.text_input("Email address", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        if st.button("Login", key="login_btn"):
            user = authenticate(email, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.email = user[1]
                st.session_state.page = "Home"
                st.success("Login successful.")
                st.rerun()
            else:
                st.error("Email or password is incorrect.")

    with signup_tab:
        st.subheader("Create your account")
        name = st.text_input("Full name", key="signup_name")
        email_new = st.text_input("Email address", key="signup_email")
        password_new = st.text_input("Create password", type="password", key="signup_password")
        confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
        if st.button("Create Account", key="signup_btn"):
            if not name.strip() or not email_new.strip() or not password_new:
                st.warning("Please fill in all fields.")
            elif len(password_new) < 6:
                st.warning("Password must contain at least 6 characters.")
            elif password_new != confirm:
                st.error("Passwords do not match.")
            elif create_user(name, email_new, password_new):
                st.success("Account created. Please log in.")
            else:
                st.error("This email is already registered.")

# -------------------- MAIN APP --------------------
if not st.session_state.logged_in:
    auth_screen()
    st.stop()

email = st.session_state.email
user_name = get_user_name(email)

with st.sidebar:
    st.markdown("## 💳 CreditSight")
    st.caption("AI Loan Risk Platform")
    st.markdown("---")
    pages = [
        "Home", "Working", "Loan Details", "AI Predictor",
        "History", "Data Download", "Personal Details"
    ]
    selected_page = st.radio(
        "NAVIGATION",
        pages,
        index=pages.index(st.session_state.page) if st.session_state.page in pages else 0
    )
    st.session_state.page = selected_page
    st.markdown("---")
    st.write(f"Signed in as **{user_name}**")
    if st.button("Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.email = ""
        st.session_state.page = "Home"
        st.rerun()

# -------------------- HOME --------------------
if st.session_state.page == "Home":
    st.markdown("""
    <div class="hero">
      <h1>Welcome to CreditSight</h1>
      <p>Smarter loan risk insights powered by Machine Learning.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write(f"Hello, **{user_name}**. Use CreditSight to explore loan default risk.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Platform", "AI Powered")
    c2.metric("Core Feature", "Risk Prediction")
    c3.metric("Explanation", "SHAP")

    # -------------------- DASHBOARD GRAPHS --------------------
    st.subheader("Loan Dataset Insights")
    dataset_files = sorted(Path("data").glob("*.csv"))
    if dataset_files:
        try:
            dashboard_data = pd.read_csv(dataset_files[0], low_memory=False)
            if "loan_status" in dashboard_data.columns:
                completed = dashboard_data[
                    dashboard_data["loan_status"].isin(["Fully Paid", "Charged Off"])
                ]
                status_counts = completed["loan_status"].value_counts()
                left_graph, right_graph = st.columns(2)
                with left_graph:
                    st.markdown("**Loan Status Distribution**")
                    st.bar_chart(status_counts)
                with right_graph:
                    st.markdown("**Default vs. Fully Paid Loans**")
                    risk_counts = pd.Series({
                        "Fully Paid": int((completed["loan_status"] == "Fully Paid").sum()),
                        "Charged Off (Default)": int((completed["loan_status"] == "Charged Off").sum())
                    })
                    st.bar_chart(risk_counts)
            else:
                st.info("Loan status column was not found in the dataset.")
        except Exception as exc:
            st.warning(f"Dataset graphs could not be loaded: {exc}")
    else:
        st.info("Place the loan CSV dataset inside the data folder to display dashboard graphs.")

    if model is not None and hasattr(model, "feature_importances_"):
        st.markdown("**Model Feature Importance**")
        feature_names = [
            "Loan Amount", "Annual Income", "DTI Ratio", "Credit Utilization",
            "Open Accounts", "Total Accounts", "Credit History Length"
        ]
        importance = pd.Series(
            model.feature_importances_, index=feature_names
        ).sort_values(ascending=False)
        st.bar_chart(importance)

    st.caption("Graphs show patterns in the available dataset and model; they are for academic demonstration.")
    st.markdown('<div class="panel"><h3>What can you do?</h3><p>Enter applicant financial details, generate a prediction, understand important factors and review previous predictions.</p></div>', unsafe_allow_html=True)
    if st.button("Start Loan Assessment"):
        st.session_state.page = "Loan Details"
        st.rerun()

# -------------------- WORKING --------------------
elif st.session_state.page == "Working":
    st.markdown('<div class="hero"><h1>How CreditSight Works</h1><p>A simple process for understanding loan default risk.</p></div>', unsafe_allow_html=True)
    steps = [
        ("01", "Enter Details", "Provide the applicant's financial and credit information."),
        ("02", "AI Analysis", "The trained machine-learning model analyses the entered values."),
        ("03", "Risk Prediction", "The system displays the model's predicted class and probability."),
        ("04", "Understand Result", "SHAP helps show which input features influenced the prediction.")
    ]
    for number, title, desc in steps:
        st.markdown(f'<div class="panel"><h3>{number} · {title}</h3><p>{desc}</p></div>', unsafe_allow_html=True)

# -------------------- LOAN DETAILS --------------------
elif st.session_state.page == "Loan Details":
    st.markdown('<div class="hero"><h1>Loan Details</h1><p>Enter applicant financial information.</p></div>', unsafe_allow_html=True)
    with st.form("loan_form"):
        col1, col2 = st.columns(2)
        with col1:
            loan_amnt = st.number_input("Loan Amount", min_value=0.0, value=10000.0, step=500.0)
            annual_inc = st.number_input("Annual Income", min_value=0.0, value=50000.0, step=1000.0)
            dti_ratio = st.number_input("Debt-to-Income Ratio", min_value=0.0, value=15.0, step=1.0)
            credit_utilization = st.number_input("Credit Utilization", min_value=0.0, value=30.0, step=1.0)
        with col2:
            open_acc = st.number_input("Open Accounts", min_value=0, value=5, step=1)
            total_acc = st.number_input("Total Accounts", min_value=0, value=10, step=1)
            credit_history_length = st.number_input("Credit History Length (years)", min_value=0, value=10, step=1)
        submitted = st.form_submit_button("Next: Predict Risk")
    if submitted:
        st.session_state.loan_values = {
            "loan_amnt": loan_amnt,
            "annual_inc": annual_inc,
            "dti_ratio": dti_ratio,
            "credit_utilization": credit_utilization,
            "open_acc": open_acc,
            "total_acc": total_acc,
            "credit_history_length": credit_history_length
        }
        st.session_state.page = "AI Predictor"
        st.rerun()

# -------------------- PREDICTOR --------------------
elif st.session_state.page == "AI Predictor":
    st.markdown('<div class="hero"><h1>AI Loan Default Predictor</h1><p>Generate a prediction using the trained model.</p></div>', unsafe_allow_html=True)
    if model is None:
        st.error("Model file not found. Please check that models/credit_default_model.pkl exists.")
    else:
        if "loan_values" not in st.session_state:
            st.info("Please enter loan details first.")
            if st.button("Go to Loan Details"):
                st.session_state.page = "Loan Details"
                st.rerun()
        else:
            values = st.session_state.loan_values
            st.markdown('<div class="panel"><h3>Applicant details</h3></div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame([values]), use_container_width=True, hide_index=True)
            if st.button("Predict Default Risk"):
                input_data = pd.DataFrame([[
                    values["loan_amnt"], values["annual_inc"], values["dti_ratio"],
                    values["credit_utilization"], values["open_acc"], values["total_acc"],
                    values["credit_history_length"]
                ]], columns=[
                    "loan_amnt", "annual_inc", "dti_ratio", "credit_utilization",
                    "open_acc", "total_acc", "credit_history_length"
                ])
                try:
                    prediction = model.predict(input_data)[0]
                    probability = float(model.predict_proba(input_data)[0][1])
                    result = "Higher Default Risk" if prediction == 1 else "Lower Default Risk"
                    st.session_state.last_result = {
                        "result": result, "probability": probability, "input_data": input_data
                    }
                    save_prediction(email, values, result, probability)
                except Exception as exc:
                    st.error(f"Prediction could not be generated: {exc}")

            result_data = st.session_state.last_result
            if result_data:
                st.markdown("---")
                if result_data["result"] == "Higher Default Risk":
                    st.error(f"**{result_data['result']}**")
                else:
                    st.success(f"**{result_data['result']}**")
                st.metric("Default Probability", f"{result_data['probability'] * 100:.2f}%")
                st.caption("This is a model estimate for educational/demo purposes, not a lending decision.")
                st.subheader("Why did the model make this prediction?")
                try:
                    explainer = shap.TreeExplainer(model)
                    shap_result = explainer(result_data["input_data"])
                    values_shap = shap_result.values
                    if values_shap.ndim == 3:
                        impacts = values_shap[0, :, 1]
                    elif values_shap.ndim == 2:
                        impacts = values_shap[0, :]
                    else:
                        impacts = values_shap.flatten()
                    explanation_df = pd.DataFrame({
                        "Feature": result_data["input_data"].columns,
                        "Impact": impacts
                    })
                    explanation_df["Absolute Impact"] = explanation_df["Impact"].abs()
                    explanation_df = explanation_df.sort_values("Absolute Impact", ascending=False)
                    st.dataframe(explanation_df[["Feature", "Impact"]], use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.warning(f"SHAP explanation is unavailable for this model: {exc}")

# -------------------- HISTORY --------------------
elif st.session_state.page == "History":
    st.markdown('<div class="hero"><h1>Prediction History</h1><p>Review your previous assessments.</p></div>', unsafe_allow_html=True)
    history = load_history(email)
    if history.empty:
        st.info("No predictions saved yet. Complete a loan assessment to see it here.")
    else:
        st.dataframe(history, use_container_width=True, hide_index=True)

# -------------------- DOWNLOAD --------------------
elif st.session_state.page == "Data Download":
    st.markdown('<div class="hero"><h1>Download Data</h1><p>Export your prediction history.</p></div>', unsafe_allow_html=True)
    history = load_history(email)
    if history.empty:
        st.info("There is no history to download yet.")
    else:
        csv_data = history.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Prediction History (CSV)",
            data=csv_data,
            file_name="creditsight_prediction_history.csv",
            mime="text/csv"
        )
        st.dataframe(history, use_container_width=True, hide_index=True)

# -------------------- PROFILE --------------------
elif st.session_state.page == "Personal Details":
    st.markdown('<div class="hero"><h1>Personal Details</h1><p>Your account information.</p></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="panel">
      <h3>{user_name}</h3>
      <p><b>Email:</b> {email}</p>
      <p class="small-muted">CreditSight user profile</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")
st.caption("CreditSight · AI-Based Loan Default Risk Predictor · Academic project demonstration")
