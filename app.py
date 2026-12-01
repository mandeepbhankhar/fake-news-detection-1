
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Fake News AI",
    page_icon="📰",
    layout="wide"
)

# ---------------- MODEL LOADING ----------------
MODEL_PATH = Path(__file__).parent / "fake_news_model.joblib"

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

# ---------------- CUSTOM DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background-color: #0b1220;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #111c2e;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
h1, h2, h3, p, label {
    color: white !important;
}
.metric-card {
    background: #17243a;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #263750;
}
.metric-title {
    color: #aab8cc;
    font-size: 14px;
}
.metric-value {
    color: white;
    font-size: 27px;
    font-weight: bold;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 22px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📰 Fake News AI")
st.sidebar.caption("Intelligent News Verification")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Detect News", "News Analytics", "About Project"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Technology")
st.sidebar.write("🐍 Python")
st.sidebar.write("🤖 Machine Learning")
st.sidebar.write("📊 Pandas & Plotly")
st.sidebar.write("⚡ Streamlit")

st.sidebar.markdown("---")
if model is not None:
    st.sidebar.success("Model Loaded")
else:
    st.sidebar.error("Model Not Found")

# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    st.title("📊 Fake News Detection Dashboard")
    st.write("Welcome to your AI-powered news verification system.")

    st.markdown("### Project Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
        <div class="metric-title">AI Model</div>
        <div class="metric-value">Active</div>
        <p>Machine Learning</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
        <div class="metric-title">Detection Types</div>
        <div class="metric-value">2</div>
        <p>FAKE and REAL</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
        <div class="metric-title">Prediction</div>
        <div class="metric-value">Instant</div>
        <p>Text Classification</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📈 Sample News Analysis")

    chart_data = pd.DataFrame({
        "Category": ["Fake News", "Real News"],
        "Count": [45, 55]
    })

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            chart_data,
            names="Category",
            values="Count",
            hole=0.55,
            title="Illustrative News Distribution"
        )
        fig.update_layout(
            paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220",
            font_color="white"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.bar(
            chart_data,
            x="Category",
            y="Count",
            title="Illustrative News Categories",
            color="Category"
        )
        fig2.update_layout(
            paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220",
            font_color="white",
            showlegend=False
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.info(
        "The charts above contain sample demonstration values, "
        "not actual model performance statistics."
    )

    if model is None:
        st.error(
            "Trained model not found. Upload "
            "fake_news_model.joblib to your GitHub repository."
        )
    else:
        st.success("Your trained model is ready to use!")

# ---------------- DETECT NEWS ----------------
elif page == "Detect News":

    st.title("🔍 Fake News Detection")
    st.write("Enter a news article to check its prediction.")

    news_text = st.text_area(
        "Enter News Article",
        placeholder="Paste your news article here...",
        height=200
    )

    if st.button("Analyze News"):

        if not news_text.strip():
            st.warning("Please enter some news text.")

        elif model is None:
            st.error("Model file not found. Please upload the model.")

        else:
            try:
                prediction = model.predict([news_text])[0]
                result = str(prediction).strip().upper()

                if result in ["FAKE", "1"]:
                    st.error("🚨 Prediction: FAKE NEWS")
                elif result in ["REAL", "0"]:
                    st.success("✅ Prediction: REAL NEWS")
                else:
                    st.info("Prediction: " + result)

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba([news_text])[0]
                    confidence = max(probabilities) * 100
                    st.progress(float(confidence / 100))
                    st.write(f"Confidence: {confidence:.2f}%")

                st.caption(
                    "AI predictions are not a guarantee of factual accuracy. "
                    "Always verify news using trusted sources."
                )

            except Exception as e:
                st.error("Prediction Error: " + str(e))
                st.warning(
                    "Your model may require a separate text vectorizer. "
                    "The training code will need to be checked."
                )

# ---------------- ANALYTICS ----------------
elif page == "News Analytics":

    st.title("📈 News Analytics")
    st.write("Sample visualization of news categories.")

    data = pd.DataFrame({
        "News Type": ["Fake", "Real", "Fake", "Real", "Fake", "Real"],
        "Articles": [20, 30, 25, 35, 15, 40],
        "Month": ["Jan", "Jan", "Feb", "Feb", "Mar", "Mar"]
    })

    fig = px.bar(
        data,
        x="Month",
        y="Articles",
        color="News Type",
        barmode="group",
        title="Sample Monthly News Analysis"
    )

    fig.update_layout(
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220",
        font_color="white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info("This is sample analytics data for demonstration.")

# ---------------- ABOUT PROJECT ----------------
elif page == "About Project":

    st.title("ℹ️ About Fake News AI")

    st.write("""
    Fake News Detection System is a Machine Learning project
    that predicts whether a news article is FAKE or REAL.

    **Main Features**
    - News text analysis
    - Fake and Real classification
    - Machine Learning prediction
    - News analytics dashboard

    **Technologies**
    - Python
    - Streamlit
    - Pandas
    - Plotly
    - Scikit-learn
    - Joblib
    """)

st.markdown("---")
st.caption("Fake News AI | BCA Final Year Project")
