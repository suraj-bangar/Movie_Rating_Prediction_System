import streamlit as st
import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns

# Configure page settings
st.set_page_config(
    page_title="Movie Rating Prediction System",
    page_icon="🎬",
    layout="centered"
)

# Load resources with caching for performance
@st.cache_data
def load_data():
    try:
        df = pd.read_csv('movies.csv')
        return df
    except FileNotFoundError:
        return None

@st.cache_resource
def load_model():
    try:
        return joblib.load('model.joblib')
    except Exception as e:
        return None

@st.cache_data
def load_metrics():
    try:
        with open('metrics.json', 'r') as f:
            return json.load(f)
    except Exception:
        return None

# Attempt to load data, model, metrics
df = load_data()
model = load_model()
metrics = load_metrics()

# --- Sidebar ---
st.sidebar.title("📌 About Project")
st.sidebar.info(
    "**Movie Rating Prediction System**\n\n"
    "This Machine Learning mini-project predicts "
    "the IMDb-style rating of a movie based on "
    "features like genre, duration, director, language, and votes."
)

st.sidebar.subheader("👤 Developers")
st.sidebar.text("Developed by SURAJ, ARYAN AND ANUJ")

st.sidebar.subheader("💻 Tech Stack")
st.sidebar.markdown(
    "- Python\n"
    "- Scikit-Learn (ML)\n"
    "- Pandas & NumPy (Data)\n"
    "- Streamlit (UI & Web App)\n"
    "- Matplotlib & Seaborn (Graphs)"
)

if metrics:
    st.sidebar.subheader("📊 Model Performance")
    st.sidebar.success(f"**R² Score:** {metrics.get('r2_score', 'N/A')}")
    st.sidebar.caption("An R² score closer to 1.0 indicates higher predictive accuracy.")

# --- Main App ---
st.title("🎬 Movie Rating Prediction System")
st.markdown("Predict how audiences will rate a movie based on its characteristics!")

if df is None or model is None:
    st.error("⚠️ Necessary project files (dataset or model) are missing. Please run `generate_data.py` and `train_model.py` first.")
    st.stop()

st.divider()

# --- Input Section ---
st.header("📝 Input Movie Details")

# Extract unique values for dropdowns directly from the dataframe
genres = sorted(df['genre'].unique().tolist())
directors = sorted(df['director'].unique().tolist())
languages = sorted(df['language'].unique().tolist())

col1, col2 = st.columns(2)

with col1:
    genre = st.selectbox("Genre", genres)
    director = st.selectbox("Director", directors)
    language = st.selectbox("Language", languages)

with col2:
    duration = st.number_input("Duration (minutes)", min_value=1, max_value=500, value=120, step=1)
    votes = st.number_input("Number of Votes", min_value=1, value=1000, step=100)
    year = st.number_input("Release Year", min_value=1880, max_value=2030, value=2023, step=1)

# Validation check
inputs_valid = True
if duration < 40 or duration > 300:
    st.warning("⚠️ Unusual movie duration. Standard movies are between 40 and 300 minutes.")
if votes < 10:
    st.warning("⚠️ Very low number of votes. Prediction confidence might be low.")

# --- Prediction Logic ---
st.divider()
st.header("🔮 Prediction Result")

predict_btn = st.button("Predict Movie Rating", type="primary", use_container_width=True)

if predict_btn:
    if inputs_valid:
        # Create input dataframe
        input_data = pd.DataFrame({
            'genre': [genre],
            'duration': [duration],
            'votes': [votes],
            'director': [director],
            'language': [language],
            'year': [year]
        })
        
        # Predict using model pipeline
        try:
            prediction = model.predict(input_data)[0]
            # Clamp the prediction
            final_rating = max(1.0, min(10.0, prediction))
            
            st.markdown(
                f"<div style='text-align: center; background-color: #1E1E1E; padding: 20px; border-radius: 10px; border: 2px solid #4CAF50;'>"
                f"<h2 style='color: white; margin:0;'>⭐ Predicted Rating</h2>"
                f"<h1 style='color: #4CAF50; font-size: 60px; margin:0;'>{final_rating:.1f} / 10.0</h1>"
                f"</div>", 
                unsafe_allow_html=True
            )
            st.balloons()
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")
    else:
        st.error("Please correct the input parameters before predicting.")

st.divider()

# --- Visualizations ---
st.header("📈 Data Insights")
st.markdown("Explore the underlying dataset distributions to understand what drives high movie ratings.")

tab1, tab2 = st.tabs(["Rating Distribution", "Votes vs. Rating"])

with tab1:
    st.subheader("Distribution of IMDb Ratings")
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    sns.histplot(df['rating'], bins=20, kde=True, color='skyblue', ax=ax1)
    ax1.set_xlabel("Rating (1.0 - 10.0)")
    ax1.set_ylabel("Frequency")
    ax1.set_title("How frequently do different ratings occur?")
    # Hide top and right spines
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    st.pyplot(fig1)

with tab2:
    st.subheader("Do More Votes Mean Better Ratings?")
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    # Scatter plot with a bit of transparency
    sns.scatterplot(x='votes', y='rating', data=df, alpha=0.3, color='coral', ax=ax2)
    # Log scale for votes since it has a huge range
    ax2.set_xscale('log')
    ax2.set_xlabel("Number of Votes (Log Scale)")
    ax2.set_ylabel("Rating (1.0 - 10.0)")
    ax2.set_title("Relationship between popularity (votes) and rating")
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    st.pyplot(fig2)
