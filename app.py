import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Set up the page layout
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Application titles
st.title("🎓 Student Performance Prediction App")
st.write("Fill out the metrics below to get a prediction from your trained model.")

# Load the model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Error: 'model.pkl' not found. Please place your model file in the same directory as this script.")
    st.stop()

st.markdown("---")
st.subheader("📝 Input Student Data")

# Create a clean two-column layout for inputs
col1, col2 = st.columns(2)

with col1:
    pre_gpa = st.number_input("Pre-Semester GPA", min_value=0.0, max_value=4.0, value=3.0, step=0.01)
    genai_hours = st.number_input("Weekly GenAI Hours", min_value=0.0, max_value=168.0, value=5.0, step=0.5)
    trad_hours = st.number_input("Traditional Study Hours", min_value=0.0, max_value=168.0, value=12.0, step=0.5)

with col2:
    ai_dep = st.slider("Perceived AI Dependency", min_value=1.0, max_value=5.0, value=3.0, step=0.1)
    anxiety = st.slider("Anxiety Level During Exams", min_value=1.0, max_value=5.0, value=2.5, step=0.1)
    post_gpa = st.number_input("Post-Semester GPA", min_value=0.0, max_value=4.0, value=3.2, step=0.01)

st.markdown("---")

# Prediction logic
if st.button("🔮 Calculate Prediction", type="primary", use_container_width=True):
    # Map inputs to match the exact feature names and order required by the model
    input_data = pd.DataFrame([{
        'Pre_Semester_GPA': pre_gpa,
        'Weekly_GenAI_Hours': genai_hours,
        'Traditional_Study_Hours': trad_hours,
        'Perceived_AI_Dependency': ai_dep,
        'Anxiety_Level_During_Exams': anxiety,
        'Post_Semester_GPA': post_gpa
    }])
    
    try:
        prediction = model.predict(input_data)
        
        # Display results nicely
        st.balloons()
        st.success("### Prediction Generated Successfully!")
        st.metric(label="Predicted Output", value=f"{prediction[0]:.4f}")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
