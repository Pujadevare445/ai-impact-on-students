import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Set up a clean, centered page layout
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# Application title and description
st.title("🎓 Student Performance Predictor")
st.markdown("Fill in the student metrics below to generate a prediction using the trained model.")

# Load the pickle model with caching to keep the app fast
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Missing 'model.pkl' file. Please place the model file in the same folder as this script.")
    st.stop()

st.subheader("Student Metrics")

# Organize the inputs into two columns for a clean visual layout
col1, col2 = st.columns(2)

with col1:
    pre_gpa = st.number_input(
        "Pre-Semester GPA", 
        min_value=0.0, 
        max_value=4.0, 
        value=3.0, 
        step=0.1,
        help="The student's GPA prior to the semester."
    )
    
    post_gpa = st.number_input(
        "Post-Semester GPA", 
        min_value=0.0, 
        max_value=4.0, 
        value=3.2, 
        step=0.1,
        help="The student's GPA at the end of the semester."
    )
    
    genai_hours = st.number_input(
        "Weekly GenAI Hours", 
        min_value=0.0, 
        max_value=168.0, 
        value=5.0, 
        step=0.5,
        help="Number of hours spent using Generative AI tools per week."
    )

with col2:
    trad_hours = st.number_input(
        "Traditional Study Hours", 
        min_value=0.0, 
        max_value=168.0, 
        value=12.0, 
        step=0.5,
        help="Number of hours spent on traditional studying per week."
    )
    
    ai_dependency = st.slider(
        "Perceived AI Dependency", 
        min_value=1, 
        max_value=5, 
        value=3,
        help="How dependent the student feels on AI tools (1 = Low, 5 = High)."
    )
    
    anxiety_level = st.slider(
        "Anxiety Level During Exams", 
        min_value=1, 
        max_value=5, 
        value=3,
        help="Student's self-reported anxiety level during exams (1 = Low, 5 = High)."
    )

st.markdown("---")

# Predict button
if st.button("Run Prediction", type="primary", use_container_width=True):
    # Map the inputs to match the exact feature names inside the model
    input_data = pd.DataFrame([{
        "Pre_Semester_GPA": pre_gpa,
        "Weekly_GenAI_Hours": genai_hours,
        "Traditional_Study_Hours": trad_hours,
        "Perceived_AI_Dependency": ai_dependency,
        "Anxiety_Level_During_Exams": anxiety_level,
        "Post_Semester_GPA": post_gpa
    }])
    
    try:
        # Align column order if the model has an explicit feature order saved
        if hasattr(model, "feature_names_in_"):
            input_data = input_data[model.feature_names_in_]
            
        prediction = model.predict(input_data)[0]
        
        # Display the result clearly inside a success block
        st.success("### Prediction Generated Successfully")
        st.metric(label="Predicted Output Value", value=f"{prediction:.2f}")
        
    except Exception as e:
        st.error(f"Could not complete prediction. Error message: {e}")
