import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Set page configuration
st.set_page_config(
    page_title="Academic Performance & AI Impact Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the trained KNeighborsRegressor model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        model = pickle.load(file)
    return model

try:
    model = load_model()
except FileNotFoundError:
    st.error("Error: 'model.pkl' file not found. Please place the model file in the same directory as this script.")
    st.stop()

# App header layout
st.title("Academic Performance & Student Metrics Predictor")
st.markdown("""
This application uses a K-Neighbors Regression model to predict student metrics based on study habits, AI tool usage, and anxiety levels.
Fill in the details below to generate a prediction.
""")

st.hr()

# Feature input form with columns for layout
st.header("Input Student Metrics")

col1, col2 = st.columns(2)

with col1:
    pre_gpa = st.number_input(
        "Pre-Semester GPA", 
        min_value=0.0, 
        max_value=4.0, 
        value=3.0, 
        step=0.1,
        help="The student's GPA prior to the current semester."
    )
    
    genai_hours = st.slider(
        "Weekly GenAI Usage Hours", 
        min_value=0.0, 
        max_value=168.0, 
        value=5.0, 
        step=0.5,
        help="Number of hours spent using Generative AI tools per week."
    )
    
    study_hours = st.slider(
        "Traditional Study Hours", 
        min_value=0.0, 
        max_value=168.0, 
        value=15.0, 
        step=0.5,
        help="Number of hours spent on traditional studying per week."
    )

with col2:
    ai_dependency = st.slider(
        "Perceived AI Dependency (Scale 1-10)", 
        min_value=1, 
        max_value=10, 
        value=5, 
        step=1,
        help="How dependent the student feels on AI tools."
    )
    
    anxiety_level = st.slider(
        "Anxiety Level During Exams (Scale 1-10)", 
        min_value=1, 
        max_value=10, 
        value=5, 
        step=1,
        help="Self-reported anxiety level during examinations."
    )
    
    post_gpa = st.number_input(
        "Post-Semester GPA", 
        min_value=0.0, 
        max_value=4.0, 
        value=3.1, 
        step=0.1,
        help="The student's GPA at the end of the semester."
    )

st.hr()

# Prediction logic
if st.button("Generate Prediction", type="primary"):
    # Create a DataFrame matching the model's exact expected feature order and names
    input_data = pd.DataFrame([{
        'Pre_Semester_GPA': pre_gpa,
        'Weekly_GenAI_Hours': genai_hours,
        'Traditional_Study_Hours': study_hours,
        'Perceived_AI_Dependency': ai_dependency,
        'Anxiety_Level_During_Exams': anxiety_level,
        'Post_Semester_GPA': post_gpa
    }])
    
    try:
        # Make the prediction
        prediction = model.predict(input_data)
        
        # Display the results
        st.success("### Prediction Successful!")
        
        # Metric display layout
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="Predicted Output Value", value=f"{prediction[0]:.4f}")
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")

# Footer or extra info
st.markdown("""
---
*Note: Ensure your `model.pkl` file matches the 6 features configured above in the exact sequence specified.*
""")
