import streamlit as st
import joblib
import numpy as np

# 1. LOAD THE TRAINED MODEL
model = joblib.load('startup_model.pkl')

# 2. APP TITLE AND DESCRIPTION
st.title("🦄 AI Startup Success Predictor")
st.write("Enter startup details below to predict success probability.")

# 3. USER INPUTS (The Sidebar)
st.sidebar.header("Startup Metrics")

funding = st.sidebar.number_input("Total Funding ($)", min_value=0, value=1000000, step=50000)
team_size = st.sidebar.slider("Team Size", min_value=1, max_value=100, value=10)
has_patents = st.sidebar.selectbox("Has Patents?", ["No", "Yes"])
market_growth = st.sidebar.slider("Market Growth Rate (%)", 0, 100, 20)

# Convert "Yes/No" to 1/0 for the model
patents_score = 1 if has_patents == "Yes" else 0

# 4. PREDICTION BUTTON
if st.button("Predict Success"):
    # Prepare the data for the model
    # MUST match the order in model_builder.py: [funding, team_size, has_patents, market_growth]
    input_data = [[funding, team_size, patents_score, market_growth]]
    
    # Get the prediction (probability)
    prediction = model.predict_proba(input_data)
    success_probability = prediction[0][1] * 100 # Take the "Success" %
    
    # 5. DISPLAY RESULTS
    st.metric(label="Success Probability", value=f"{success_probability:.1f}%")
    
    if success_probability > 70:
        st.success("🚀 High chance of success!")
    elif success_probability > 40:
        st.warning("⚠️ Moderate chance. Needs improvement.")
    else:
        st.error("🛑 Low chance. High risk.")