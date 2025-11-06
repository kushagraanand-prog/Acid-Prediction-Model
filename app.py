import streamlit as st
import numpy as np
import joblib

# -----------------------------
# Load Model and Scaler
# -----------------------------
@st.cache_resource
def load_model():
    model = joblib.load('svm_poly_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_model()

# -----------------------------
# App Title and Description
# -----------------------------
st.title("Acid Concentration Prediction")
st.markdown("""
Predicts **acid concentration (g/L)** based on the input **conductivity (µS/cm)**  

""")

# -----------------------------
# User Input
# -----------------------------
conductivity = st.number_input(
    "Enter Conductivity (µS/cm):",
    min_value=0.0,
    step=0.1,
    format="%.2f",
)

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Acid Concentration"):
    if conductivity <= 0:
        st.warning("Please enter a valid conductivity value greater than 0.")
    else:
        # Prepare input
        X_input = np.array([[conductivity]])
        X_scaled = scaler.transform(X_input)
        prediction = model.predict(X_scaled)

        st.success(f"Predicted Acid Concentration: **{prediction[0]:.2f} g/L**")

# -----------------------------
# Footer
# -----------------------------
st.markdown("""
---
**Model:** SVM (Polynomial Kernel)  
**Deployed via:** Streamlit 

""")

