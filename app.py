
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="MediMind AI",
    page_icon="🩺",
    layout="centered"
)

# Sample demonstration dataset
data = {
    'age': [22, 35, 45, 60, 30, 50, 65, 25, 40, 55],
    'fever': [1, 0, 1, 1, 0, 1, 1, 0, 0, 1],
    'cough': [1, 0, 1, 1, 1, 0, 1, 0, 1, 1],
    'fatigue': [1, 0, 1, 1, 0, 1, 1, 0, 1, 1],
    'risk': [1, 0, 1, 1, 0, 1, 1, 0, 0, 1]
}

df = pd.DataFrame(data)

X = df[['age', 'fever', 'cough', 'fatigue']]
y = df['risk']

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Application heading
st.title("🩺 MediMind AI")
st.subheader("Intelligent Healthcare Assistant")

st.write(
    "Welcome! Enter your basic health information "
    "to see an educational ML demonstration."
)

# Patient information
st.header("Patient Information")

name = st.text_input("Enter Patient Name")

age = st.number_input(
    "Enter Age",
    min_value=1,
    max_value=120,
    value=25
)

fever = st.selectbox("Do you have fever?", ["No", "Yes"])
cough = st.selectbox("Do you have cough?", ["No", "Yes"])
fatigue = st.selectbox("Do you have fatigue?", ["No", "Yes"])

if st.button("Analyze Health"):

    patient = pd.DataFrame([[
        age,
        1 if fever == "Yes" else 0,
        1 if cough == "Yes" else 0,
        1 if fatigue == "Yes" else 0
    ]], columns=['age', 'fever', 'cough', 'fatigue'])

    prediction = model.predict(patient)[0]

    st.header("Analysis Result")

    if prediction == 1:
        st.warning(
            "Elevated model risk flag. "
            "Please consult a qualified doctor."
        )
    else:
        st.info(
            "No elevated model risk flag detected. "
            "This does not rule out illness."
        )

    st.write("Patient Name:", name)

st.caption(
    "Educational demonstration only. "
    "Not a medical diagnosis or treatment recommendation."
)
