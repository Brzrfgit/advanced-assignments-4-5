import streamlit as st
import pandas as pd
import joblib

# Load model (Pipeline sudah termasuk preprocessing)
model = joblib.load('model.joblib')

st.title("Titanic Survival Prediction")

# Input fitur sesuai dengan ColumnTransformer di notebook
# Fitur: Pclass, Sex, Embarked, SibSp, Parch, Fare
pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 500.0, 32.0)

if st.button("Predict"):
    # Buat DataFrame dengan nama kolom yang PERSIS sama dengan X_train
    input_df = pd.DataFrame([{
        'Pclass': pclass,
        'Sex': sex,
        'SibSp': sibsp,
        'Parch': parch,
        'Fare': fare,
        'Embarked': embarked
    }])
    
    # Prediksi
    prediction = model.predict(input_df)
    
    if prediction[0] == 1:
        st.success("Penumpang diprediksi SELAMAT!")
    else:
        st.error("Penumpang diprediksi TIDAK SELAMAT.")