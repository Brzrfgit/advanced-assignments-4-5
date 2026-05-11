import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load('model.joblib')

st.title("🚢 Titanic Survival Predictor")
st.write("Masukkan data penumpang untuk melihat prediksi keselamatan.")

# Contoh input (sesuaikan dengan fitur yang ada di notebook kamu)
pclass = st.selectbox("Class (1=First, 2=Second, 3=Third)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
fare = st.number_input("Fare", 0.0, 500.0, 32.0)

# Preprocessing sederhana (sesuaikan dengan input model kamu)
sex_val = 1 if sex == "male" else 0

if st.button("Predict"):
    # Buat dataframe untuk input (urutan kolom harus sama dengan saat training)
    input_data = pd.DataFrame([[pclass, sex_val, age, sibsp, parch, fare]], 
                              columns=['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare'])
    
    prediction = model.predict(input_data)
    
    if prediction[0] == 1:
        st.success("Selamat! Penumpang diprediksi Selamat (Survived).")
    else:
        st.error("Maaf, penumpang diprediksi Tidak Selamat (Not Survived).")