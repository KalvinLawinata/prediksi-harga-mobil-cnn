import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from datetime import datetime

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Prediksi Harga Mobil", page_icon="🚗", layout="centered")

# --- LOAD MODEL DAN PREPROCESSING OBJECTS ---
# Menggunakan @st.cache_resource agar model hanya di-load 1x (tidak memberatkan sistem)
@st.cache_resource
def load_assets():
    model = tf.keras.models.load_model("saved_models/cnn/cnn_best_model.keras")
    y_scaler = joblib.load("saved_models/cnn/y_scaler.joblib")
    label_encoders = joblib.load("saved_models/cnn/label_encoders.joblib")
    imputer = joblib.load("saved_models/cnn/imputer.joblib")
    scaler_num = joblib.load("saved_models/cnn/scaler_num.joblib")
    return model, y_scaler, label_encoders, imputer, scaler_num

try:
    cnn_model, y_scaler, label_encoders, imputer, scaler_num = load_assets()
except Exception as e:
    st.error(f"Gagal memuat model/assets. Pastikan folder 'saved_models/cnn' sudah benar. Error: {e}")
    st.stop()

# --- HEADER ---
st.title("🚗 Prediksi Harga Jual Mobil")
st.write("Aplikasi ini menggunakan model **Deep Learning (CNN + Embedding)** untuk memprediksi harga mobil berdasarkan spesifikasinya.")

# --- FORM INPUT KENDARAAN ---
with st.form("input_form"):
    st.subheader("Spesifikasi Kendaraan")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Menarik opsi unik langsung dari label_encoders model
        model_list = [m for m in label_encoders['model'].classes_ if m != 'unknown']
        transmission_list = [m for m in label_encoders['transmission'].classes_ if m != 'unknown']
        fuelType_list = [m for m in label_encoders['fuelType'].classes_ if m != 'unknown']
        
        car_model = st.selectbox("Model Mobil", sorted(model_list))
        transmission = st.selectbox("Transmisi", sorted(transmission_list))
        fuelType = st.selectbox("Tipe Bahan Bakar", sorted(fuelType_list))
        year = st.number_input("Tahun Pembuatan", min_value=1970, max_value=datetime.now().year, value=2018, step=1)
        
    with col2:
        mileage = st.number_input("Jarak Tempuh (Mileage)", min_value=1, value=30000, step=1000)
        tax = st.number_input("Pajak Tahunan (Tax)", min_value=0, value=145, step=10)
        mpg = st.number_input("Konsumsi BBM (MPG)", min_value=0.1, value=55.0, step=1.0)
        engineSize = st.number_input("Ukuran Mesin (Engine Size / L)", min_value=0.0, value=2.0, step=0.1)
        
    submit_button = st.form_submit_button("Prediksi Harga")

# --- PROSES PREDIKSI SETELAH TOMBOL DITEKAN ---
if submit_button:
    # 1. Feature Engineering (Otomatis Menghitung Fitur Buatan)
    current_year = datetime.now().year
    car_age = current_year - year
    
    # Mencegah error pembagian dengan nol
    efficiency_index = mpg / engineSize if engineSize > 0 else 0
    safe_car_age = car_age if car_age > 0 else 1
    mileage_per_year = mileage / safe_car_age
    
    # 2. Buat DataFrame sesuai urutan asli kolom kamu
    categorical_cols = ['model', 'transmission', 'fuelType']
    
    # TAMBAHKAN 'year' DI DALAM LIST INI (biasanya ditaruh paling depan atau sesuai urutan saat training)
    numerical_cols = ['year', 'mileage', 'tax', 'mpg', 'engineSize', 'car_age', 'efficiency_index', 'mileage_per_year']
    
    input_data = pd.DataFrame({
        'model': [car_model],
        'transmission': [transmission],
        'fuelType': [fuelType],
        'year': [year],
        'mileage': [mileage],
        'tax': [tax],
        'mpg': [mpg],
        'engineSize': [engineSize],
        'car_age': [car_age],
        'efficiency_index': [efficiency_index],
        'mileage_per_year': [mileage_per_year]
    })
    
    # 3. Transformasi Data Kategorikal ke Embedding ID
    input_cat_encoded = {}
    for col in categorical_cols:
        le = label_encoders[col]
        val = input_data[col].values[0]
        # Jika nilai tidak dikenali (fallback)
        if val not in le.classes_:
            val = 'unknown'
        input_cat_encoded[col] = le.transform([val])
    
    # 4. Transformasi Data Numerikal (Imputasi & Standarisasi)
    input_num = input_data[numerical_cols]
    input_num_imputed = imputer.transform(input_num)
    input_num_scaled = scaler_num.transform(input_num_imputed)
    
    # 5. Susun List Input untuk Model CNN
    # Bentuk array inputnya harus sama seperti waktu fit: [cat1, cat2, cat3, num_array]
    cnn_inputs = [input_cat_encoded[col] for col in categorical_cols]
    cnn_inputs.append(input_num_scaled)
    
    # 6. Lakukan Prediksi
    with st.spinner('Menghitung prediksi dengan CNN...'):
        pred_scaled = cnn_model.predict(cnn_inputs)
        pred_final = y_scaler.inverse_transform(pred_scaled)
        predicted_price = pred_final[0][0]
    
    # 7. Tampilkan Hasil
    st.markdown("---")
    st.write("### 🔍 Analisis Kendaraan")
    colA, colB, colC = st.columns(3)
    colA.metric("Umur Kendaraan", f"{int(car_age)} Tahun")
    colB.metric("Jarak Tempuh Tahunan", f"{int(mileage_per_year)} mil/thn")
    colC.metric("Indeks Efisiensi Mesin", f"{efficiency_index:.2f}")
    
    st.success(f"### 💷 Estimasi Harga: £ {predicted_price:,.2f}")