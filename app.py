from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Memuat model dan scaler yang sudah ditrain dari Google Colab
with open('model.pkl', 'rb') as f:
    models = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# List nama model yang sesuai dengan option di HTML dan dictionary key dari Colab
model_names = ["Decision Tree", "SVC"]

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', model_names=model_names)

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # 1. Menangkap data input dari form HTML
        # Menggunakan .get() agar aman dari KeyError dan disesuaikan dengan atribut 'name' di HTML
        data = {
            'Pregnancies': float(request.form.get('Pregnancies', 0)),
            'Glucose': float(request.form.get('Glucose', 0)),
            'BloodPressure': float(request.form.get('BloodPressure', 0)),
            'SkinThickness': float(request.form.get('SkinThickness', 0)),
            'Insulin': float(request.form.get('Insulin', 0)),
            'BMI': float(request.form.get('BMI', 0)),
            'DiabetesPedigreeFunction': float(request.form.get('DiabetesPedigreeFunction', 0)),
            'Age': float(request.form.get('Age', 0))
        }
        
        # 2. Mengubah data menjadi DataFrame sesuai format training model
        df = pd.DataFrame([data])
        
        # 3. Standardisasi fitur menggunakan scaler terenkripsi
        X_scaled = scaler.transform(df)
        
        # 4. Mengambil model pilihan user dari dropdown
        selected_model_name = request.form.get('model')
        
        # Mapping string pilihan dropdown ke key dictionary model dari Google Colab
        if selected_model_name == "Decision Tree":
            clf = models['model_dt']
        elif selected_model_name == "SVC":
            clf = models['model_svc']
        else:
            clf = models['model_dt'] # Default fallback
            
        # 5. Melakukan Prediksi
        prediction = clf.predict(X_scaled)
        
        # 6. Menentukan Teks Hasil Prediksi
        if prediction[0] == 1:
            prediction_text = f"Terindikasi Diabetes (Hasil Analisis Model: {selected_model_name})"
        else:
            prediction_text = f"Kondisi Aman / Negatif Diabetes (Hasil Analisis Model: {selected_model_name})"
            
        return render_template('index.html', prediction_text=prediction_text, model_names=model_names)

if __name__ == '__main__':
    app.run(debug=True)