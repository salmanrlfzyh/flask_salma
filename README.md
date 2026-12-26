# Diabetes Prediction Panel (`flask_salma`)

A Flask-based machine learning web application that predicts diabetes risk using pre-trained **Decision Tree** and **Support Vector Classifier (SVC)** models with `StandardScaler` feature standardization.

## Features

- **Dual Model Selection:** Switch between **Decision Tree** and **SVC** classifiers directly from the web interface.
- **Clinical Input Form:** Accepts 8 diagnostic features (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`).
- **Preprocessed Inference Pipeline:** Standardizes user inputs with `scaler.pkl` before running predictions via `model.pkl`.
- **Custom Dark Neon UI:** Responsive HTML/CSS interface with a dark violet and neon-pink theme.

## Tech Stack

- **Backend:** Python, Flask
- **Machine Learning & Data:** Scikit-learn, Pandas, Pickle
- **Frontend:** HTML5, CSS3 (Jinja2 Templates)

## Project Structure

```text
flask_salma/
├── app.py               # Flask routes & ML inference logic
├── model.pkl            # Trained Decision Tree & SVC models
├── scaler.pkl           # Fitted StandardScaler
└── templates/
    └── index.html       # Web UI form and prediction output
```

## Running Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/salmanrlfzyh24-tech/flask_salma.git
   cd flask_salma
   ```
2. Install dependencies:
   ```bash
   pip install flask pandas scikit-learn
   ```
3. Start the Flask server:
   ```bash
   python app.py
   ```
4. Open `http://127.0.0.1:5000` in your browser.
