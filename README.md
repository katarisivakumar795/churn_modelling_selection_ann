# 📊 Customer Churn Prediction using Artificial Neural Network (ANN)

## 📌 Project Overview

This project predicts whether a customer is likely to churn using an **Artificial Neural Network (ANN)** model.

The application takes customer details as input and predicts churn probability through a deployed **Streamlit web application**.

---

## 🎯 Objective

The main goal of this project is to:

* Analyze customer behavior patterns
* Build a deep learning classification model
* Predict customers who are likely to leave the service
* Provide an interactive prediction interface

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* TensorFlow / Keras
* Streamlit
* Joblib

---

## 📂 Project Structure

```
customer-churn-ann-deployment
│
├── app.py                      # Streamlit application
├── customer_churn_ann.keras    # Trained ANN model
├── scaler.pkl                  # Feature scaling object
├── gender_encoder.pkl          # Gender encoding object
├── requirements.txt            # Required libraries
└── README.md                   # Project documentation
```

---

## 🔄 Workflow

1. Data Collection
2. Data Preprocessing
3. Feature Encoding
4. Feature Scaling
5. ANN Model Building
6. Model Evaluation
7. Streamlit Deployment

---

## 🧠 Model Architecture

The ANN model consists of:

* Input Layer
* Dense Hidden Layers
* Output Layer with Sigmoid Activation

The model performs binary classification:

* 0 → Customer will stay
* 1 → Customer will churn

---

## 📊 Model Performance

The trained ANN model achieved approximately:

* Accuracy: **85%**
* F1-score: **73% for churn class**

Evaluation metrics used:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

---

## 🚀 Run Locally

Clone the repository:

```bash
git clone <repository-url>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

---

## 🌐 Deployment

The application is deployed using **Streamlit Cloud**.

Users can enter customer information and receive real-time churn predictions.

---

## 👨‍💻 Author

Siva Kumar Katari

Data Science | Machine Learning | Deep Learning
