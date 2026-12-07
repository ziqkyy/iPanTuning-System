<div align="center">
  <img src="screenshots/Logo.png" alt="iPantuning Logo" width="200" />

  <h1>📜 iPantuning</h1>

  <p>
    <b>A machine learning system designed to classify traditional Malay pantun into specific themes.</b>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask" />
    <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow" />
    <img src="https://img.shields.io/badge/MySQL-4479A1?style=for-the-badge&logo=mysql&logoColor=white" alt="MySQL" />
  </p>
</div>

---

## 📖 About The Project

**iPantuning** is a university team project developed by four students to classify four-line traditional Malay pantun into six distinct themes. 

The system utilizes both a **1D Convolutional Neural Network (1D-CNN)** and a **Naive Bayes** model, integrated into a Flask backend and a web-based user interface. Beyond classification, the application serves as a complete pantun management system with user authentication, a searchable library, classification history, and data export capabilities.

---

## ✨ Key Features

### 🧠 Machine Learning Integration
- **Dual-Model Classification:** Predict themes using either 1D-CNN or Naive Bayes.
- **Confidence Scoring:** Real-time prediction confidence metrics for the CNN model.

### 📚 Pantun Management
- **Interactive Library:** Search, filter by theme, and view a comprehensive library of Malay pantun.
- **Classification History:** Track past classifications and add newly classified pantun directly to the library.
- **Data Export:** Export library statistics and pantun data directly to CSV.

### 👤 User Features
- **Authentication:** Secure user registration and login system.
- **Web Dashboard:** Clean, intuitive UI for submitting text and viewing classification results.

---

## 🔬 Machine Learning Models

### 1D-CNN (Deep Learning)
Processes raw pantun text through a specialized pipeline:
- **Preprocessing:** Text cleaning, line combination, tokenization, sequence padding, and label encoding.
- **Architecture:** 1D convolution layer, global max pooling, dropout layers, and softmax classification.
- **Optimization:** Utilizes class weighting for balanced training.

### Naive Bayes (Machine Learning)
A traditional, robust approach for text classification:
- **Preprocessing:** TF-IDF vectorization utilizing unigram and bigram features.
- **Algorithm:** Multinomial Naive Bayes evaluated via accuracy metrics, classification reports, and confusion matrices.

*Both trained models, configurations, and vectorizers are stored in the `models/` directory.*

---

## 🧰 Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Backend & ML** | Python, Flask, Flask-CORS, TensorFlow, Keras, Scikit-learn, Joblib |
| **Data Processing** | NumPy, Pandas, Microsoft Excel, OpenPyXL |
| **Frontend** | HTML, CSS, JavaScript |
| **Database** | MySQL (XAMPP), MySQL Connector |

---

## 🖼️ Gallery

#### Dashboard Views
- **Main Dashboard:** <br> <img src="screenshots/dashboard.png" width="700" />
- **Pantun Library:** <br> <img src="screenshots/library.png" width="700" />

#### Classification Process
- **Input Submission:** <br> <img src="screenshots/classify.png" width="700" />
- **Analysis Results:** <br> <img src="screenshots/result.png" width="700" />

---

## 📁 Project Structure

```text
iPantuning/
├── backend/
│   ├── data/
│   │   └── Klasifikasi_Pantun_6_Tema_Baharu.xlsx
│   ├── models/
│   │   ├── cnn_config.json
│   │   ├── cnn_model.keras
│   │   ├── label_encoder.pkl
│   │   ├── naive_bayes.pkl
│   │   ├── tfidf.pkl
│   │   └── tokenizer.pkl
│   ├── services/
│   │   ├── predict_nb.py
│   │   └── preprocessing.py
│   ├── app.py
│   ├── import_excel_to_mysql.py
│   ├── train_cnn.py
│   └── train_nb.py
├── frontend/
│   ├── dashboard.html
│   ├── index.html
│   ├── library.html
│   ├── login.html
│   ├── register.html
│   ├── result.html
│   └── images/
├── database/
│   └── ipantuning.sql
├── requirements.txt
└── README.md
