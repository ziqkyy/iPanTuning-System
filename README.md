# iPantuning

![iPantuning](screenshots/Logo.png)

iPantuning is a group project developed by a team of four students as part of a university course project. The system was created to classify traditional Malay pantun into different themes using machine learning and deep learning techniques.

The project combines a **1D Convolutional Neural Network (1D-CNN)** and **Naive Bayes** model with a Flask backend, MySQL database, and web-based frontend.

## Project Objective

The main objective of iPantuning is to provide a simple system that can analyze a four-line Malay pantun and predict its most suitable theme.

The system also provides supporting features such as user registration, login, pantun library management, classification history, and data export.

## Main Features

* Pantun theme classification using **1D-CNN**
* Pantun theme classification using **Naive Bayes**
* Confidence score for CNN predictions
* User registration and login
* Pantun library
* Search and theme filtering
* Classification history
* Add classified pantun into the library
* Pantun library statistics
* CSV export
* MySQL database integration
* Web-based user interface

## Machine Learning Models

### 1D-CNN

The CNN model processes the pantun text after preprocessing and tokenization.

The training process includes:

* Text cleaning
* Combining four pantun lines
* Tokenization
* Sequence padding
* Label encoding
* Train/test splitting
* Class weighting
* 1D convolution
* Global max pooling
* Dropout layers
* Softmax classification

The trained model and supporting files are stored inside the `models` directory.

### Naive Bayes

The Naive Bayes model uses:

* Text preprocessing
* TF-IDF vectorization
* Unigram and bigram features
* Multinomial Naive Bayes
* Train/test splitting
* Accuracy evaluation
* Classification report
* Confusion matrix

Both models are included in the project for pantun theme classification and model comparison.

## Technologies Used

### Backend

* Python
* Flask
* Flask-CORS
* TensorFlow
* Keras
* Scikit-learn
* NumPy
* Pandas
* Joblib
* MySQL Connector

### Frontend

* HTML
* CSS
* JavaScript

### Database

* MySQL
* XAMPP

### Data Processing

* Microsoft Excel
* Pandas
* OpenPyXL

## Project Structure

```text
iPantuning/
│
├── backend/
│   ├── data/
│   │   └── Klasifikasi_Pantun_6_Tema_Baharu.xlsx
│   │
│   ├── models/
│   │   ├── cnn_config.json
│   │   ├── cnn_model.keras
│   │   ├── label_encoder.pkl
│   │   ├── naive_bayes.pkl
│   │   ├── tfidf.pkl
│   │   └── tokenizer.pkl
│   │
│   ├── services/
│   │   ├── predict_nb.py
│   │   └── preprocessing.py
│   │
│   ├── app.py
│   ├── import_excel_to_mysql.py
│   ├── train_cnn.py
│   └── train_nb.py
│
├── frontend/
│   ├── dashboard.html
│   ├── index.html
│   ├── library.html
│   ├── login.html
│   ├── register.html
│   ├── result.html
│   └── images/
│
├── database/
│   └── ipantuning.sql
│
├── requirements.txt
└── README.md
```

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Database Setup

The project uses a MySQL database named:

```text
ipantuning
```

The database structure can be imported using:

```text
database/ipantuning.sql
```

The backend currently uses a local MySQL configuration with:

```text
Host: localhost
User: root
Database: ipantuning
```

Users may need to update the database configuration in `app.py` depending on their local MySQL setup.

## Running the Project

Start the Flask backend from the backend directory:

```bash
python app.py
```

The backend runs on:

```text
http://localhost:5000
```

The frontend HTML files can then be opened or served locally.

## Model Training

To retrain the CNN model:

```bash
python train_cnn.py
```

To retrain the Naive Bayes model:

```bash
python train_nb.py
```

The trained models will be saved inside the `models` directory.

## Dataset

The project uses a dataset containing Malay pantun grouped into six themes.

The dataset is stored inside:

```text
backend/data/
```

The dataset is also used to populate the MySQL pantun library through the `import_excel_to_mysql.py` script.

## Team Project

iPantuning was developed collaboratively by a team of **four students**.

The project involved different areas including:

* Machine learning and deep learning
* Backend development
* Frontend development
* Database integration
* Data preparation
* Model training and evaluation
* System testing

Individual contributions may vary between team members.

## Purpose

This repository is shared for academic portfolio and learning purposes. It demonstrates the use of machine learning, deep learning, web development, and database technologies in a complete classification system.

## Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Pantun Classification 
![Classification Result](screenshots/classify.png)

### Classification Result
![Classification Result](screenshots/result.png)

### Pantun Library
![Pantun Library](screenshots/library.png)

## Feedback

Feedback and suggestions are welcome.

Feel free to open an **Issue** if you have suggestions regarding:

* Model performance
* Pantun classification
* User interface
* Database structure
* System architecture
* Future improvements
