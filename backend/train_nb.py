import pandas as pd
import joblib
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# =====================================
# Text Preprocessing Function
# =====================================

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =====================================
# Load Dataset
# =====================================

file_path = "data/Klasifikasi_Pantun_6_Tema_Baharu.xlsx"

# Skip 2 baris pertama, guna baris ke-3 sebagai header
df = pd.read_excel(file_path, header=2)

print("===== FIRST 5 ROWS =====")
print(df.head())

print("\n===== COLUMN NAMES =====")
print(df.columns.tolist())

print("\n===== DATASET SHAPE =====")
print(df.shape())


# =====================================
# Check Dataset Distribution
# =====================================

print("\n===== THEME DISTRIBUTION =====")
print(df["Tema Baharu"].value_counts())


# =====================================
# Combine 4 Pantun Lines
# =====================================

df["Pantun"] = (
    df["Baris 1 (Pembayang)"].astype(str) + " " +
    df["Baris 2 (Pembayang)"].astype(str) + " " +
    df["Baris 3 (Isi)"].astype(str) + " " +
    df["Baris 4 (Isi)"].astype(str)
)

print("\n===== COMBINED PANTUN =====")
print(df[["Pantun", "Tema Baharu"]].head())


# =====================================
# Text Preprocessing
# =====================================

df["Clean_Pantun"] = df["Pantun"].apply(preprocess_text)

print("\n===== CLEAN PANTUN =====")
print(df[["Clean_Pantun", "Tema Baharu"]].head())


# =====================================
# TF-IDF Vectorization
# =====================================

vectorizer = TfidfVectorizer(
    max_features=7000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X = vectorizer.fit_transform(df["Clean_Pantun"])

y = df["Tema Baharu"]

print("\n===== TF-IDF =====")
print("Shape :", X.shape)

print("\nTotal Features :", len(vectorizer.get_feature_names_out()))


# =====================================
# Train Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n===== TRAIN TEST SPLIT =====")
print("Training Data :", X_train.shape)
print("Testing Data  :", X_test.shape)


# =====================================
# Train Naive Bayes Model
# =====================================

model = MultinomialNB(alpha=0.1)

model.fit(X_train, y_train)

print("\n===== MODEL TRAINING =====")
print("Naive Bayes model trained successfully!")


# =====================================
# Make Prediction
# =====================================

y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\n===== SAMPLE PREDICTIONS =====")
print(results.head(30))


# =====================================
# Model Evaluation
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL ACCURACY =====")
print(f"Accuracy : {accuracy:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))


# =====================================
# Save Model & TF-IDF
# =====================================

joblib.dump(model, "models/naive_bayes.pkl")
joblib.dump(vectorizer, "models/tfidf.pkl")

print("\n===== MODEL SAVED =====")
print("Naive Bayes Model : models/naive_bayes.pkl")
print("TF-IDF Vectorizer : models/tfidf.pkl")