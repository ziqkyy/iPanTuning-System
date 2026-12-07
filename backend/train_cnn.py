import os
import re
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping


DATASET_PATH = "data/Klasifikasi_Pantun_6_Tema_Baharu.xlsx"
SHEET_NAME = "Data Klasifikasi Pantun"
MODEL_DIR = "models"

MAX_WORDS = 10000
MAX_LEN = 80
EMBEDDING_DIM = 64


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Loading Excel dataset...")

    # header=2 because the real column headers start on row 3 in Excel
    df = pd.read_excel(DATASET_PATH, sheet_name=SHEET_NAME, header=2)

    line_columns = [
        "Baris 1 (Pembayang)",
        "Baris 2 (Pembayang)",
        "Baris 3 (Isi)",
        "Baris 4 (Isi)"
    ]

    label_column = "Tema Baharu"

    for col in line_columns + [label_column]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    df = df.dropna(subset=[label_column])

    # Combine 4 pantun lines into one full text
    df["pantun"] = df[line_columns].fillna("").astype(str).agg(" ".join, axis=1)
    df["pantun"] = df["pantun"].apply(clean_text)
    df["theme"] = df[label_column].astype(str).str.strip()

    # Remove empty pantun rows
    df = df[df["pantun"].str.len() > 0]

    print("\nDataset size:", len(df))
    print("\nTheme distribution:")
    print(df["theme"].value_counts())

    texts = df["pantun"].values
    labels = df["theme"].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(labels)

    tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)

    sequences = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    num_classes = len(label_encoder.classes_)

    print("\nClasses:")
    for cls in label_encoder.classes_:
        print("-", cls)

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Helps because dataset is imbalanced, especially Jenaka and Peribahasa
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )

    class_weight_dict = {
        i: weight for i, weight in enumerate(class_weights)
    }

    model = Sequential([
        Embedding(input_dim=MAX_WORDS, output_dim=EMBEDDING_DIM, input_length=MAX_LEN),
        Conv1D(filters=128, kernel_size=5, activation="relu"),
        GlobalMaxPooling1D(),
        Dropout(0.4),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\nTraining 1D-CNN model...")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        epochs=25,
        batch_size=16,
        validation_split=0.2,
        callbacks=[early_stop],
        class_weight=class_weight_dict,
        verbose=1
    )

    print("\nEvaluating model...")
    y_pred_prob = model.predict(X_test)
    y_pred = np.argmax(y_pred_prob, axis=1)

    accuracy = accuracy_score(y_test, y_pred)

    print("\nAccuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    ))

    model.save(os.path.join(MODEL_DIR, "cnn_model.keras"))

    with open(os.path.join(MODEL_DIR, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f)

    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(label_encoder, f)

    config = {
        "max_words": MAX_WORDS,
        "max_len": MAX_LEN,
        "embedding_dim": EMBEDDING_DIM,
        "classes": list(label_encoder.classes_)
    }

    with open(os.path.join(MODEL_DIR, "cnn_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    print("\nTraining complete.")
    print("Saved files:")
    print("models/cnn_model.keras")
    print("models/tokenizer.pkl")
    print("models/label_encoder.pkl")
    print("models/cnn_config.json")


if __name__ == "__main__":
    main()