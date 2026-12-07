import joblib
import re


# =====================================
# Load Naive Bayes Model & TF-IDF
# =====================================

model = joblib.load("models/naive_bayes.pkl")
vectorizer = joblib.load("models/tfidf.pkl")


# =====================================
# Text Preprocessing
# =====================================

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# =====================================
# Generate Explanation
# =====================================

def generate_explanation(predicted_theme, confidence):

    return (
        f"The pantun is classified as '{predicted_theme}' "
        f"with {confidence:.2f}% confidence. The system "
        f"cleaned the pantun text, transformed it using "
        f"TF-IDF vectorization, and processed it using the "
        f"trained Naïve Bayes model to determine the most "
        f"suitable pantun theme."
    )


# =====================================
# Prediction Function
# =====================================

def predict_with_nb(pantun_text):

    # Text preprocessing
    cleaned_text = preprocess_text(pantun_text)

    # Convert text into TF-IDF features
    text_vector = vectorizer.transform([cleaned_text])

    # Prediction
    prediction = model.predict(text_vector)[0]

    # Probability score
    probabilities = model.predict_proba(text_vector)[0]

    # Theme labels
    classes = model.classes_

    # Sort probability from highest to lowest
    results = list(zip(classes, probabilities))
    results.sort(key=lambda x: x[1], reverse=True)

    # Confidence score
    confidence = round(results[0][1] * 100, 2)

    # Store all probabilities
    probability_distribution = {}

    for label, prob in results:
        probability_distribution[label] = round(prob * 100, 2)

    # Return result
    return {
        "model": "Naive Bayes",
        "original_text": pantun_text,
        "cleaned_text": cleaned_text,
        "predicted_theme": prediction,
        "confidence": confidence,
        "probabilities": probability_distribution,
        "explanation": generate_explanation(
            prediction,
            confidence
        )
    }