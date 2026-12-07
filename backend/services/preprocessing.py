import re

def preprocess_text(text):

    # Tukar kepada huruf kecil
    text = text.lower()

    # Buang tanda baca
    text = re.sub(r"[^\w\s]", "", text)

    # Buang nombor
    text = re.sub(r"\d+", "", text)

    # Buang ruang berlebihan
    text = re.sub(r"\s+", " ", text).strip()

    return text