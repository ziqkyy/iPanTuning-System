from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import re
import csv
import io
import json
import pickle
import numpy as np
import tensorflow as tf
import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash
from services.predict_nb import predict_with_nb

from keras.preprocessing.sequence import pad_sequences


app = Flask(__name__)
CORS(app)
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="ipantuning"
    )
MODEL_PATH = "models/cnn_model.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"
LABEL_ENCODER_PATH = "models/label_encoder.pkl"
CONFIG_PATH = "models/cnn_config.json"

import joblib

NB_MODEL_PATH = "models/naive_bayes.pkl"
TFIDF_PATH = "models/tfidf.pkl"

nb_model = joblib.load(NB_MODEL_PATH)
tfidf_vectorizer = joblib.load(TFIDF_PATH)

print("Naive Bayes model loaded successfully.")

print("Loading CNN model...")

cnn_model = tf.keras.models.load_model(MODEL_PATH)

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)

with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

MAX_LEN = config["max_len"]

print("CNN model loaded successfully.")


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def generate_explanation(predicted_theme, confidence):
    confidence_percent = round(confidence * 100, 2)

    return (
        f"The pantun is classified as '{predicted_theme}' with "
        f"{confidence_percent}% confidence. The system cleaned the pantun text, "
        f"converted it into a numeric sequence, and processed it using the trained "
        f"1D-CNN model to identify the most suitable theme."
    )


def predict_with_cnn(pantun_text):
    cleaned_text = clean_text(pantun_text)

    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    prediction = cnn_model.predict(padded_sequence, verbose=0)[0]

    predicted_index = int(np.argmax(prediction))
    predicted_theme = label_encoder.inverse_transform([predicted_index])[0]
    confidence = float(prediction[predicted_index])

    probabilities = {}

    for index, theme in enumerate(label_encoder.classes_):
        probabilities[theme] = round(float(prediction[index]), 4)

    return {
        "model": "1D-CNN",
        "original_text": pantun_text,
        "cleaned_text": cleaned_text,
        "predicted_theme": predicted_theme,
        "confidence": confidence,
        "probabilities": probabilities,
        "explanation": generate_explanation(predicted_theme, confidence)
    }


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "iPanTuning Real CNN Backend is running"
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "success",
        "message": "Backend is working",
        "model": "Real trained 1D-CNN model loaded"
    })


@app.route("/api/predict/cnn", methods=["POST"])
def predict_cnn():
    data = request.get_json()

    if not data or "pantun" not in data:
        return jsonify({
            "status": "error",
            "message": "Please provide pantun text using the 'pantun' field."
        }), 400

    pantun_text = data["pantun"]

    if pantun_text.strip() == "":
        return jsonify({
            "status": "error",
            "message": "Pantun text cannot be empty."
        }), 400

    result = predict_with_cnn(pantun_text)

    return jsonify({
        "status": "success",
        "result": result
    })


@app.route("/api/predict/nb", methods=["POST"])
def predict_nb():
    data = request.get_json()

    if not data or "pantun" not in data:
        return jsonify({
            "status": "error",
            "message": "Please provide pantun text using the 'pantun' field."
        }), 400

    pantun_text = data["pantun"]

    if pantun_text.strip() == "":
        return jsonify({
            "status": "error",
            "message": "Pantun text cannot be empty."
        }), 400

    result = predict_with_nb(pantun_text)

    return jsonify({
        "status": "success",
        "result": result
    })


@app.route("/api/register", methods=["POST"])
def register_user():
    data = request.get_json()

    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    username = data.get("username", "").strip()
    password = data.get("password", "")
    confirm_password = data.get("confirm_password", "")
    role = data.get("role", "Pantun Enthusiast").strip()

    if not name or not email or not username or not password or not confirm_password:
        return jsonify({
            "status": "error",
            "message": "Please fill in all required fields."
        }), 400

    if password != confirm_password:
        return jsonify({
            "status": "error",
            "message": "Password and confirm password do not match."
        }), 400

    hashed_password = generate_password_hash(password)

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO users (name, email, username, password, role)
            VALUES (%s, %s, %s, %s, %s)
        """, (name, email, username, hashed_password, role))

        conn.commit()
        cursor.close()
        conn.close()

        return jsonify({
            "status": "success",
            "message": "Registration successful. Please log in."
        })

    except mysql.connector.IntegrityError:
        return jsonify({
            "status": "error",
            "message": "Email or username already exists."
        }), 409

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500
    
@app.route("/api/login", methods=["POST"])
def login_user():
    data = request.get_json()

    identifier = data.get("identifier", "").strip().lower()
    password = data.get("password", "")

    if not identifier or not password:
        return jsonify({
            "status": "error",
            "message": "Please enter username/email and password."
        }), 400

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT * FROM users
        WHERE LOWER(email) = %s OR LOWER(username) = %s
    """, (identifier, identifier))

    user = cursor.fetchone()

    cursor.close()
    conn.close()

    if user is None:
        return jsonify({
            "status": "error",
            "message": "User not found."
        }), 404

    if not check_password_hash(user["password"], password):
        return jsonify({
            "status": "error",
            "message": "Incorrect password."
        }), 401

    return jsonify({
        "status": "success",
        "message": "Login successful.",
        "user": {
            "id": user["user_id"],
            "name": user["name"],
            "email": user["email"],
            "username": user["username"],
            "role": user["role"]
        }
    })



# ============================================================
# Pantun Library API
# ============================================================

def _positive_int(value, default, maximum=None):
    """Convert a query value to a safe positive integer."""
    try:
        result = int(value)
        if result < 1:
            return default
        if maximum is not None:
            return min(result, maximum)
        return result
    except (TypeError, ValueError):
        return default


def _library_filters(search_text, theme):
    """Build a parameterized WHERE clause for library queries."""
    conditions = []
    params = []

    if search_text:
        like_value = f"%{search_text}%"
        conditions.append("""
            (
                full_pantun LIKE %s
                OR baris_1 LIKE %s
                OR baris_2 LIKE %s
                OR baris_3 LIKE %s
                OR baris_4 LIKE %s
                OR theme LIKE %s
            )
        """)
        params.extend([like_value] * 6)

    if theme:
        conditions.append("theme = %s")
        params.append(theme)

    where_clause = ""
    if conditions:
        where_clause = " WHERE " + " AND ".join(conditions)

    return where_clause, params


@app.route("/api/library", methods=["GET"])
def get_pantun_library():
    """
    Return paginated pantun records.

    Query parameters:
      page       - page number, default 1
      per_page   - rows per page, default 8, maximum 50
      search     - text to search in all pantun lines and theme
      theme      - exact theme filter
    """
    page = _positive_int(request.args.get("page"), 1)
    per_page = _positive_int(request.args.get("per_page"), 8, maximum=50)
    search_text = request.args.get("search", "").strip()
    theme = request.args.get("theme", "").strip()

    offset = (page - 1) * per_page
    where_clause, params = _library_filters(search_text, theme)

    conn = None
    cursor = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            f"SELECT COUNT(*) AS total FROM pantun_library{where_clause}",
            tuple(params),
        )
        total = cursor.fetchone()["total"]

        cursor.execute(
            f"""
            SELECT
                pantun_id,
                baris_1,
                baris_2,
                baris_3,
                baris_4,
                full_pantun,
                theme
            FROM pantun_library
            {where_clause}
            ORDER BY pantun_id ASC
            LIMIT %s OFFSET %s
            """,
            tuple(params + [per_page, offset]),
        )
        records = cursor.fetchall()

        total_pages = (total + per_page - 1) // per_page if total else 0

        return jsonify({
            "status": "success",
            "records": records,
            "pagination": {
                "page": page,
                "per_page": per_page,
                "total_records": total,
                "total_pages": total_pages,
                "has_previous": page > 1,
                "has_next": page < total_pages,
            },
            "filters": {
                "search": search_text,
                "theme": theme,
            },
        })

    except mysql.connector.Error as error:
        return jsonify({
            "status": "error",
            "message": f"Unable to load pantun library: {error}",
        }), 500

    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None and conn.is_connected():
            conn.close()




@app.route("/api/library", methods=["POST"])
def add_pantun_to_library():
    """
    Save a classified four-line pantun into pantun_library and record
    the same action in classification_history.

    Expected JSON:
    {
        "pantun": "line 1\nline 2\nline 3\nline 4",
        "user_id": 1
    }
    """
    data = request.get_json(silent=True) or {}

    pantun_text = str(data.get("pantun", "")).strip()
    raw_user_id = data.get("user_id")

    if not pantun_text:
        return jsonify({
            "status": "error",
            "message": "Pantun text cannot be empty."
        }), 400

    try:
        user_id = int(raw_user_id)
    except (TypeError, ValueError):
        return jsonify({
            "status": "error",
            "message": "A valid logged-in user ID is required."
        }), 400

    lines = [
        line.strip()
        for line in pantun_text.splitlines()
        if line.strip()
    ]

    if len(lines) != 4:
        return jsonify({
            "status": "error",
            "message": "A pantun must contain exactly four non-empty lines."
        }), 400

    full_pantun = "\n".join(lines)

    # The backend performs the CNN prediction again so the values saved
    # in MySQL do not depend on editable browser data.
    cnn_result = predict_with_cnn(full_pantun)
    predicted_theme = cnn_result["predicted_theme"]
    confidence = round(float(cnn_result["confidence"]), 4)
    model_used = "1D-CNN"

    conn = None
    cursor = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        # Verify the user exists before inserting a history row.
        cursor.execute("""
            SELECT user_id
            FROM users
            WHERE user_id = %s
            LIMIT 1
        """, (user_id,))

        if cursor.fetchone() is None:
            return jsonify({
                "status": "error",
                "message": "The logged-in user could not be found."
            }), 404

        # Do not add the exact same pantun to the library twice.
        cursor.execute("""
            SELECT pantun_id, theme
            FROM pantun_library
            WHERE full_pantun = %s
            LIMIT 1
        """, (full_pantun,))

        existing = cursor.fetchone()

        if existing:
            return jsonify({
                "status": "duplicate",
                "message": "This pantun already exists in the library.",
                "record": {
                    "pantun_id": existing["pantun_id"],
                    "theme": existing["theme"]
                }
            }), 409

        # Both INSERT statements use one transaction. If either statement
        # fails, neither record is permanently saved.
        cursor.execute("""
            INSERT INTO pantun_library (
                baris_1,
                baris_2,
                baris_3,
                baris_4,
                full_pantun,
                theme
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            lines[0],
            lines[1],
            lines[2],
            lines[3],
            full_pantun,
            predicted_theme
        ))

        pantun_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO classification_history (
                user_id,
                input_pantun,
                predicted_theme,
                confidence,
                model_used
            )
            VALUES (%s, %s, %s, %s, %s)
        """, (
            user_id,
            full_pantun,
            predicted_theme,
            confidence,
            model_used
        ))

        history_id = cursor.lastrowid
        conn.commit()

        return jsonify({
            "status": "success",
            "message": (
                "Pantun added to the library and classification "
                "history successfully."
            ),
            "record": {
                "pantun_id": pantun_id,
                "history_id": history_id,
                "user_id": user_id,
                "baris_1": lines[0],
                "baris_2": lines[1],
                "baris_3": lines[2],
                "baris_4": lines[3],
                "full_pantun": full_pantun,
                "theme": predicted_theme,
                "confidence": confidence,
                "model": model_used
            }
        }), 201

    except mysql.connector.Error as error:
        if conn is not None:
            conn.rollback()

        return jsonify({
            "status": "error",
            "message": f"Unable to save pantun and history: {error}"
        }), 500

    finally:
        if cursor is not None:
            cursor.close()

        if conn is not None and conn.is_connected():
            conn.close()


@app.route("/api/library/stats", methods=["GET"])
def get_pantun_library_stats():
    """Return total records and record count for every theme."""
    conn = None
    cursor = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute("""
            SELECT theme, COUNT(*) AS count
            FROM pantun_library
            GROUP BY theme
            ORDER BY count DESC, theme ASC
        """)
        themes = cursor.fetchall()

        total = sum(item["count"] for item in themes)

        for item in themes:
            item["percentage"] = round(
                (item["count"] / total * 100) if total else 0,
                2,
            )

        return jsonify({
            "status": "success",
            "total_records": total,
            "themes": themes,
        })

    except mysql.connector.Error as error:
        return jsonify({
            "status": "error",
            "message": f"Unable to load library statistics: {error}",
        }), 500

    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None and conn.is_connected():
            conn.close()


@app.route("/api/library/export", methods=["GET"])
def export_pantun_library():
    """Export the current search/theme selection as a UTF-8 CSV file."""
    search_text = request.args.get("search", "").strip()
    theme = request.args.get("theme", "").strip()
    where_clause, params = _library_filters(search_text, theme)

    conn = None
    cursor = None

    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            f"""
            SELECT
                pantun_id,
                baris_1,
                baris_2,
                baris_3,
                baris_4,
                full_pantun,
                theme
            FROM pantun_library
            {where_clause}
            ORDER BY pantun_id ASC
            """,
            tuple(params),
        )
        records = cursor.fetchall()

        text_buffer = io.StringIO(newline="")
        writer = csv.writer(text_buffer)
        writer.writerow([
            "pantun_id",
            "baris_1",
            "baris_2",
            "baris_3",
            "baris_4",
            "full_pantun",
            "theme",
        ])

        for row in records:
            writer.writerow([
                row["pantun_id"],
                row["baris_1"],
                row["baris_2"],
                row["baris_3"],
                row["baris_4"],
                row["full_pantun"],
                row["theme"],
            ])

        # UTF-8 BOM makes Malay text display correctly when opened in Excel.
        byte_buffer = io.BytesIO(
            text_buffer.getvalue().encode("utf-8-sig")
        )
        byte_buffer.seek(0)

        return send_file(
            byte_buffer,
            mimetype="text/csv; charset=utf-8",
            as_attachment=True,
            download_name="ipantuning_pantun_library.csv",
        )

    except mysql.connector.Error as error:
        return jsonify({
            "status": "error",
            "message": f"Unable to export pantun library: {error}",
        }), 500

    finally:
        if cursor is not None:
            cursor.close()
        if conn is not None and conn.is_connected():
            conn.close()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)