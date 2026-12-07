import pandas as pd
import mysql.connector
import os

# Excel file path
EXCEL_PATH = "data/Klasifikasi_Pantun_6_Tema_Baharu.xlsx"
SHEET_NAME = "Data Klasifikasi Pantun"

# MySQL connection
DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "ipantuning"
}


def clean_value(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def main():
    if not os.path.exists(EXCEL_PATH):
        print(f"Excel file not found: {EXCEL_PATH}")
        return

    print("Reading Excel file...")

    # header=2 because your actual column headers start on row 3
    df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME, header=2)

    print("Excel columns found:")
    print(df.columns.tolist())

    line_columns = [
        "Baris 1 (Pembayang)",
        "Baris 2 (Pembayang)",
        "Baris 3 (Isi)",
        "Baris 4 (Isi)"
    ]

    theme_column = "Tema Baharu"

    required_columns = line_columns + [theme_column]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing column in Excel: {col}")

    # Remove rows without theme
    df = df.dropna(subset=[theme_column])

    print(f"Total rows found: {len(df)}")

    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()

    # Optional: clear old pantun data first to avoid duplicates
    confirm = input("Do you want to delete old pantun_library data first? Type YES to continue: ")

    if confirm == "YES":
        cursor.execute("DELETE FROM pantun_library")
        conn.commit()
        print("Old pantun_library data deleted.")
    else:
        print("Old data not deleted. New data will be added.")

    insert_query = """
        INSERT INTO pantun_library (
            baris_1,
            baris_2,
            baris_3,
            baris_4,
            full_pantun,
            theme
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """

    inserted = 0
    skipped = 0

    for _, row in df.iterrows():
        baris_1 = clean_value(row["Baris 1 (Pembayang)"])
        baris_2 = clean_value(row["Baris 2 (Pembayang)"])
        baris_3 = clean_value(row["Baris 3 (Isi)"])
        baris_4 = clean_value(row["Baris 4 (Isi)"])
        theme = clean_value(row["Tema Baharu"])

        full_pantun = f"{baris_1}\n{baris_2}\n{baris_3}\n{baris_4}"

        # Skip empty pantun rows
        if not baris_1 and not baris_2 and not baris_3 and not baris_4:
            skipped += 1
            continue

        cursor.execute(insert_query, (
            baris_1,
            baris_2,
            baris_3,
            baris_4,
            full_pantun,
            theme
        ))

        inserted += 1

    conn.commit()

    print(f"Inserted: {inserted}")
    print(f"Skipped empty rows: {skipped}")

    print("\nTheme count in database:")
    cursor.execute("""
        SELECT theme, COUNT(*) 
        FROM pantun_library 
        GROUP BY theme 
        ORDER BY COUNT(*) DESC
    """)

    for theme, count in cursor.fetchall():
        print(f"{theme}: {count}")

    cursor.close()
    conn.close()

    print("\nDone. Excel data inserted into MySQL.")


if __name__ == "__main__":
    main()