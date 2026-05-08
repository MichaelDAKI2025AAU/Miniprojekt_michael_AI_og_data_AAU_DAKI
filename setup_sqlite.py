import sqlite3
from pathlib import Path

from db_common import BASE_DIR, load_medical_students_data


SQLITE_PATH = BASE_DIR / "medical_students.sqlite"
TABLE_NAME = "medical_students"


def create_sqlite_database() -> None:
    df = load_medical_students_data()

    with sqlite3.connect(SQLITE_PATH) as connection:
        df.to_sql(TABLE_NAME, connection, if_exists="replace", index=False)

        row_count = connection.execute(
            f"SELECT COUNT(*) FROM {TABLE_NAME}"
        ).fetchone()[0]

    print(f"SQLite database oprettet: {SQLITE_PATH}")
    print(f"Tabelnavn: {TABLE_NAME}")
    print(f"Antal rækker indlæst: {row_count}")
    print("Du kan åbne databasen i DB Browser for SQLite.")


if __name__ == "__main__":
    create_sqlite_database()
