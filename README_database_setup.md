# Databaseopsaetning

Denne mappe indeholder en enkel opsaetning til to databaser for `medical_students_dataset.csv`.

## 1. SQLite + DB Browser for SQLite

Koer:

```bash
python setup_sqlite.py
```

Det opretter filen `medical_students.sqlite`, som kan aabnes i DB Browser for SQLite.

## 2. PostgreSQL + Python/SQLAlchemy

Installer pakker:

```bash
pip install -r requirements_db.txt
```

Saet din connection string i miljoevariablen `DATABASE_URL`, hvis du ikke bruger standarden i scriptet:

```bash
postgresql+psycopg2://brugernavn:adgangskode@localhost:5432/medical_students_db
```

Koer derefter:

```bash
python setup_postgresql_sqlalchemy.py
```

Scriptet opretter tabellen `medical_students` og indlaeser hele CSV-filen.

## Lokal PostgreSQL-opsaetning

Hvis PostgreSQL ikke allerede er installeret paa din computer, skal du typisk:

1. Installere PostgreSQL.
2. Oprette databasen `medical_students_db`.
3. Sette `DATABASE_URL` med dit eget login.

Eksempel i PowerShell:

```powershell
$env:DATABASE_URL="postgresql+psycopg2://postgres:din_kode@localhost:5432/medical_students_db"
python setup_postgresql_sqlalchemy.py
```

Hvis scriptet ikke kan forbinde, viser det nu en kort fejl med de mest sandsynlige aarsager i stedet for en lang traceback.
