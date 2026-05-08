Afleveringsmappe til AI og Data miniprojekt.

Indhold:
- Miniprojekt1_AIogDATA.py
- miniprojekt1_AIogDATA_grafer.py
- Miniprojekt2_AIogDATA.py
- db_common.py
- setup_sqlite.py
- setup_postgresql_sqlalchemy.py
- medical_students_dataset.csv
- archive (3)/AMZN_2006-01-01_to_2018-01-01.csv
- README_database_setup.md
- requirements.txt

Installation:
1. Opret og aktiver et virtuelt miljoe.
2. Koer: pip install -r requirements.txt

Koersel:
- Del 1 analyse:
  python Miniprojekt1_AIogDATA.py

- Del 1 grafer/bilag:
  python miniprojekt1_AIogDATA_grafer.py

- Del 2 tidsserieanalyse:
  python Miniprojekt2_AIogDATA.py

- SQLite database:
  python setup_sqlite.py

- PostgreSQL database:
  Saet DATABASE_URL hvis standardforbindelsen ikke passer, og koer:
  python setup_postgresql_sqlalchemy.py

Bemerk:
- SQLite bruger den originale CSV-fil medical_students_dataset.csv.
- PostgreSQL kraever en lokal eller ekstern PostgreSQL-server.
- repo_link.txt kan udfyldes med Git-linket efter upload.
