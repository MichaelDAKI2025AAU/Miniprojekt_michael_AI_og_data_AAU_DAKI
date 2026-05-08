import os

from sqlalchemy.exc import OperationalError
from sqlalchemy import Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from db_common import load_medical_students_data


DEFAULT_DATABASE_URL = (
    "postgresql+psycopg2://postgres:postgres@localhost:5432/medical_students_db"
)
TABLE_NAME = "medical_students"


class Base(DeclarativeBase):
    pass


class MedicalStudent(Base):
    __tablename__ = TABLE_NAME

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    student_id: Mapped[float | None] = mapped_column(Float, nullable=True)
    age: Mapped[float | None] = mapped_column(Float, nullable=True)
    gender: Mapped[str | None] = mapped_column(String(20), nullable=True)
    height: Mapped[float | None] = mapped_column(Float, nullable=True)
    weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    blood_type: Mapped[str | None] = mapped_column(String(10), nullable=True)
    bmi: Mapped[float | None] = mapped_column(Float, nullable=True)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    heart_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    blood_pressure: Mapped[float | None] = mapped_column(Float, nullable=True)
    cholesterol: Mapped[float | None] = mapped_column(Float, nullable=True)
    diabetes: Mapped[str | None] = mapped_column(String(10), nullable=True)
    smoking: Mapped[str | None] = mapped_column(String(10), nullable=True)


def get_database_url() -> str:
    return os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)


def validate_database_connection(engine, database_url: str) -> None:
    try:
        with engine.connect():
            pass
    except OperationalError as exc:
        raise SystemExit(
            "\nKunne ikke forbinde til PostgreSQL.\n"
            f"Forbindelse: {database_url}\n\n"
            "Tjek foerst dette:\n"
            "1. At PostgreSQL er installeret og korer.\n"
            "2. At databasen 'medical_students_db' findes.\n"
            "3. At brugernavn, adgangskode, host og port passer.\n"
            "4. At miljoevariablen DATABASE_URL er sat korrekt.\n\n"
            "Eksempel:\n"
            "set DATABASE_URL=postgresql+psycopg2://postgres:din_kode@localhost:5432/medical_students_db\n"
        ) from exc


def create_postgresql_database() -> None:
    df = load_medical_students_data()
    database_url = get_database_url()

    engine = create_engine(database_url)
    validate_database_connection(engine, database_url)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    Session = sessionmaker(bind=engine)

    records = df.where(df.notna(), None).to_dict(orient="records")

    with Session() as session:
        session.bulk_insert_mappings(MedicalStudent, records)
        session.commit()

        row_count = session.query(MedicalStudent).count()

    print(f"PostgreSQL database forbundet via: {database_url}")
    print(f"Tabelnavn: {TABLE_NAME}")
    print(f"Antal rækker indlæst: {row_count}")


if __name__ == "__main__":
    create_postgresql_database()
