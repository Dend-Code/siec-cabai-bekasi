"""Modul basis data SQLAlchemy mencerminkan tabel inti ERD SIEC."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import Boolean, Column, Date, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

Base = declarative_base()


class HargaHarian(Base):
    __tablename__ = "harga_harian"
    id_harga = Column(Integer, primary_key=True, autoincrement=True)
    tanggal = Column(Date, unique=True, nullable=False)
    wilayah = Column(String(64), default="Kota Bekasi")
    komoditas = Column(String(64), default="Cabai Merah Keriting")
    harga_rp = Column(Float, nullable=False)
    is_imputasi = Column(Boolean, default=False)


class DatasetMingguan(Base):
    __tablename__ = "dataset_mingguan"
    id_mingguan = Column(Integer, primary_key=True, autoincrement=True)
    week_start = Column(Date, unique=True, nullable=False)
    harga_mean = Column(Float, nullable=False)
    log_harga = Column(Float, nullable=False)
    ma4_rp = Column(Float, nullable=False)
    wow_pct = Column(Float, nullable=True)
    dummy_hujan = Column(Integer, default=0)


class ModelProyeksi(Base):
    __tablename__ = "model_proyeksi"
    id_model = Column(Integer, primary_key=True, autoincrement=True)
    algoritma = Column(String(64), nullable=False)
    horizon_minggu = Column(Integer, nullable=False)
    mae_validasi = Column(Float, nullable=False)
    rmse_validasi = Column(Float, nullable=False)
    mape_validasi = Column(Float, nullable=False)
    mape_baseline = Column(Float, nullable=False)
    aktif = Column(Boolean, default=True)
    tgl_latih = Column(DateTime, default=datetime.utcnow)


class HasilProyeksi(Base):
    __tablename__ = "hasil_proyeksi"
    id_proyeksi = Column(Integer, primary_key=True, autoincrement=True)
    algoritma = Column(String(64), nullable=False)
    week_target = Column(Date, nullable=False)
    horizon_minggu = Column(Integer, nullable=False)
    harga_prediksi = Column(Float, nullable=False)
    ci_lower_80 = Column(Float, nullable=False)
    ci_upper_80 = Column(Float, nullable=False)
    ci_lower_95 = Column(Float, nullable=False)
    ci_upper_95 = Column(Float, nullable=False)
    prob_tembus_70k_pct = Column(Float, nullable=False)
    dibuat_pada = Column(DateTime, default=datetime.utcnow)


class LogPeringatan(Base):
    __tablename__ = "log_peringatan"
    id_log = Column(Integer, primary_key=True, autoincrement=True)
    week_start = Column(Date, nullable=False)
    status_siaga = Column(String(24), nullable=False)
    pemicu = Column(Text, nullable=False)
    dicatat_pada = Column(DateTime, default=datetime.utcnow)


class HargaAcuan(Base):
    __tablename__ = "harga_acuan"
    id_acuan = Column(Integer, primary_key=True, autoincrement=True)
    regulasi = Column(String(128), nullable=False)
    hap_bawah_rp = Column(Float, nullable=False)
    hap_atas_rp = Column(Float, nullable=False)
    aktif = Column(Boolean, default=True)


def get_engine(db_url: str | None = None):
    if db_url is None:
        default_sqlite = Path(__file__).resolve().parent.parent / "data" / "siec.db"
        db_url = os.getenv("DATABASE_URL", f"sqlite:///{default_sqlite}")
    return create_engine(db_url, echo=False, future=True)


def init_db(db_url: str | None = None):
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)
    return engine


def sync_snapshot_to_db(
    df_daily,
    df_weekly,
    eval_rows: list[dict],
    forecast_df,
    market_status: dict,
    db_url: str | None = None,
) -> None:
    """Menyimpan snapshot hasil ETL, evaluasi model, proyeksi, dan status siaga ke database."""
    engine = init_db(db_url)
    with Session(engine) as session:
        session.query(HargaHarian).delete()
        session.query(DatasetMingguan).delete()
        session.query(ModelProyeksi).delete()
        session.query(HasilProyeksi).delete()

        session.add_all(
            [
                HargaHarian(
                    tanggal=row["tanggal"].date(),
                    wilayah=str(row["kota"]),
                    komoditas=str(row["komoditas"]),
                    harga_rp=float(row["harga_rp_kg"]),
                    is_imputasi=bool(row["is_imputasi"]),
                )
                for _, row in df_daily.iterrows()
            ]
        )

        session.add_all(
            [
                DatasetMingguan(
                    week_start=row["week_start"].date(),
                    harga_mean=float(row["harga_rp_kg"]),
                    log_harga=float(row["log_harga"]),
                    ma4_rp=float(row["ma4_rp"]),
                    wow_pct=None if row["wow_pct"] != row["wow_pct"] else float(row["wow_pct"]),
                    dummy_hujan=int(row["dummy_hujan"]),
                )
                for _, row in df_weekly.iterrows()
            ]
        )

        naive_map = {r["horizon_minggu"]: r["mape"] for r in eval_rows if "Naive" in r["model"]}
        for r in eval_rows:
            session.add(
                ModelProyeksi(
                    algoritma=r["model"],
                    horizon_minggu=int(r["horizon_minggu"]),
                    mae_validasi=float(r["mae"]),
                    rmse_validasi=float(r["rmse"]),
                    mape_validasi=float(r["mape"]),
                    mape_baseline=float(naive_map.get(r["horizon_minggu"], r["mape"])),
                    aktif=("ARIMA(1,1,1)" in r["model"]),
                )
            )

        for _, row in forecast_df.iterrows():
            session.add(
                HasilProyeksi(
                    algoritma="ARIMA(1,1,1)",
                    week_target=row["week_target"].date(),
                    horizon_minggu=int(row["horizon_minggu"]),
                    harga_prediksi=float(row["harga_prediksi"]),
                    ci_lower_80=float(row["ci_lower_80"]),
                    ci_upper_80=float(row["ci_upper_80"]),
                    ci_lower_95=float(row["ci_lower_95"]),
                    ci_upper_95=float(row["ci_upper_95"]),
                    prob_tembus_70k_pct=float(row["prob_tembus_70k_pct"]),
                )
            )

        if session.query(HargaAcuan).count() == 0:
            session.add(
                HargaAcuan(
                    regulasi="Perbadan 11/2022 (diperbarui Perbadan 12/2024)",
                    hap_bawah_rp=37000.0,
                    hap_atas_rp=55000.0,
                    aktif=True,
                )
            )

        session.add(
            LogPeringatan(
                week_start=date.fromisoformat(market_status["week_start"]),
                status_siaga=market_status["status_siaga"],
                pemicu=f"Harga Rp{market_status['harga_terkini']:,.0f}, WoW {market_status['wow_pct']:+.2f}%",
            )
        )
        session.commit()
