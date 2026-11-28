"""告警持久化：把异常读数写入 PostgreSQL。

设计为可选：未配置 DATABASE_URL 时静默跳过，保证本地/CI 无数据库也能跑。
"""
from __future__ import annotations

import os

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS alerts (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    temperature REAL NOT NULL,
    vibration REAL NOT NULL,
    pressure REAL NOT NULL,
    rotation_speed REAL NOT NULL,
    anomaly_score REAL NOT NULL
)
"""


class AlertStore:
    def __init__(self, dsn: str | None = None):
        self.dsn = dsn or os.getenv("DATABASE_URL")
        self._conn = None

    def connect(self):
        if not self.dsn:
            return False
        try:
            import psycopg
        except ImportError:
            return False
        self._conn = psycopg.connect(self.dsn)
        self._conn.execute(CREATE_TABLE)
        self._conn.commit()
        return True

    def save_alert(self, values: dict) -> None:
        if self._conn is None:
            return
        with self._conn.cursor() as cur:
            cur.execute(
                "INSERT INTO alerts (temperature, vibration, pressure, rotation_speed, anomaly_score) "
                "VALUES (%s, %s, %s, %s, %s)",
                (values["temperature"], values["vibration"], values["pressure"],
                 values["rotation_speed"], values["anomaly_score"]),
            )
        self._conn.commit()


store = AlertStore()
