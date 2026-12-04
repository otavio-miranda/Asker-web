import sqlite3
from pathlib import Path

def build_database(db_path: Path | None = None) -> None:
    target = db_path or Path(__file__).with_name("asker.db")
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge_base (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                question_norm TEXT NOT NULL,
                answer TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                question_norm, topic, agent_id, answer,
                content='knowledge_base', content_rowid='id'
            )
            """
        )
        conn.commit()
