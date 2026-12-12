import sqlite3


def open_db(db_path: str, timeout: int = 10):
    return sqlite3.connect(db_path, timeout=timeout)
