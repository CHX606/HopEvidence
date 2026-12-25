"""从原始三元组建表，以 SQL 连接独立核对集合执行器的输出。"""

import sqlite3
from pathlib import Path


def create_database(filename: Path) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE fact(subject TEXT, role TEXT, object TEXT)")
    with filename.open(encoding="utf8") as stream:
        db.executemany(
            "INSERT INTO fact VALUES (?, ?, ?)",
            (line.rstrip("\n").split("|") for line in stream),
        )
    db.execute("CREATE INDEX forward ON fact(subject, role, object)")
    db.execute("CREATE INDEX reverse ON fact(object, role, subject)")
    return db


def lookup(db: sqlite3.Connection, start: str, route: tuple[str, ...]) -> set[str]:
    roles = {
        "actor": "starred_actors",
        "director": "directed_by",
        "writer": "written_by",
        "genre": "has_genre",
        "language": "in_language",
        "year": "release_year",
    }
    params: tuple[str, ...]
    if route[0] != "movie":
        sql = """SELECT b.object FROM fact a JOIN fact b USING(subject)
                 WHERE a.object = ? AND a.role = ? AND b.role = ? AND b.object <> ?"""
        params = (start, roles[route[0]], roles[route[-1]], start)
    elif len(route) == 3:
        sql = """SELECT b.subject FROM fact a JOIN fact b USING(object, role)
                 WHERE a.subject = ? AND a.role = ? AND b.subject <> ?"""
        params = (start, roles[route[1]], start)
    else:
        sql = """SELECT c.object FROM fact a JOIN fact b USING(object, role)
                 JOIN fact c ON c.subject = b.subject
                 WHERE a.subject = ? AND a.role = ? AND b.subject <> ?
                 AND c.role = ? AND c.object <> ?"""
        params = (start, roles[route[1]], start, roles[route[-1]], start)
    return {r[0] for r in db.execute(sql, params)}
