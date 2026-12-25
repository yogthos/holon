"""The same lookups in SQLite, with the indexes a store would have.

usage: sqlite.py FILE, which is written anew
"""
import os
import sqlite3
import sys
import time

path = sys.argv[1]


def timed(db, name, query, args, times):
    start = time.perf_counter()
    for i in range(times):
        rows = db.execute(query, args(i)).fetchall()
    took = (time.perf_counter() - start) / times * 1e3
    print(f"sqlite   {name:28} {took:9.4f} ms  rows {len(rows)}")


for n in (10_000, 100_000):
    for end in ("", "-wal", "-shm"):
        if os.path.exists(path + end):
            os.remove(path + end)
    db = sqlite3.connect(path, isolation_level=None)
    db.execute("pragma journal_mode=wal")
    db.execute("create table e(id integer primary key, cell int, state int, end int, sal int)")
    db.execute("create index by_end on e(cell, end)")
    db.execute("create index by_state on e(cell, state)")
    db.execute("begin")
    db.executemany("insert into e values(?,?,?,?,?)",
                   ((i, 7919 * i % 400, i % 9, i, 31 * i % 97) for i in range(n)))
    db.execute("commit")
    print("rows", n)
    timed(db, "by cell and state", "select * from e where cell=? and state=?", lambda i: (37, 3), 200)
    timed(db, "last 32 of a cell", "select * from e where cell=? order by end desc limit 32", lambda i: (37,), 200)
    timed(db, "count by cell", "select cell, count(*) from e group by cell", lambda i: (), 20)
    timed(db, "append a row (on disk)", "insert into e values(?,?,?,?,?)", lambda i: (n + i, 1, 2, 3, 4), 50)
    db.close()
