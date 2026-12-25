# Rayforce against SQLite and plain Jolt

[Rayforce](https://github.com/RayforceDB/rayforce) (MIT) is meant as a faster
store for long-term memory and for lookups over much of it at once, see
[#160](https://github.com/yogthos/holon/issues/160). Holon does not use it yet:
these are the measurements that decision rests on.

```sh
bench/rayforce/run.sh                       # downloads and builds a pinned commit
RAYFORCE_DIR=~/src/rayforce bench/rayforce/run.sh   # uses a build that is there
```

It needs git, make, gcc, python3 and jolt. The build goes to `target/rayforce`,
and `librayforce.so` to `native/` for development. Neither is in git.

One run on a machine that was busy with other work, so take the numbers as rough.
Rayforce is called from C: what a call from Jolt costs is not in them.

| | Rayforce | now |
|---|---|---|
| distances from one of 25 places | 0.005 ms + 0.048 ms to build the graph | 0.14 ms, Jolt |
| of 1 024 | 0.086 ms + 0.18 ms | 8.1 ms |
| of 10 000 | 1.4 ms + 2.0 ms | 94 ms |
| 100 000 rows counted by cell | 0.37 ms | 12 ms, SQLite |
| 28 rows of 100 000, by cell and state | 0.27 ms | 0.075 ms, SQLite with an index |
| last 32 rows of a cell, of 100 000 | 0.24 ms | 0.084 ms, SQLite with an index |
| append a row | 0.006 ms, in memory | 40 ms, safe on disk |

What to know before using it:

- A search goes at most 255 steps far. What is farther away is left out without
  an error: of 99 856 places it returned 32 896.
- A graph is built from a list of edges, so a changed map is built again.
- No ABI is promised between revisions, so the commit is pinned.
- One thread evaluates at a time.
- The build uses `-march=native`. For binaries that go elsewhere, set
  `RAY_MARCH=x86-64-v3`.
