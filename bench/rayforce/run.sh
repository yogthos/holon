#!/usr/bin/env bash
# Builds Rayforce at a pinned commit and compares it with SQLite, see README.md.
# RAYFORCE_DIR uses a build that is already there.
set -euo pipefail

root=$(cd "$(dirname "$0")/../.." && pwd)
here=$root/bench/rayforce
work=$root/target/rayforce
commit=c13cc495b0b91e17c3912cab8d3693c1bcc6c6b7
src=${RAYFORCE_DIR:-$work/src}
mkdir -p "$work" "$root/native"

if [ ! -f "$src/librayforce.a" ] || [ ! -f "$src/librayforce.so" ]; then
  if [ ! -d "$src/.git" ]; then
    git init -q "$src"
    git -C "$src" fetch -q --depth 1 https://github.com/RayforceDB/rayforce "$commit"
    git -C "$src" checkout -q FETCH_HEAD
  fi
  # gcc 11 warns where clang does not, so warnings must not stop the build
  make -C "$src" -j"${JOBS:-2}" lib shared CC="${CC:-gcc}" \
    WARNS_BASE="-Wall -Wextra -Wstrict-prototypes -Wno-unused-parameter" > "$work/build.log" 2>&1 \
    || { tail -20 "$work/build.log"; exit 1; }
fi

# for development, kept out of git
cp "$src/librayforce.so" "$root/native/"

"${CC:-gcc}" -O2 -march=native -I"$src/include" -I"$src/src" "$here/rayforce.c" \
  "$src/librayforce.a" -lm -lpthread -ldl -o "$work/bench"
"$work/bench"
python3 "$here/sqlite.py" "$work/episodes.db"
(cd "$root" && jolt "$here/distances.clj")
