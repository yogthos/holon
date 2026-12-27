#!/usr/bin/env bash
# run.sh KIND WHAT [SEED [MOMENTS]] : one check of the new core, see README.md
cd "$(dirname "$0")/../.." && mkdir -p target/measure
D=dev/measure
case $1 in
  m) timeout 1200 jolt -A:test $D/tone.clj "$2" ;;
  l) timeout 1200 jolt -A:test "$D/tonel_$2.clj" "$2" ;;
  v) timeout 900 jolt -A:test $D/t1.clj "$2" ;;
  a) timeout 1500 jolt -A:bench $D/ag.clj "$2" "$3" 40 16 ;;
  x) timeout 1500 jolt -A:bench $D/mix.clj "$2" 60 ;;
  t) timeout 1500 jolt -A:bench $D/lt.clj "$2" ;;
  o) timeout 1500 jolt -A:bench -m holon.bench.objects models "$2" "$3" 5 4 100 ;;
  b) timeout 900 jolt -A:bench $D/signb.clj "$2" plain | sort | uniq -c ;;
  r) timeout 900 jolt -A:bench $D/ask.clj asking "$2" 200 ;;
  c) if [ "$2" = check ]; then timeout 900 jolt -A:test:bench $D/frame_cutover.clj check
     else line=$(timeout 1500 jolt -A:test:bench $D/frame_cutover.clj "$2" "$3" "${4:-128}") && echo "$line" | tee -a "target/measure/frame_cutover-$(git rev-parse --short HEAD).edn"; fi ;;
esac 2>&1 | grep -E "^ *[0-9]* SB|^ASK|^TEST|^RESULT|AGENT|OBJECTS|two doors|MIX [0-9]|^.:world|actual|rror:|rror\[|xception" | cut -c1-240 | sed "s/^/$2 $3 /" | grep . || echo "$2 $3${4:+ $4} TIMEOUT"
