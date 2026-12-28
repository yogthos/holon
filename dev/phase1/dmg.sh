#!/bin/zsh
# NAME NAMESPACE [TEST ..] [, NAMESPACE ..] : a damaged copy, till a test notices; one line to gates/dmg.txt
N=/private/tmp/claude-501/s/993404456867/scratchpad
cd $N/dmg/$1 || exit 1
out=$N/out/dmg.$1.txt
JOLT_STACK_LIMIT=64m jolt -A:test $N/bin/until-red.clj "$@" > $out 2>&1
line=$(grep "^DAMAGED" $out); echo "${line:-DAMAGED $1 BROKE OFF $(head -1 $out | cut -c1-160)}" >> $N/gates/dmg.txt
