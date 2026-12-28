#!/bin/zsh
# DIR OUTDIR PART NAMESPACE [TEST ..] : some tests of a namespace in a frozen copy (absolute path), one line in OUTDIR/results.txt
N=/private/tmp/claude-501/s/993404456867/scratchpad
dir=$1 out=$2 part=$3 ns=$4; shift 4
cd $dir && JOLT_STACK_LIMIT=64m jolt -A:test $N/bin/run.clj $ns "$@" > $out/$ns.$part.txt 2>&1
line=$(grep '^RESULT' $out/$ns.$part.txt | sed 's/\[.*\] {/{/'); echo "${dir:t} $part ${line:-NO RESULT $ns}" >> $out/results.txt
