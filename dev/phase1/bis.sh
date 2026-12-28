#!/bin/zsh
# DIR LABEL NAMESPACE TEST.. : one line with the result of some tests in a copy
N=/private/tmp/claude-501/s/993404456867/scratchpad; d=$1 l=$2; shift 2
cd $d && JOLT_STACK_LIMIT=64m jolt -A:test $N/bin/run.clj "$@" > $N/bis/${d:t}.$l.txt 2>&1; echo "${d:t} $l $(grep ^RESULT $N/bis/${d:t}.$l.txt | grep -o '{:pass.*')"
