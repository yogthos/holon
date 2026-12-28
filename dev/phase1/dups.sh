#!/bin/zsh
# FILE .. : names that a file defines more than once
for f in "$@"; do grep -oE "^\(def[a-z]*-? +(\^[^ ]+ +)*[^ )]+" $f | grep -v "^(defmethod" | awk '{print $NF}' | sort | uniq -d | sed "s#^#$f #"; done
