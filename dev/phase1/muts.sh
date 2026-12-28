#!/bin/zsh
# FROM : every damaged copy one after the other
N=/private/tmp/claude-501/s/993404456867/scratchpad; Q=$N/planner; F=src/holon/agent/place_plan.clj; M=$Q/mut.sh
syn=a-belief-is-one-situation-by-all-its-readings; way=on-a-learned-map-it-goes-the-shortest-way-to-what-is-wanted
$M $1 $2-likeliest $F "(let [believed (filter (comp pos? double :weight) believed) ==> (let [believed (let [all (filter (comp pos? double :weight) believed) one (:reading (apply max-key :weight all))] (filter #(= one (:reading %)) all))" $syn $way
$M $1 $2-beam8 $F ':beam * readings) ==> :beam * 1)' $syn
$M $1 $2-allknown $F "(conj [(* p rest) i unseen (* p rest) false true]) ==> (conj [(* p rest) i i (* p rest) false])" $syn $way
$M $1 $2-noothers $F '(and (not (contains? @rows n)) (or (met ==> (and false (or (met' $syn $way
$M $1 $2-nonear $F ':near (partial in-common @known) :rows ==> :near nil :rows' $syn $way
$M $1 $2-strays $F '(and (not (strays? laid @as-it-is plan discount slot)) ==> (and true' $syn $way
$M $1 $2-hopenear $F '(if (by-others? laid) (laid-out (assoc plan :near nil)) laid) ==> laid' what-is-hoped-for-is-never-less-than-there-is $syn
$M $1 $2-byreading $F 'alike? (fn [a b] (= (as a) (as b))) mine ==> alike? = mine' $syn $way on-a-learned-map-one-plan-is-enough-to-get-there
