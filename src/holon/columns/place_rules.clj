(ns holon.columns.place-rules
  "What signals do at a place, and what a place shows: how likely each outcome is, by
  what is known of the place, of what stands there, and of the signal anywhere.

  All that is known of a place are its rows, {[look signal] {outcome times}}: what came
  of a signal while the place showed a look. An outcome is

  - a look: the agent stayed, and this is what the place showed then;
  - `:step`: it went where the rules of the frame lead (`frame-topology`);
  - `[:to frame place]`: it went anywhere else;
  - `:out`: it was gone, and nobody told where to.

  `[nil ::first]` tells what the place showed when the agent came for the first time in
  a visit, `[look nil]` what it showed when the agent came back to it, and `[nil ::left]`,
  as long as that is not known yet, how the agent left it.

  A row is not a rule that holds or does not. How sure it is what comes of a signal is
  told by how often it came. What a place does not tell yet, the frame that stands there
  does, and what that does not tell, all frames together do (`chance`). Nothing is kept
  here: who files what was sensed has the rows (`frames`)."
  (:require [holon.columns.frame-topology :as topology]
            [holon.free-energy :as fe]))

;; --------------------------------------------------------------- rows and outcomes

(defn plus
  "The table with what `rows` tell, or without it if `sign` is -1."
  [table rows sign]
  (reduce-kv (fn [table row outs]
               (let [now (reduce-kv (fn [o out n] (let [c (+ (long (get o out 0)) (* (long sign) (long n)))] (if (zero? c) (dissoc o out) (assoc o out c)))) (get table row {}) outs)]
                 (if (empty? now) (dissoc table row) (assoc table row now))))
             table rows))

(defn- total ^double [outs] (double (reduce-kv (fn [sum _ n] (+ (long sum) (long n))) 0 (or outs {}))))

(defn- gone? "Whether the agent was at another place then." [out] (or (= out :step) (= out :out) (vector? out)))

(defn kind
  "What an outcome is, whatever the look."
  [[look _] out]
  (cond (= out look) :same (vector? out) :link (gone? out) out :else :other))

(defn shown
  "All looks in the rows of a place: the places of the frame that stands there."
  [table]
  (reduce-kv (fn [s [look _] outs] (into (if look (conj s look) s) (remove gone?) (keys outs))) #{} table))

(defn left "What a place shows at the end of a piece, by its rows there." [rows] (key (first (get rows [nil ::left]))))

(defn after
  "The rows of a place in a piece as they count if an earlier piece of the visit
  left it showing `was`, nil if there is none. What it shows when the agent comes
  is told by that then, and not as for the first time."
  [rows was]
  (let [found (when was (get rows [nil ::first])) rows (dissoc rows [nil ::left])] (if found (plus (dissoc rows [nil ::first]) {[was nil] found} 1) rows)))

(defn plain "The rows as what stands there tells them: the agent was gone, wherever it went." [rows] (update-vals rows (fn [outs] (if (some gone? (keys outs)) (reduce-kv (fn [m out n] (update m (if (gone? out) :out out) (fnil + 0) n)) {} outs) outs))))

(defn found "What a place shows when the agent comes for the first time, mostly." [rows] (when-let [outs (get rows [nil ::first])] (key (apply max-key val outs))))
(defn all-found "What each place shows then, {place look}." [table] (reduce-kv (fn [m at rows] (if-let [look (found rows)] (assoc m at look) m)) {} table))

;; -------------------------------------------- how likely, if nothing is known there

(defn as-usual
  "By what the usual outcomes of a signal are known. Those where the rules name it are
  others than those where it is a link."
  [rules signal] (if (or (contains? #{nil ::first} signal) (topology/names? rules signal)) signal [signal]))

(defn anywhere
  "How likely an outcome is as far as nothing is known but what usually comes of
  the signal in a frame with those `:rules`. Where the agent went if it is gone, is
  another question (`how`)."
  ^double [{:keys [usual rules] :as state} [_ signal :as row] out]
  (let [known (double (count (get-in state [:looks :looks])))]
    (if (= signal ::first)
      (/ 1.0 (inc known)) ; as any look, or one never met
      (let [came (get usual (as-usual rules signal) {}) kinds (if signal 3.0 2.0) k (kind row out)
            n (if (gone? out) (+ (long (get came :step 0)) (long (get came :link 0))) (long (get came k 0)))
            p (/ (+ (double n) (/ 1.0 kinds)) (+ (total came) 1.0))]
        (if (= k :other) (/ p (max 1.0 known)) p))))) ; as any but the one it was, or one never met

(defn- how
  "How likely it was a step by the rules, or a way to somewhere else, given that
  the agent was gone."
  ^double [{:keys [usual rules]} signal out]
  (let [link? (vector? out) {:keys [step link] :or {step 0 link 0}} (get usual signal)]
    (cond (not (topology/names? rules signal)) (if link? 1.0 0.0)
          :else (/ (+ (double (if link? link step)) 0.5) (+ (double step) (double link) 1.0)))))

(defn- way
  "How likely it is that the agent went like that, once it is gone. `to` tells
  how likely a place is."
  ^double [state to [_ signal :as row] out]
  (if (vector? out) (* (how state signal out) (double (to row out))) (how state signal out)))

(defn usually
  "How likely an outcome is at a place if nothing is known."
  ^double [state to row out]
  (if (gone? out) (* (anywhere state row out) (way state to row out)) (anywhere state row out)))

;; ----------------------------------------------- how likely, by what came of it before

(def ^:private doubts "How much a first time may leave open. How likely each is, is learned." [0.001 0.01 0.1 1.0])

(defn rising
  "log of x (x + 1) .. for so many."
  ^double [x times]
  (let [times (long times) x (double x)] (loop [i 0 p 1.0 sum 0.0] (if (= i times) (+ sum (Math/log p)) (if (< p 1.0e200) (recur (inc i) (* p (+ x i)) sum) (recur i 1.0 (+ sum (Math/log p))))))))

(defn- runs-of
  "How likely the outcomes of a row are, one after the other, if `known` came of
  it before, for each doubt."
  [known outs base]
  (let [n (total known) parts (reduce-kv (fn [parts out times] (conj parts [(double (get known out 0)) (double (base out)) (long times)])) [] outs)]
    (if (and (= 1 (count parts)) (= 1 (long (peek (nth parts 0)))))
      (let [[had open] (nth parts 0) had (double had) open (double open)] (mapv (fn [doubt] (let [doubt (double doubt)] (/ (+ had (* doubt open)) (+ n doubt)))) doubts))
      (mapv (fn [doubt]
              (let [doubt (double doubt)]
                (loop [i 0 n n sum 0.0]
                  (if (= i (count parts)) (Math/exp sum)
                      (let [[had open times] (nth parts i)] (recur (inc i) (+ n (double times)) (+ sum (- (rising (+ (double had) (* doubt (double open))) times) (rising (+ n doubt) times)))))))))
            doubts))))

(defn run-cost
  "How surprising the outcomes of a row are after `known`, in a level. `base`
  tells how likely one is if nothing is known."
  ^double [level known outs base]
  (let [runs (runs-of known outs base) ws (:doubts level)]
    (loop [i 0 sum 0.0] (if (= i (count runs)) (- (Math/log (max 1.0e-300 sum))) (recur (inc i) (+ sum (* (double (nth ws i)) (double (nth runs i)))))))))

(defn doubting
  "The memory with how likely each doubt is by all runs of outcomes, [[outs base]
  ..]."
  [level runs]
  (assoc level :doubts
         (fe/belief (reduce (fn [sums [outs base]]
                           (if (< 1.0 (total outs)) (mapv (fn [sum run] (+ (double sum) (Math/log (max 1.0e-300 (double run))))) sums (runs-of nil outs base)) sums)) ; once tells nothing
                         (mapv (constantly 0.0) doubts) runs))))

(defn first-look "How likely a place of a frame shows the look when the agent comes for the first time." ^double [state level rows look] (Math/exp (- (run-cost level (get rows [nil ::first]) {look 1} #(anywhere state [nil ::first] %)))))

(defn chance
  "How likely an outcome is at a place that tells `rows`. `to` tells how likely a
  way leads to a place."
  ^double [state to rows stands row out]
  (let [any (anywhere state row out) alike (double (get-in state [:memory :alike])) left (if (gone? out) (way state to row out) 1.0) told (if (gone? out) :out out)
        ;; the doubts as likely as they are by what came of the row
        of (fn [outs out base usual] (let [n (total outs) ws (map #(* (double %1) (double %2)) (get-in state [:memory :doubts]) (runs-of nil (or outs {}) usual)) all (double (reduce + 0.0 ws))]
                                       (reduce + 0.0 (map (fn [d w] (* (/ (double w) all) (/ (+ (double (get outs out 0)) (* (double d) (double base))) (+ n (double d))))) doubts ws))))]
    (of (get rows row) out
        (* left (double (reduce (fn [sum [table w]] (+ (double sum) (* (double w) (+ (* alike (double (of (get table row) told any #(anywhere state row %)))) (* (- 1.0 alike) any))))) 0.0 stands)))
        #(usually state to row %))))

;; ------------------------------------------------------------ what a place costs

(defn either
  "A part of a frame is as the frame has it, as often as `alike` says, or
  something else is there. Both are given in nats."
  ^double [alike as-told other]
  (let [a (- (double as-told) (Math/log (double alike))) b (- (double other) (Math/log (- 1.0 (double alike)))) best (min a b)]
    (- best (Math/log (+ (Math/exp (- best a)) (Math/exp (- best b)))))))

(defn row-costs
  "How surprising the outcomes of a row of a place are, as functions of the row and
  what came of it: by what the frame has `known` there, and where the ways among
  them lead if something else stands there. `to` tells how likely a way leads to a
  place."
  [state level to known]
  [(fn [row outs] (run-cost level (get known row) outs #(usually state to row %)))
   (fn [row outs] (let [ways (into {} (filter (comp gone? key)) outs)] (if (empty? ways) 0.0 (run-cost level nil ways #(way state to row %)))))])

(defn of-all ^double [cost rows] (reduce-kv (fn [sum row outs] (+ (double sum) (double (cost row outs)))) 0.0 rows))

(defn place-cost
  "How surprising the rows of a place are if the frame has `known` there. Else
  something else stands there, that is a frame as any other. `other` gives the
  nats of that."
  ^double [state level to other known rows]
  (let [[as-known led] (row-costs state level to known) else (+ (double (other (plain rows))) (of-all led rows))]
    (if known (either (:alike level) (of-all as-known rows) else) else)))
