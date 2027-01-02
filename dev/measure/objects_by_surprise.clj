;; SEED STEPS : does surprise alone find what is an object? Places are given, all else is
;; [place signal] -> what came next, counted. For each place it is open
;; - `:one`: with which places it shares where the object is (one object seen from several places). What was seen of it last, from any of them, tells
;; - `:kind`: with which places it shares its counts (the same object met again)
;; A choice other than the plain one is paid for, and taken if all that was sensed costs less then.
(require '[holon.rng :as rng])
(let [[seed steps] (map parse-long *command-line-args*) r (rng/make-rng seed)
      walk {:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} signals [:a :b :c :d :e]
      cells (for [x (range 6) y (range 4)] [x y])
      ;; two doors alike, each seen from both sides, a switch, and at [5 3] what looks like a shut door and is none
      door {[2 0] [0 :left] [3 0] [0 :right] [2 2] [1 :left] [3 2] [1 :right]}
      see (fn [{:keys [at open on?]}] (cond (door at) (let [[d side] (door at)] [side (if (open d) :open :shut)]) (= at [0 3]) [:switch on?] (= at [5 3]) [:left :shut] :else [:plain at]))
      go (fn [{:keys [at open] :as w} s]
           (if (= s :e)
             (cond (door at) (update w :open #(let [d (first (door at))] (if (% d) (disj % d) (conj % d)))) (= at [0 3]) (update w :on? not) :else w)
             (let [to (mapv + at (walk s)) through? (not= (< (first at) 3) (< (first to) 3))]
               (if (and (some #{to} cells) (or (not through?) (and (door at) (door to) (open (first (door at)))))) (assoc w :at to) w))))
      lived (loop [n 0 w {:at [0 0] :open #{} :on? false} out []]
              (if (= n steps) out (let [s (signals (rng/next-int! r 5)) w' (go w s)] (recur (inc n) w' (conj out [(:at w) (see w) s (:at w') (see w')])))))
      looks (count (set (map peek lived))) base (/ 1.0 looks) places (vec (distinct (map #(nth % 3) lived)))
      ;; what was last seen at each place when each step was taken
      events (loop [[[from look s to shown] & more] lived last {} out []]
               (if (nil? from) out
                   (let [n (count out) last (assoc last from [n from look])] (recur more (assoc last to [(inc n) to shown]) (conj out {:stay? (= from to) :at to :look look :s s :shown shown :last last})))))
      cost (fn [{:keys [one kind]}]
             (loop [[{:keys [stay? at look s shown last]} & more] events rows {} sum 0.0]
               (if (nil? at) sum
                   (let [key (if stay? [(kind at) look s] (let [[_ from seen] (reduce (fn [a b] (if (neg? (compare (first a) (first b))) b a)) [-1 nil nil] (keep #(when (= (one at) (one %)) (get last %)) places))] [(kind at) (when from (kind from)) seen]))
                         row (get rows key {}) n (reduce + 0 (vals row)) p (/ (+ (double (get row shown 0)) base) (+ n 1.0))]
                     (recur more (assoc-in rows [key shown] (inc (long (get row shown 0)))) (- sum (Math/log p)))))))
      paid (fn [{:keys [one kind] :as m}] (+ (double (cost m)) (* (Math/log (count places)) (+ (count (filter (fn [[a b]] (not= a b)) one)) (count (filter (fn [[a b]] (not= a b)) kind))))))
      plain {:one (zipmap places places) :kind (zipmap places places)}
      ;; only places that ever showed two looks, or a look seen elsewhere as well, can gain
      showed (reduce (fn [m {:keys [at shown]}] (update m at (fnil conj #{}) shown)) {} events)
      may (filterv (fn [p] (or (< 1 (count (showed p))) (some (fn [q] (and (not= p q) (some (showed p) (showed q)))) places))) places)
      tries (for [p may q may :when (not= p q) what [:one :kind]] [what p q])
      found (loop [m plain c (paid plain)]
              (let [[c' m'] (apply min-key first (map (fn [[what p q]] (let [m (assoc-in m [what p] (get-in m [what q] q)) ] [(paid m) m])) tries))]
                (if (< c' (- c 1.0e-9)) (recur m' c') m)))
      show (fn [m] (into {} (remove (fn [[a b]] (= a b)) m)))]
  (println "OB seed" seed "steps" steps "plain" (Math/round (paid plain)) "found" (Math/round (paid found)) "nats")
  (println "OB   seen from elsewhere too" (show (:one found)))
  (println "OB   the same object again  " (show (:kind found))))
