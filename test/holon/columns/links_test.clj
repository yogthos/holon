(ns holon.columns.links-test
  "Ways that lead to another map, and places that stay as they were left. The
  core gets actions without names and what is sensed, and nothing else."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.models :as models]
            [holon.rng :as rng]))

(def ^:private walk {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- looks-of [r places] (zipmap places (repeatedly #(vec (sort (rng/sample-indices r 150 10))))))

(defn- inside
  "A room of 4 x 3, where :e leads from one place into something else, and back
  out from where it came in: `:stairs` to a room, `:call` to a line of steps."
  [what r]
  (let [stairs? (= what :stairs)
        shown (looks-of r (concat (for [x (range 4) y (range 3)] [:out x y]) (if stairs? (for [x (range 3) y (range 3)] [:in x y]) (for [x (range 5)] [:in x 0]))))
        spot [:out (rng/next-int! r 4) (rng/next-int! r 3)] entry (if stairs? [:in 1 1] [:in 0 0])]
    {:start [:out 0 0] :see shown :near? #{spot entry} :kind (fn [from _ to] [(first from) (first to)])
     :go (fn [[w x y :as at] a]
           (if (= a :e)
             (condp = at spot entry entry spot at)
             (let [[dx dy] (if (and (not stairs?) (= w :in)) ({:a [1 0] :b [-1 0]} a [0 0]) (walk a)) to [w (+ x dx) (+ y dy)]] (if (shown to) to at))))}))

(defn- two-ways
  "A room of 4 x 3 with two ways by the same signal into one of 3 x 3, and back.
  `:fits`: both lie alike, as stairs in a house do, so the rooms could be layers
  of one map. `:clashes`: they do not."
  [what r]
  (let [shown (looks-of r (concat (for [x (range 4) y (range 3)] [:out x y]) (for [x (range 3) y (range 3)] [:in x y])))
        pairs {[:out 0 0] [:in 0 0] [:out 2 2] (if (= what :fits) [:in 2 2] [:in 1 0])} way (into pairs (map (fn [[a b]] [b a])) pairs)]
    {:start [:out 0 0] :see shown :near? (set (keys way)) :kind (fn [from _ to] [(first from) (first to)])
     :go (fn [[w x y :as at] a] (if (= a :e) (way at at) (let [[dx dy] (walk a) to [w (+ x dx) (+ y dy)]] (if (shown to) to at))))}))

(defn- doors
  "Two rooms of 3 x 4 with two doors between them. A door is opened and closed
  from both sides, and stays as it is meanwhile."
  [r]
  (let [k1 (rng/next-int! r 2) k2 (+ 2 (rng/next-int! r 2)) cells (for [x (range 6) y (range 4)] [x y])
        door-of {[2 k1] 0 [3 k1] 0 [2 k2] 1 [3 k2] 1} shown (looks-of r cells) ajar (looks-of r (sort (keys door-of)))
        open? (fn [{:keys [at open]}] (contains? open (door-of at)))]
    {:start {:at [0 0] :open #{}} :near? (comp door-of :at)
     :see (fn [{:keys [at] :as w}] (if (open? w) (ajar at) (shown at)))
     :kind (fn [w a _] (if (and (door-of (:at w)) (= a :e)) :switch :walk))
     :go (fn [{:keys [at open] :as w} a]
           (if (= a :e)
             (if-let [d (door-of at)] (assoc w :open (if (open d) (disj open d) (conj open d))) w)
             (let [to (mapv + at (walk a))]
               (if (and (shown to) (or (= (< (first at) 3) (< (first to) 3)) (and (= (door-of at) (door-of to)) (open? w)))) (assoc w :at to) w))))}))

(defn- wander
  "Random steps. Gives the state, and [right wrong no-idea] for the second half
  by the `kind` of step, with the `:world`, where the agent is in it (`:at`) and
  the `:names` its actions go by. Any engine can be sent."
  [world seed steps & [{:keys [nothing observe expected] :or {nothing models/nothing observe models/observe expected models/expected}}]]
  (let [r (rng/make-rng seed) {:keys [start go see near? kind] :as of} (world r) actions [:a :b :c :d :e]
        names (zipmap actions (sort-by (fn [_] (rng/next-double! r)) (range 100 105)))]
    (loop [i 0 w start state (observe nothing nil (see start)) right {}]
      (if (= i steps)
        {:state state :right right :world of :at w :names names}
        (let [a (if (and (near? w) (< (rng/next-double! r) 0.3)) :e (nth actions (rng/next-int! r 5))) to (go w a) guess (expected state (names a))
              hit (cond (nil? guess) [0 0 1] (= guess (see to)) [1 0 0] :else [0 1 0])]
          (recur (inc i) to (observe state (names a) (see to)) (cond-> right (<= (quot steps 2) i) (update (kind w a to) #(mapv + (or % [0 0 0]) hit)))))))))

(defn- sure? [right] (every? (fn [[_ [_ wrong no-idea]]] (and (<= wrong 1) (<= no-idea 4))) right))

(deftest stairs-lead-to-another-map
  (let [{:keys [right state]} (wander (partial inside :stairs) 16 600)]
    (println "  stairs" right)
    (is (= 4 (count right)) "it went both ways")
    (is (= [9 12] (:places (models/outline state))) "each room is a map of its own")
    (is (sure? right))))

(deftest rooms-that-were-mixed-up-are-sorted-out
  ;; one was laid over the other here, until all was gone through at step 512
  (is (= [9 12] (:places (models/outline (:state (wander (partial inside :stairs) 5 600)))))))

(deftest a-call-is-no-other-than-stairs
  (let [{:keys [right state]} (wander (partial inside :call) 17 600)]
    (println "  call" right)
    (is (= [5 12] (:places (models/outline state))) "the steps in it, and the room it was called from")
    (is (sure? right))))

(deftest a-door-stays-as-it-was-left
  (let [{:keys [right state]} (wander doors 5 600)]
    (println "  doors" right)
    (is (= 24 (count (:places (:model (first (:hypotheses state)))))) "two rooms are one map")
    (is (sure? right))))

(deftest what-moves-nothing-is-not-taken-for-a-fresh-start
  ;; both have no place on the grid, and were counted as one way
  (let [turn {:a :a} from {:id 0 :turn turn :path [{:at [0.0]}]} way (ns-resolve 'holon.columns.models 'way)]
    (is (= [0 [0.0] :e] (way from :e)))
    (is (= [0 [0.0] nil] (way from nil)))))
