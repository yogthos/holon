(ns holon.columns.models-test
  (:require [clojure.string :as str]
            [clojure.test :refer [deftest is testing]]
            [holon.bench.objects :as objects]
            [holon.columns.models :as models]
            [holon.rng :as rng]))

(deftest things-met-one-after-the-other-are-kept-apart
  (doseq [[which least] [["distinct" 80] ["turned" 80]]]
    (testing which
      (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (objects/cases which) :things 5 :pool 30 :noise 0 :epochs 4 :seed 2 :steps 30))
            {:keys [things turns]} ((:outline (objects/engines "models")) state)]
        (println " " which epochs things)
        (is (= 5 things) "one model for each thing, without being told how many there are")
        (is (= 8 turns) "every way to turn or mirror a square, found from the actions")
        (is (<= least (peek (peek epochs))) "most looks are foretold")))))

(deftest places-that-look-alike-are-not-laid-on-top-of-each-other
  ;; 6 looks for 9 places. Two maps still being drawn differ, also if the agent
  ;; is at the same place on both
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "similar") :epochs 2 :seed 4 :steps 100))
        {:keys [places]} ((:outline (objects/engines "models")) state)]
    (is (= [9 9 9 9 9] (vec places)))))

(deftest another-thing-is-noticed-without-being-told
  ;; the action before seems to have led there. Nothing says it is another thing
  (doseq [[which seed steps] [["distinct" 4 60] ["similar" 9 100]]]
    (testing which
      (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (merge (objects/cases which) (objects/cases "untold")) :epochs 2 :seed seed :steps steps))]
        (println " " which "untold" epochs ((:outline (objects/engines "models")) state))
        (is (<= 80 (first (peek epochs))) "things are known again")
        (is (= (count (:log state)) (reduce + (map (comp count :path) (concat (:past state) (:ended (first (:hypotheses state))) [(first (:hypotheses state))]))))
            "each step belongs to one visit")))))

(deftest actions-that-tell-most-need-fewer-steps
  (let [{:keys [random telling] :as asked} (objects/asking (assoc (objects/cases "similar") :seed 4 :tries 40))]
    (println " " "asking" asked)
    (is (< (:steps telling) (* 0.8 (:steps random))))
    (is (<= (max 90 (- (:right random) 3)) (:right telling)) "and it is not sure of the wrong thing instead")))

(deftest moves-that-go-another-way-are-made-up-for
  (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (objects/cases "slips") :epochs 2 :seed 4 :steps 100))]
    (println " " "slips" epochs ((:outline (objects/engines "models")) state))
    (is (<= 80 (first (peek epochs))) "things are known again")))

(deftest few-hypotheses-are-open-once-it-is-clear
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "distinct") :epochs 2 :seed 4 :steps 60))]
    (is (> 20 (count (:hypotheses state))))))

(deftest what-no-visit-connects-is-not-one-thing
  ;; the first swap is not noticed at first, and three things were on one map
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "untold") :epochs 3 :seed 5 :steps 60))]
    (is (= [9 9 9 9 9] (vec (:places ((:outline (objects/engines "models")) state)))))
    (doseq [[id model] (:models state) :when (some #(= id (:id %)) (:past state))]
      (is (= (:visits model) (count (filter #(= id (:id %)) (:past state)))) "each visit is counted once"))))

(deftest what-follows-what-is-learned
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (objects/cases "ordered") :epochs 4 :seed 5 :steps 60))
        likely ((ns-resolve 'holon.columns.models 'following) state) odds (sort > (map likely (keys (:models state))))]
    (println " " "odds of what comes next" odds)
    (is (< 0.75 (first odds)))))

(deftest the-grid-is-found-though-most-places-look-the-same
  ;; 3 looks for 9 places. No grid was found here at first
  (let [{:keys [epochs state]} (objects/run (objects/engines "models") (assoc (objects/cases "alike") :epochs 3 :seed 5 :steps 100))]
    (println " " "alike" epochs)
    (is (= [9 9 9 9 9] (vec (:places ((:outline (objects/engines "models")) state)))))
    (is (<= 80 (first (peek epochs))))))

(deftest a-place-keeps-its-look
  ;; two things that look alike were one, with places that showed now this, now that
  (let [{:keys [state]} (objects/run (objects/engines "models") (assoc (merge (objects/cases "turned") (objects/cases "similar")) :epochs 2 :seed 4 :steps 100))]
    (is (= 5 (count (:models state))))
    (is (every? #(= 1 (count %)) (mapcat (comp vals :places) (vals (:models state)))))))

(def ^:private walks {:right [0 1] :left [0 -1] :down [1 0] :up [-1 0]})

(defn- walked
  "The state after random steps at `thing`, {place sensation}, from `start`."
  [r state thing start steps learn?]
  (loop [i 0 at start state (models/observe state nil (thing start) learn?)]
    (if (= i steps)
      [state at]
      (let [a ([:right :left :down :up] (rng/next-int! r 4)) to (mapv + at (walks a)) to (if (thing to) to at)]
        (recur (inc i) to (models/observe state a (thing to) learn?))))))

(deftest what-is-alike-is-known-once
  (let [r (rng/make-rng 5) look #(vec (sort (rng/sample-indices r 150 10)))
        one (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look))
        other (assoc one [0 0] (look) [2 2] (look)) third (assoc one [0 0] (look))
        state (reduce (fn [state thing] (first (walked r state thing [1 1] 30 true))) models/nothing [one other other one other one one other one])
        {:keys [models]} state]
    (is (= 2 (count models)))
    (is (= 1 (count (set (map :frame (vals models))))) "they share a frame")
    (is (every? #(= 1 (count %)) (mapcat (comp vals :places) (vals models))) "and are not mixed up")
    (testing "a visit that is not learned leaves nothing behind"
      (let [known #(dissoc % :hypotheses :surprise) after (first (walked r state one [1 1] 20 false))]
        (is (= (known state) (known after)))
        (is (every? (fn [{:keys [id model path]}] (= (reduce + (mapcat vals (vals (:places model)))) (+ (count path) (reduce + 0 (mapcat vals (vals (get-in models [id :places])))))))
                    (filter #(models (:id %)) (:hypotheses (models/observe after nil (one [1 1]) false)))) "nor in what comes next")))
    (testing "a new thing is foretold where it was never seen"
      (let [step (fn [state a at] (models/observe state a (third at)))
            state (-> state (step nil [1 1]) (step :right [1 2]) (step :left [1 1]) (step :left [1 0]) (step :up [0 0]) (step :down [1 0]))]
        (is (= (one [2 0]) (models/expected state :down)) "as those that are like it have it")
        (is (= (third [0 0]) (models/expected state :up)) "but where it differs, as it was there")))))

(deftest what-agreed-is-trusted
  (let [r (rng/make-rng 5) look #(vec (sort (rng/sample-indices r 150 10)))
        one (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look))
        other (assoc one [0 0] (look) [2 2] (look))
        state (reduce (fn [state thing] (first (walked r state thing [1 1] 30 true))) models/nothing [one other other one other one one other one])
        {:keys [models]} state [_ {:keys [frame places]}] (first models)
        ;; not the places where the two differ
        same (sort (filter (fn [at] (= 1 (count (set (map #(set (keys (get-in % [:places at]))) (vals models)))))) (keys places)))
        sure (fn [n] (reduce + (vals (:shows ((#'models/agreeing state) {:id :other :model {:frame frame :places (select-keys places (take n same))}} (last same))))))]
    (is (= 2 (count models)))
    (is (= 7 (count same)))
    (is (< (sure 1) (sure 3) (sure 6) 1.0) "each place that is the same makes the next one likelier")))

(deftest a-way-that-is-shut-tells-of-another-thing
  (let [r (rng/make-rng 5) look #(vec (sort (rng/sample-indices r 150 10)))
        open (zipmap (for [x (range 3) y (range 3)] [x y]) (repeatedly look)) shut (dissoc open [2 2])
        {:keys [models]} (reduce (fn [state thing] (first (walked r state thing [1 1] 80 true))) models/nothing [open shut open shut open shut])]
    (is (= [8 9] (sort (map (comp count :places) (vals models)))) "though all it shows is known, once the way was tried often enough")
    (is (= 1 (count (set (map :frame (vals models))))) "they share a frame")))

(deftest frames-are-linked-place-by-place
  ;; a room of two dimensions, a table in it of one, a cup on that of three,
  ;; drawn turned, and a spoon in the cup with a single place
  (let [axes {:right [1.0 0.0 0.0] :left [-1.0 0.0 0.0] :up [0.0 1.0 0.0] :down [0.0 -1.0 0.0]}
        same (zipmap (keys axes) (keys axes)) turned {:right :up :up :left :left :down :down :right}
        visit (fn [id turn came & places] {:id id :turn turn :came came :path (mapv (fn [at] {:at at}) places)})
        room [2.0 1.0] table [4.0] cup [0.0 3.0 1.0] spoon [0.0]
        past [(visit :room same nil room) (visit :table same :right table) (visit :cup turned :up cup) (visit :spoon same :right spoon)]
        state {:moves axes :models {:room {:frame 0} :table {:frame 1} :cup {:frame 2} :spoon {:frame 3} :like-room {:frame 0}} :past past}
        links (:links (#'models/consistent state))
        to (fn [from action other] (#'models/arrives state links from action other))]
    (testing "the way there"
      (is (= [[same table] [turned cup] [same spoon]]
             [(to (past 0) :right :table) (to (past 1) :up :cup) (to (past 2) :right :spoon)])))
    (testing "and back from the spoon to the room, though it was never gone"
      (is (= [[turned cup] [same table] [same room]]
             [(to (past 3) :left :cup) (to (past 2) :down :table) (to (past 1) :left :room)])))
    (testing "a link holds for whatever is drawn in the frame, turned as the agent is"
      (is (= [same table] (to (visit :like-room same nil room) :right :table)))
      (is (= [turned table] (to (visit :room turned nil room) :down :table))))
    (testing "nothing is claimed where no link is"
      (is (nil? (to (past 0) :right :spoon)))
      (is (nil? (to (visit :room same nil [0.0 0.0]) :right :table))))))

(defn- seen-by
  "What the guesses say was seen at the places of what they take the agent to be
  at, and of all that ended before in the same account, each as [says seen]."
  [{:keys [models hypotheses]}]
  (for [h hypotheses
        pair (loop [[{:keys [id path model]} & more] (conj (:ended h []) h) known (update-vals models :places) says []]
               (if-not id
                 says
                 (let [seen (reduce (fn [places {:keys [at look]}] (update-in places [at look] (fnil inc 0))) (known id {}) path)]
                   (recur more (assoc known id seen) (conj says [(:places model) seen])))))]
    pair))

(deftest a-guess-keeps-what-ended-before-in-it
  ;; An action and the look that followed, "-" where the agent was put somewhere.
  ;; In the last step the models are drawn anew, while some guesses are at the
  ;; same thing for the second time
  (doseq [[why steps] {"what was new was known after all"
                       "-a 3b 0b 0b 3b 0b 0b 2b 2a 0a 2a 3b 2a 2a 0a 1c 2c 0a -a 2a 0a 2a 0a 3c 3a 1a 2a 2c -c 2c 3a 0c 0c 2a 1a 3a 2a 2c 1c"
                       "two frames were one"
                       "-d 2d 3b -d 3d -d 0d 2d 3b 0b 2d 0d 2d -b 2a 3b -b 1b -b 0d 0d -d 2b 3d 1b -d -d 3d 3d 1b 0d 2b -a 1a 3b 3b 2a 3b 3b 3b 3b -b 3d 0d 2b 3d 1b 1b -b 2a 2a 3a 3b 1b 1b 1b 2a 2a 0a 1a 0a 0a 1a -b 2a 3b 2a 0b 0b"}]
    (testing why
      (let [states (rest (reductions (fn [state [action look]] (models/observe state (when-not (= \- action) [action]) [look])) models/nothing (str/split steps #" ")))]
        (is (some (fn [{:keys [hypotheses]}] (some #(some #{(:id %)} (map :id (:ended %))) hypotheses)) states) "a guess came back to the same thing")
        (is (every? (fn [[says seen]] (= says seen)) (mapcat seen-by states)))))))
