(ns holon.bench.learning-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.frame-plan :as fp]
            [holon.arrays :as arrays]
            [holon.bench.learning :as learning]
            [holon.sensorimotor.runtime :as rt]))

(def ^:private make-world (var-get (resolve 'holon.bench.learning/make-world)))
(def ^:private env-spec (var-get (resolve 'holon.bench.learning/env-spec)))

(defn- play-policy [id seed episodes policy]
  (let [spec (env-spec (make-world id seed) seed 0)]
    (loop [env (:initial spec) left episodes wins 0]
      (if (zero? left)
        (/ wins episodes)
        (let [res ((:step spec) env {:action (policy (:state env))})
              over? (or (:terminal? res) (:truncated? res))]
          (recur (:env res) (if over? (dec left) left)
                 (if (and over? (:success? (:env res))) (inc wins) wins)))))))

(deftest every-world-can-be-solved
  (doseq [id (keys learning/worlds) seed (range 4)]
    (let [policies (case id
                     :cue [identity #(- 1 %)]
                     (:corridor :touched-corridor) [(constantly 0) (constantly 1)]
                     :things [:way #(- 1 (:way %))]
                     :both [#(bit-xor (:cue %) (:view %)) #(- 1 (bit-xor (:cue %) (:view %)))]
                     (:memory :feel :murky :touched-memory) [:cue #(- 1 (:cue %))])
          rates (map #(play-policy id seed 40 %) policies)]
      (is (= 1 (apply max rates)) (str id " has a perfect policy"))
      (is (> 1/2 (apply min rates)) (str id " punishes the opposite one")))))

(deftest the-agent-is-told-nothing-but-what-it-senses
  (doseq [id (keys learning/worlds)]
    (let [spec (env-spec (make-world id 3) 3 0)
          seen ((:observe spec) (:initial spec))
          res ((:step spec) (:initial spec) {:action 0})]
      (is (= #{:inputs :need-values} (set (keys seen))))
      (is (= {:action 0} (:transition res)) "no state IDs, no outcome labels"))))

(deftest the-memory-world-looks-the-same-at-the-choice
  (let [world (make-world :memory 1)]
    (is (= ((:picture world) {:cue 0 :at 2}) ((:picture world) {:cue 1 :at 2})))
    (is (not= ((:picture world) {:cue 0 :at 0}) ((:picture world) {:cue 1 :at 0})))))

(deftest learning-counts-only-when-it-beats-both-controls
  (let [rows (fn [t u r] (repeat 6 {:trained t :untrained u :random r}))]
    (is (:learns? (learning/summarize (rows 0.9 0.5 0.5))))
    (is (not (:learns? (learning/summarize (rows 0.9 0.9 0.5)))))
    (is (not (:learns? (learning/summarize (rows 0.5 0.4 0.5)))))))

(deftest a-run-is-reproducible
  (let [run #(learning/run {:seeds [2] :train 3 :test 3 :only [:memory]})]
    (is (= (run) (run)))))

(deftest remembering-the-first-picture-comes-from-the-sequence-memory
  (let [score (fn [predictions?]
                (:trained (learning/run-seed :memory 424 {:train 60 :test 20
                                                          :predictions? predictions?})))]
    (is (< 0.9 (score true)))
    (is (> 0.7 (score false)) "without predictions the choice is a guess")))

(deftest what-is-predicted-stands-in-for-what-is-seen-badly
  ;; half of the choices are right if spoiled views are taken as they are
  (is (< 0.85 (:trained (learning/run-seed :murky 571 {:train 240 :test 48})))))

(deftest the-agent-believes-it-is-where-it-is
  ;; also in a state it meets for the first time, which nothing known fits
  (doseq [id [:memory :corridor]]
    (let [world (#'learning/make-world id 520)
          start (rt/make-runtime (assoc (#'learning/agent-opts world 520 {})
                                        :env (#'learning/env-spec world 520 0)))
          beliefs (loop [r start i 0 known 0 out {:new [] :known []}]
                    (if (= i 100)
                      out
                      (let [r (rt/step r) inf (:inference r)
                            m (ffirst [(get-in inf [:learner :last-result :marginals])])
                            k (.indexOf (vec (first (:level-ids inf))) (get-in r [:grounding :current-id]))
                            states (count (get-in r [:grounding :registry :active]))]
                        (recur r (inc i) states
                               (if (and m (<= 0 k))
                                 (update out (if (< known states) :new :known) conj (nth m k))
                                 out)))))]
      (is (seq (:new beliefs)))
      (is (every? #(< 0.9 %) (:new beliefs)) (str id " " (:new beliefs)))
      (is (< 0.95 (/ (reduce + (:known beliefs)) (count (:known beliefs))))))))

(deftest the-agent-finds-out-which-sense-matters
  (testing "only touch does: pictures never seen make no difference"
    (let [{:keys [trained states]} (learning/run-seed :feel 710 {:train 48 :test 32})]
      (is (= 1.0 trained))
      (is (<= states 4))))
  (testing "both do: neither is dropped"
    (is (= 1.0 (:trained (learning/run-seed :both 710 {:train 60 :test 32}))))))

(deftest what-is-inside-a-tile-can-be-learned
  (let [score (fn [structure?]
                (let [{:keys [things]} (learning/run {:seeds [810 811 812 813] :train 120 :test 48
                                                      :only [:things] :structure? structure?})]
                  (println "things, structure" structure? things)
                  (:trained things)))]
    (is (< 0.7 (score true)))
    (is (> 0.62 (score false)) "mean and contrast do not tell the things apart")))

(deftest the-head-is-turned-to-find-a-sound
  (let [score (fn [known?]
                (let [{:keys [sounds]} (learning/run {:seeds [840 841 842 843] :train 120 :test 40
                                                      :only [:sounds] :turns-known? known?})]
                  (println "sounds, turns known" known? sounds)
                  (:trained sounds)))
        known (score true)]
    (is (< 0.85 known))
    (is (< (score false) (- known 0.15)) "it takes knowing how the head turned")))

(deftest a-sense-without-meaning-does-not-spoil-memory
  (is (= 1.0 (:trained (learning/run-seed :touched-memory 730 {:train 60 :test 32})))))

(defn- best-by-look
  "How often the food of the two rooms can be found by the look alone: with one
  action for each look, in the best of all ways to choose them. As a share of
  the places to start from, and of the first `tests` episodes that trained
  agents are scored on."
  [seed tests]
  (let [{:keys [start picture food move max-steps actions] :as world} (make-world :rooms seed)
        places (vec (keys picture))
        number (zipmap places (range))
        looks (distinct (map picture (remove #{food} places)))
        ;; a way is a number, and the action for each look is one of its digits
        unit (zipmap looks (iterate #(* actions %) 1))
        units (int-array (map #(unit (picture %) 1) places))
        after (int-array (for [at places a (range actions)] (number (:state (move at a)))))
        goal (number food)
        found? (fn [way from]
                 (loop [at from left max-steps]
                   (cond (= at goal) true
                         (zero? left) false
                         :else (recur (aget after (+ (* actions at) (rem (quot way (aget units at)) actions)))
                                      (dec left)))))
        best (fn [states]
               (let [from (map number states)]
                 (/ (apply max (for [way (range (reduce * (repeat (count looks) actions)))]
                                 (count (filter #(found? way %) from))))
                    (count from))))]
    {:starts (best (distinct (map start (range 1024))))
     :tests (best (map #(:state (:initial (env-spec world seed (+ 1000000 %)))) (range tests)))}))

(deftest a-map-of-the-world-leads-to-the-food
  ;; Most places look like others. These are the first two worlds from 36 on
  ;; where no way to go by the look alone finds the food from everywhere, so an
  ;; agent has to tell places apart that look the same. With a map it can. That
  ;; is not the only way: the sequence memory tells them apart by what came
  ;; before, and in world 38 the agent finds the food every time without a map.
  ;; So the one that only lacks the map is printed and not judged.
  (doseq [seed [37 38]]
    (let [run #(learning/run-seed :rooms seed (merge {:train 30 :test 16} %))
          by-look (best-by-look seed 16)
          {:keys [trained random]} (run {:frames? true})
          without-map (:trained (run {}))
          without-both (:trained (run {:predictions? false}))]
      (println "two rooms" seed "with a map" trained "without" without-map "without sequence memory too" without-both
               "random" random "best by the look alone" by-look)
      (is (> 1 (:starts by-look)) "the look alone is not enough in this world")
      (is (< (:tests by-look) trained))
      (is (<= 0.8 trained))
      (is (<= without-both (:tests by-look)))
      (is (<= without-both (- trained 0.4))))))

(deftest a-shut-door-is-opened-to-get-to-the-food
  ;; one of the actions opens the door between the rooms, from beside it. That
  ;; is of no use by itself: the food is some steps behind it
  (doseq [seed [41 44]]
    (let [{:keys [trained random]} (learning/run-seed :shut-door seed {:train 40 :test 16 :frames? true})]
      (println "shut door" seed "trained" trained "random" random)
      (is (<= 0.8 trained))
      (is (< random 0.1)))))

(def ^:private trained-in-two-doors
  (delay (let [world (make-world :two-doors 203)
               opts (assoc ((var-get (resolve 'holon.bench.learning/agent-opts)) world 203 {:frames? true})
                           :env (env-spec world 203 0))]
           (first ((var-get (resolve 'holon.bench.learning/play)) (rt/make-runtime opts) 40)))))

(deftest a-shut-door-is-gone-round
  ;; trained with two doors open. Then one is shut, and the agent learns
  ;; nothing for good any more: it has to notice, and change its plan at once.
  (let [make (get learning/seeded-worlds :two-doors)
        score (fn [world] (let [wins ((var-get (resolve 'holon.bench.learning/score-on))
                                      @trained-in-two-doors (env-spec world 203 1000000) 12)]
                            (/ (count (filter true? wins)) 12.0)))
        scores [(score (make 203)) (score (make 203 :shut [0])) (score (make 203 :shut [2])) (score (make 203 :shut [0 2]))]]
    (println "two doors: open, first shut, second shut, both shut" scores)
    (is (every? #(<= 0.8 %) (take 3 scores)))
    (is (= 0.0 (last scores)) "the doors really are shut")))

(defn- by-content
  "The same with arrays as vectors, so that two of them can be compared."
  [x]
  (cond (or (arrays/primitive-array? x) (arrays/object-array? x)) (mapv by-content x)
        (map? x) (into {} (map (fn [[k v]] [(by-content k) (by-content v)])) x)
        (set? x) (into #{} (map by-content) x)
        (sequential? x) (mapv by-content x)
        :else x))

(deftest what-is-imagined-changes-nothing
  (let [agent (rt/restore (rt/snapshot @trained-in-two-doors))
        state #(by-content (rt/snapshot agent))
        before (state)
        {:keys [frame-tracker frame-outcomes]} agent
        model (or (get-in agent [:regions :action-model]) (get-in agent [:beliefs :action-model]))
        actions (vec (sort (distinct (keep first (:log frame-tracker)))))
        opts (merge {:preferences (into {} (for [{:keys [id K]} (:modalities model)]
                                             [id (vec (repeat K (Math/log (/ 1.0 K))))]))}
                    efe-math/no-parameter-learning)
        dreams (mapv (fn [offset]
                       (mapv #(rt/map-expected agent %)
                             (take 10 (drop offset (cycle actions)))))
                     (range 100))]
    (is (= 1000 (reduce + (map count dreams))))
    (is (some some? (apply concat dreams)))
    (is (seq (:actions (fp/outlook frame-outcomes (rt/map-chart agent) model opts (zipmap actions (range))))))
    (is (= before (state)))
    (is (not= before (by-content (rt/snapshot (rt/step (rt/restore (rt/snapshot agent)))))) "a real step does")
    (testing "and it goes on as if nothing had been"
      (let [on (fn [r] (map (comp first :prev-action) (take 30 (iterate rt/step r))))]
        (is (= (on (rt/restore (rt/snapshot @trained-in-two-doors))) (on agent)))))))

(deftest a-sign-is-read-if-it-matters
  ;; Two rooms that look the same but for a sign, one step off the way.
  ;; It is not read in every world yet: with seeds 66, 67, 68 and 70 it is not.
  (doseq [[same? wanted] [[false 12] [true 0]]]
    (let [seed 65 world ((get learning/seeded-worlds :signpost) seed :same? same?)
          private #(var-get (resolve (symbol "holon.bench.learning" %)))
          opts (assoc ((private "agent-opts") world seed {:frames? true}) :env (env-spec world seed 0))
          agent ((private "moved-to") (first ((private "play") (rt/make-runtime opts) 60)) (env-spec world seed 1000000))
          runs (loop [r agent path [] runs []]
                 (if (= 12 (count runs))
                   runs
                   (let [path (conj path (second (:state (:env r)))) r (rt/step r)]
                     (if (rt/episode-end? r)
                       (recur r [] (conj runs [(boolean (:success? (:env r))) (second path)]))
                       (recur r path runs)))))]
      (println "sign" (if same? "of no use" "matters") "food found" (count (filter first runs)) "read first" (count (filter #(= [0 -1] (second %)) runs)))
      (is (= 12 (count (filter first runs))))
      (is (= wanted (count (filter #(= [0 -1] (second %)) runs)))))))
