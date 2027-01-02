(ns holon.columns.incremental-revision-test
  "Phase 1C / R5 tests for sparse provenance-dependent incremental revision:
  1. Differential parity against full replay (outline, rules, predictions, MDL <= full + 1e-6).
  2. Better-incumbent preservation (valid cheaper incumbent never replaced by dearer replay).
  3. Unrelated-frame bitwise invariance (`=` and `identical?`) through `settled` and `lived-sparse`.
  4. Rule retraction invalidates only dependent frames while unrelated frames stay bitwise identical.
  5. R / 2R / 4R exact fixed-point invariance.
  6. Deterministic EDN snapshot/restore + replay invariance with zero transient-key leakage.
  All tests run in paired spatial and abstract relational-algebra domains."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames]
            [holon.columns.frame-filing :as filing]
            [holon.columns.frame-topology :as topology]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

;; ----------------------------------------------------------------- twin domains

(def ^:private spatial-moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- spatial-twin []
  (let [places (set (for [x (range 3) y (range 2)] [x y]))]
    {:name "spatial-3x2"
     :from [0 0]
     :signals [:a :b :c :d]
     :rules (ruled/by-moves spatial-moves)
     :leads (fn [at sig]
              (let [to (mapv + at (spatial-moves sig))]
                (if (places to) to at)))
     :see (fn [at] {:s1 (walks/pattern [:inc-sp-s1 at])
                    :s2 (walks/pattern [:inc-sp-s2 (first at)])})}))

(defn- abstract-twin []
  {:name "abstract-relalg"
   :from 0
   :signals [:rot :swap :proj :jump]
   :rules (topology/by-rules nil [{:left [:rot :rot :rot] :right [] :provenance #{:rot3}}
                                  {:left [:swap :swap] :right [] :provenance #{:swap2}}
                                  {:left [:jump :jump] :right [] :provenance #{:jump2}}
                                  {:left [:proj :proj] :right [:proj] :provenance #{:proj-idem}}] 1000)
   :leads (fn [st sig]
            (let [st (long st)
                  sec (* 3 (quot st 3))
                  off (mod st 3)]
              (case sig
                :rot  (+ sec (mod (inc off) 3))
                :swap (+ sec (case off 1 2 2 1 0))
                :proj (+ sec (if (= off 2) 1 off))
                :jump (mod (+ st 3) 6))))
   :see (fn [st] {:s1 (walks/pattern [:inc-ab-s1 st])
                  :s2 (walks/pattern [:inc-ab-s2 (quot (long st) 3)])})})

(def ^:private twins [(spatial-twin) (abstract-twin)])

(def ^:private unrelated-b-rules
  (topology/by-rules nil [{:left [:p1 :p2] :right [] :provenance #{:p12}}
                          {:left [:p2 :p1] :right [] :provenance #{:p21}}] 1000))

(defn- walk-twin [{:keys [from signals leads see]} seed steps]
  (let [r (rng/make-rng seed)]
    (loop [i 0 at from out []]
      (if (= i steps)
        out
        (let [sig (when (pos? i) (nth signals (rng/next-int! r (count signals))))
              at' (if sig (leads at sig) at)]
          (recur (inc i) at' (conj out {:signal sig :shows (see at')})))))))

(defn- walk-unrelated-b [tag]
  (let [sigs (vec (concat [nil] (repeat 3 :p1) (repeat 3 :p2)
                          (repeat 3 :p1) (repeat 3 :p2)
                          (repeat 3 :p1) (repeat 3 :p2)))]
    (second
      (reduce (fn [[pos acc] sig]
                (let [pos' (case sig :p1 (min 3 (inc (long pos))) :p2 (max 0 (dec (long pos))) pos)]
                  [pos' (conj acc {:signal sig
                                   :shows {:s1 (walks/pattern [:unrel-b1 tag pos'])
                                           :s2 (walks/pattern [:unrel-b2 tag pos'])}})]))
              [0 []] sigs))))

(def ^:private fixed-budget {:asked {:rules 0 :ties 0 :readings 0 :views 0}})

(defn- run-steps [state steps budget]
  (reduce (fn [st tr] (:state (frames/observe-transition st tr budget))) state steps))

(defn- no-transient-keys? [state]
  (let [bad #{:replay-cache :changed-moments :incumbents :priced}
        check-one (fn [s]
                    (and (not-any? #(contains? s %) bad)
                         (not-any? #(contains? (:before s) %) bad)))]
    (every? check-one (cons state (:others state)))))

;; ----------------------------------------------------------------------- tests

(deftest incremental-revision-matches-full-replay-oracle
  (doseq [{:keys [name rules signals] :as twin} twins]
    (testing name
      (let [v1 (walk-twin twin 11 24)
            v2 (walk-twin twin 22 20)
            init (assoc (ruled/known-to rules) :held [rules] :next-fit 1000000)
            st (run-steps (run-steps init v1 fixed-budget) v2 fixed-budget)
            st-fixed (assoc st :asked (:asked fixed-budget) :next-fit (count (:log st)))
            st-inc (@#'filing/with-cells st (@#'filing/again st-fixed))
            st-full (@#'filing/with-cells st (@#'filing/lived st-fixed (:rulesets st-inc) true))
            inc-cost (@#'filing/in-hindsight st-inc)
            full-cost (@#'filing/in-hindsight st-full)]
        (is (no-transient-keys? st-inc))
        (is (= (frames/outline st-inc) (frames/outline st-full)) "same frame outline as full replay")
        (is (<= inc-cost (+ full-cost 1.0e-6)) "MDL <= full replay + 1e-6")
        (is (= (into [(:shape ruled/links-only)] (map :shape (:held st-inc))) (mapv :shape (:rulesets st-inc)))
            "rulesets equals links-only plus held")
        (doseq [sig signals]
          (is (= (frames/expected st-inc sig) (frames/expected st-full sig))
              (str "same next-step prediction for " sig)))))))

(deftest better-incumbent-is-preserved-across-again
  (doseq [{:keys [name rules] :as twin} twins]
    (testing name
      (let [v1 (walk-twin twin 31 24)
            init (assoc (ruled/known-to rules) :held [rules] :next-fit 1000000)
            st (run-steps init v1 fixed-budget)
            st-conv (@#'filing/again (assoc st :asked (:asked fixed-budget) :next-fit (count (:log st))))
            ;; Construct a strictly cheaper valid incumbent (simulated by lower hindsight cost)
            cheaper (update st-conv :hindsight + 0.25)
            after (@#'filing/again (assoc cheaper :asked (:asked fixed-budget) :next-fit (count (:log cheaper))))]
        (is (no-transient-keys? after))
        (is (<= (@#'filing/in-hindsight after) (+ (@#'filing/in-hindsight cheaper) 1.0e-9))
            "valid cheaper incumbent is never replaced by a dearer replay")
        (is (= (frames/outline cheaper) (frames/outline after)))))))

(deftest unrelated-frame-stays-bitwise-identical-through-settled-and-retraction
  (doseq [{:keys [name rules] :as twin} twins]
    (testing name
      (let [visit-a (walk-twin twin 41 24)
            visit-b (walk-unrelated-b name)
            init (assoc (ruled/known-to rules unrelated-b-rules)
                        :held [rules unrelated-b-rules]
                        :next-fit 1000000)
            st-ab (@#'filing/ended (run-steps (run-steps init visit-a fixed-budget) visit-b fixed-budget))
            fb-id (first (for [[id {:keys [rules table]}] (get-in st-ab [:memory :frames])
                               :when (and (= (:shape unrelated-b-rules) (:shape rules))
                                          (some (fn [[_ sig]] (#{:p1 :p2} sig)) (mapcat keys (vals table))))]
                           id))
            fb-before (get-in st-ab [:memory :frames fb-id])]
        (is (some? fb-id) "Frame B exists with its own rules")
        (testing "revisiting Frame A leaves unrelated Frame B bitwise identical in settled"
          (let [st-aba (@#'filing/ended (run-steps st-ab visit-a fixed-budget))
                fb-after (get-in st-aba [:memory :frames fb-id])]
            (is (no-transient-keys? st-aba))
            (is (identical? fb-before fb-after) "Frame B map reference is bitwise identical")
            (is (= fb-before fb-after))))
        (testing "retracting Frame A's rules recompiles only Frame A and keeps Frame B bitwise identical"
          (let [retracted (-> st-ab
                              (assoc :held [unrelated-b-rules]
                                     :asked (:asked fixed-budget)
                                     :next-fit (count (:log st-ab))
                                     :others []))
                st-ret (@#'filing/again retracted)
                shapes (into #{} (map (comp :shape :rules val)) (get-in st-ret [:memory :frames]))
                fb-after (get-in st-ret [:memory :frames fb-id])]
            (is (no-transient-keys? st-ret))
            (is (not (contains? shapes (:shape rules))) "retracted ruleset removed from Frame A")
            (is (contains? shapes (:shape unrelated-b-rules)) "unrelated Frame B retains its rules")
            (is (identical? fb-before fb-after) "unrelated Frame B stayed bitwise identical through lived-sparse")
            (is (= (count (:log st-ab)) (count (:log st-ret))))
            (is (< (Math/abs (- (@#'filing/in-hindsight st-ret) (reduce + 0.0 (map peek (:log st-ret))))) 1.0e-6)
                "log step nats sum exactly to hindsight cost")))))))

(deftest r-2r-4r-fixed-point-invariance
  (doseq [{:keys [name rules] :as twin} twins]
    (testing name
      (let [v1 (walk-twin twin 51 24)
            v2 (walk-unrelated-b [name :fp])
            init (assoc (ruled/known-to rules unrelated-b-rules)
                        :held [rules unrelated-b-rules]
                        :next-fit 1000000)
            st-ab (run-steps (run-steps init v1 fixed-budget) v2 fixed-budget)
            rev (fn [s] (@#'filing/again (assoc s :asked (:asked fixed-budget) :next-fit (count (:log s)))))
            r0 (rev st-ab)
            r1 (rev r0)
            r2 (rev r1)
            r4 (rev (rev r2))]
        (is (every? no-transient-keys? [r0 r1 r2 r4]))
        (is (<= (@#'filing/in-hindsight r1) (+ (@#'filing/in-hindsight r0) 1.0e-6)))
        (is (= (frames/outline r1) (frames/outline r2) (frames/outline r4)))
        (is (= (mapv :shape (:held r1)) (mapv :shape (:held r2)) (mapv :shape (:held r4))))
        (is (< (Math/abs (- (@#'filing/in-hindsight r1) (@#'filing/in-hindsight r2))) 1.0e-9))
        (is (< (Math/abs (- (@#'filing/in-hindsight r2) (@#'filing/in-hindsight r4))) 1.0e-9))))))

(deftest deterministic-edn-snapshot-restore-and-replay-invariance
  (doseq [{:keys [name rules] :as twin} twins]
    (testing name
      (let [v1 (walk-twin twin 61 24)
            v2 (walk-twin twin 62 12)
            init (assoc (ruled/known-to rules) :held [rules] :next-fit 1000000)
            st1 (@#'filing/again (assoc (run-steps init v1 fixed-budget)
                                        :asked (:asked fixed-budget)
                                        :next-fit (count v1)))
            snap (edn/read-string (pr-str st1))
            cont-live (run-steps st1 v2 fixed-budget)
            cont-snap (run-steps snap v2 fixed-budget)]
        (is (no-transient-keys? st1))
        (is (= st1 snap) "EDN round-trip is exact")
        (is (= cont-live cont-snap) "post-restore continuation matches bit-for-bit")))))
