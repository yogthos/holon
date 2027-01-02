(ns holon.columns.localized-signal-test
  "Phase 1 localized signal, provenance, and prequential calibration contract (#170, #179)
  in both spatial (rooms) and abstract (algebra) twins."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.column :as column]
            [holon.columns.frame-api :as frames]
            [holon.columns.frame-topology :as topology]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

(def ^:private worlds
  {"rooms" {:from [0 0]
            :places (for [x (range 3) y (range 3)] [x y])
            :signals [:a :b :c :d]
            :rules (ruled/by-moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})
            :leads (fn [at sig]
                     (let [to (mapv + at ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} sig))]
                       (if (every? #(< -1 % 3) to) to at)))}
   "algebra" {:from 1
              :places (range 9)
              :signals [:next :before :twice]
              :rules (topology/by-rules nil [{:left [:next :before] :right [] :provenance #{:nb}}
                                             {:left [:before :next] :right [] :provenance #{:bn}}] 1000)
              :leads (fn [n sig] (mod (case sig :next (inc n) :before (dec n) :twice (* 2 n)) 9))}})

(defn- look-at [at]
  {:s1 (walks/pattern [:s1 at])
   :s2 (walks/pattern [:s2 (mod (reduce + (walks/pattern at)) 5)])})

(defn- known-place [at weight reading]
  {:place (topology/cell->sdr [0 (if (int? at) at (hash at))])
   :weight weight
   :reading reading})

(defn- make-col [{:keys [signals]} & [senses]]
  (column/make {:senses (or senses {:s1 150 :s2 150}) :signals signals :seed 7}))

(defn- step-with-cal
  [{:keys [column cal]} signal from-map sensed opts]
  (let [col1 (if signal (column/expect column signal from-map) (column/begin column))
        [col2 told] (column/encode col1 sensed (select-keys opts [:learn?]))
        [cal2 report] (column/localized-candidates cal told (assoc opts :signal signal))]
    {:column col2 :cal cal2 :told told :report report}))

;; ------------------------------------- 1. :new vs :surprised separation & warm-up abstention

(deftest novelty-and-mismatch-stay-strictly-separate
  (doseq [[name {:keys [from signals leads] :as world}] worlds]
    (testing name
      (let [[sig1 sig2] signals
            to1 (leads from sig1)
            to2 (leads from sig2)
            col0 (make-col world)
            cal0 (column/make-calibrator {:min-samples 5 :window 50})
            ;; Start episode (no expectation) -> abstains, no candidates, no calibrator mutation
            s0 (step-with-cal {:column col0 :cal cal0} nil nil (look-at from) {:place-ref [0 0] :time-interval 0})
            ;; First time taking sig1 from `from` -> nothing foretold => :new (NOT :surprised)
            s1 (step-with-cal s0 sig1 (known-place from 1.0 0) (look-at to1) {:place-ref [0 1] :time-interval 1})
            c-new (:candidates (:report s1))]
        (is (= [] (:candidates (:report s0))))
        (is (= :no-expectation (:reason (:report s0))))
        (is (= cal0 (:cal s0)) "episode start does not mutate calibrator")
        (is (= 2 (count c-new)))
        (is (every? #(= :new (:kind %)) c-new) "unpredicted transition emits :new, never :surprised")
        (is (every? #(false? (:prediction-issued? %)) c-new))
        (is (every? #(true? (:open-uncertainty? %)) c-new))
        (is (every? #(nil? (:burst-rate %)) c-new) "absence of prediction is not a 1.0 failed burst")
        (is (every? #(true? (:abstain? %)) c-new) "abstains during warm-up")
        (is (= 0 (get-in (:cal s1) [:senses :s1 :history] 0)) ":new does not pollute :surprised error history")
        ;; Repeat (from, sig1) -> to1 for 6 learned quiet steps to warm up calibrator
        (let [warmed (reduce (fn [acc t]
                               (let [b (step-with-cal acc nil nil (look-at from) {:place-ref [0 0] :time-interval [t :b]})]
                                 (step-with-cal b sig1 (known-place from 1.0 0) (look-at to1) {:place-ref [0 1] :time-interval t})))
                             s1 (range 2 8))
              ;; Quiet expected step after warm-up -> zero candidates, calibrated quiet
              quiet-begin (step-with-cal warmed nil nil (look-at from) {:place-ref [0 0]})
              quiet (step-with-cal quiet-begin sig1 (known-place from 1.0 0) (look-at to1) {:place-ref [0 1] :time-interval 8})
              ;; Snapshot before branching into unexpected vs unseen-signal checks (single-owner TM handle!)
              snap-quiet (column/snapshot (:column quiet))
              ;; Now deliver an unexpected input ONLY on :s2 while :s1 stays expected!
              surp-begin (step-with-cal quiet nil nil (look-at from) {:place-ref [0 0]})
              surp (step-with-cal surp-begin sig1 (known-place from 1.0 0)
                                  (assoc (look-at to1) :s2 (walks/pattern [:unexpected name]))
                                  {:column-id :col-a :place-ref [0 1] :time-interval 9 :log-surprise {:s2 6.5} :model-version 9})
              [cand & more] (:candidates (:report surp))
              ;; Also check a brand-new signal `sig2` after warm-up -> still :new, NOT :surprised!
              new-begin (step-with-cal (assoc quiet :column (column/restored snap-quiet)) nil nil (look-at from) {:place-ref [0 0]})
              new-after (step-with-cal new-begin sig2 (known-place from 1.0 0) (look-at to2) {:place-ref [0 2] :time-interval 10})]
          (is (= [] (:candidates (:report quiet))) "learned repetition stays quiet")
          (is (nil? more) "localized: ONLY :s2 emits a candidate; :s1 is NOT broadcast-surprised")
          (is (= :s2 (:sense cand)))
          (is (= :surprised (:kind cand)))
          (is (true? (:prediction-issued? cand)))
          (is (false? (:open-uncertainty? cand)))
          (is (true? (:calibrated? cand)))
          (is (false? (:abstain? cand)))
          (is (< 0.7 (:burst-rate cand)))
          (is (< (:anomaly-p cand) 0.2))
          (is (> (:anomaly-score cand) 1.5))
          (is (= 1.0 (:precision cand)) "learned quiet stream has high reliability")
          (is (= 1.0 (:localization-weight cand)))
          (is (= 0 (:reading cand)))
          (is (= [0 1] (:place-ref cand)))
          (is (= 0 (:frame-ref cand)))
          (is (= 6.5 (:log-surprise cand)) "retains frames log-surprise as distinct field")
          (is (= :realized (:provenance cand)))
          (is (every? #(= :new (:kind %)) (:candidates (:report new-after))) "unseen signal after warm-up is still :new"))))))

;; ------------------------------------- 2. Permanently noisy stream does not trap

(deftest permanently-noisy-stream-stays-low-precision-and-high-pvalue
  (doseq [[name {:keys [from signals leads]}] worlds]
    (testing name
      (let [r (rng/make-rng 23)
            sig (first signals)
            to (leads from sig)
            col0 (column/make {:senses {:s1 150 :s2 2000} :signals signals :seed 7 :lasts 2})
            cal0 (column/make-calibrator {:min-samples 15 :window 40})
            ;; :s1 is predictable; :s2 is permanently random noise
            run-step (fn [acc t]
                       (let [b (step-with-cal acc nil nil (look-at from) {:place-ref [0 0]})
                             obs {:s1 (:s1 (look-at to))
                                  :s2 (vec (sort (rng/sample-indices r 2000 10)))}]
                         (step-with-cal b sig (known-place from 1.0 0) obs {:place-ref [0 1] :time-interval t})))
            after (reduce run-step {:column col0 :cal cal0} (range 25))
            cands (:candidates (:report after))
            s2-cand (first (filter #(= :s2 (:sense %)) cands))
            [_ s1-readout] (column/calibrate-sense (:cal after) :s1 0.0 {:learn? false})]
        (is (= [:s2] (mapv :sense cands)) "only noisy :s2 bursts; predictable :s1 stays quiet")
        (is (true? (:calibrated? s2-cand)))
        (is (= 1.0 (:precision s1-readout)) "predictable sense keeps 1.0 precision")
        (is (< (:precision s2-cand) 0.25) (str "permanently noisy sense has low precision: " (:precision s2-cand)))
        (is (> (:anomaly-p s2-cand) 0.3) "another burst on a noisy stream is not a tail anomaly")
        (is (< (:anomaly-score s2-cand) 1.2) "noisy stream cannot manufacture high anomaly score")))))

;; ------------------------------------- 3. Occlusion, episode reset, and non-realized isolation

(deftest occlusion-reset-and-non-realized-abstain-cleanly
  (doseq [[name {:keys [from signals leads] :as world}] worlds]
    (testing name
      (let [sig (first signals)
            to (leads from sig)
            col0 (make-col world)
            cal0 (column/make-calibrator {:min-samples 5 :window 40})
            warmed (reduce (fn [acc t]
                             (let [b (step-with-cal acc nil nil (look-at from) {:place-ref [0 0]})]
                               (step-with-cal b sig (known-place from 1.0 0) (look-at to) {:place-ref [0 1] :time-interval t})))
                           {:column col0 :cal cal0} (range 8))
            cal-before (:cal warmed)
            snap-warmed (column/snapshot (:column warmed))
            ;; 1. Partial occlusion: :s2 missing, :s1 unexpected -> ONLY :s1 emitted, :s2 calibrator untouched!
            occ-b (step-with-cal warmed nil nil (look-at from) {:place-ref [0 0]})
            occ (step-with-cal occ-b sig (known-place from 1.0 0) {:s1 (walks/pattern [:occ-new name])} {:place-ref [0 1] :time-interval 9})
            ;; 2. Full occlusion: {} -> no candidates, calibrator untouched
            dark-b (step-with-cal (assoc warmed :column (column/restored snap-warmed)) nil nil (look-at from) {:place-ref [0 0]})
            dark (step-with-cal dark-b sig (known-place from 1.0 0) {} {:place-ref [0 1] :time-interval 10})
            ;; 3. Non-realized provenance (:recalled / :imagined / :replay) -> emits [], calibrator untouched
            [cal-rec rep-rec] (column/localized-candidates cal-before (:told occ) {:provenance :recalled})
            [cal-rep rep-rep] (column/localized-candidates cal-before (:told occ) {:provenance :replay})
            ;; 4. Frozen :learn? false -> emits candidate but leaves calibrator untouched
            [cal-frz rep-frz] (column/localized-candidates cal-before (:told occ) {:learn? false})]
        (is (= [:s1] (mapv :sense (:candidates (:report occ)))) "occluded :s2 produces no phantom novelty")
        (is (= (get-in cal-before [:senses :s2]) (get-in (:cal occ) [:senses :s2])) "occluded :s2 calibrator untouched")
        (is (= [] (:candidates (:report dark))))
        (is (= cal-before (:cal dark)) "full occlusion mutates nothing")
        (is (= [] (:candidates rep-rec) (:candidates rep-rep)))
        (is (= :non-realized (:reason rep-rec) (:reason rep-rep)))
        (is (= cal-before cal-rec cal-rep) "recalled/replay provenance mutates nothing")
        (is (= 1 (count (:candidates rep-frz))))
        (is (= cal-before cal-frz) ":learn? false leaves calibrator untouched")))))

;; ------------------------------------- 4. Uncertain/wrong localization provenance & budget truncation

(deftest provenance-ambiguity-budget-truncation-and-snapshot-determinism
  (doseq [[name {:keys [from signals] :as world}] worlds]
    (testing name
      (let [sig (first signals)
            senses {:s1 150 :s2 150 :s3 150 :s4 150}
            look4 (fn [tag] (into {} (map (fn [k] [k (walks/pattern [tag k])])) (keys senses)))
            col0 (make-col world senses)
            cal0 (column/make-calibrator {:min-samples 4 :window 40})
            warmed (reduce (fn [acc t]
                             (let [b (step-with-cal acc nil nil (look4 :from) {:place-ref [0 0]})]
                               (step-with-cal b sig (known-place from 1.0 0) (look4 :to) {:place-ref [0 1] :time-interval t})))
                           {:column col0 :cal cal0} (range 6))
            ;; Snapshot before mutating `warmed`
            snap-col (column/snapshot (:column warmed))
            snap-cal (edn/read-string (pr-str (:cal warmed)))
            ;; Uncertain localization (weight 0.35, reading [1 :alt]) + all 4 senses surprised -> truncate to max-candidates 2
            b1 (step-with-cal warmed nil nil (look4 :from) {:place-ref [0 0]})
            unc (step-with-cal b1 sig (known-place from 0.35 [1 :alt]) (look4 :changed)
                               {:place-ref [0 1] :max-candidates 2 :time-interval 7})
            rep (:report unc)
            ;; Snapshot/restore determinism of column + calibrator
            b2 (step-with-cal {:column (column/restored snap-col) :cal snap-cal} nil nil (look4 :from) {:place-ref [0 0]})
            unc2 (step-with-cal b2 sig (known-place from 0.35 [1 :alt]) (look4 :changed)
                                {:place-ref [0 1] :max-candidates 2 :time-interval 7})]
        (is (= 2 (count (:candidates rep))))
        (is (= 2 (:dropped rep)) "truncation reports exact dropped count")
        (is (true? (:incomplete? rep)) "truncation flags :incomplete? true")
        (is (= 4 (:total-candidates rep)))
        (is (every? #(= 0.35 (:localization-weight %)) (:candidates rep)) "carries uncertain localization weight")
        (is (every? #(= [1 :alt] (:reading %)) (:candidates rep)) "carries reading provenance")
        (is (= rep (:report unc2)) "EDN snapshot/restore reproduces exact candidate report")
        (is (= (:cal unc) (:cal unc2)) "EDN snapshot/restore reproduces exact calibrator state")
        (is (= rep (edn/read-string (pr-str rep))) "candidate report is plain EDN")))))

;; ------------------------------------- 5. Zero feedback into canonical frames evidence

(deftest localized-calibration-leaves-frames-evidence-unchanged
  (doseq [[name {:keys [rules] :as world}] worlds]
    (testing name
      (let [walk (walks/wandered world 5 24)
            run (fn [with-cal?]
                  (let [col0 (make-col world)
                        cal0 (column/make-calibrator {:min-samples 5 :window 40})]
                    (reduce (fn [{:keys [col cal st]} [t [sig at]]]
                              (let [from (when sig (column/likeliest (frames/place-belief st)))
                                    col1 (if (and sig (:place from))
                                           (column/expect col sig (update from :place topology/cell->sdr))
                                           (column/begin col))
                                    [col2 told] (column/encode col1 (look-at at))
                                    [cal2 _] (if with-cal?
                                               (column/localized-candidates cal told {:place-ref (:place from) :time-interval t})
                                               [cal nil])
                                    {st2 :state} (frames/observe-transition st {:signal sig :shows (:shows told)} {:asked {:rules 0 :ties 0 :readings 0 :views 0}})]
                                {:col col2 :cal cal2 :st st2}))
                            {:col col0 :cal cal0 :st (ruled/known-to rules)}
                            (map-indexed vector walk))))
            without (run false)
            with (run true)]
        (is (= (:st without) (:st with)) "calibrator/candidates leave canonical frames state and evidence counts bitwise identical")))))
