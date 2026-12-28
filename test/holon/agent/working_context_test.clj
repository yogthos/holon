(ns holon.agent.working-context-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.efe :as efe]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.working-context :as wc]
            [holon.region.belief :as belief]))

(defn- entry [id state outcome cues]
  {:ep-id id :level 1 :state-id state :action-or-option :act
   :outcome outcome :cue-sdr cues :duration 4.0 :repeat-count 2
   :recall-count 0 :reward 1.0 :damage 0.0 :failure? false
   :salience 2.0 :end-tick 10
   :payload {:to-micro :next-state :to-basin :next-basin
             :portal-exit :exit-a :kind :option-terminated}})

(deftest overlay-rebuild-is-bounded-canonical-edn
  (let [entries (concat [(entry "a" :s {:reward/external 2} [0 2])
                         (entry "b" :s 1 [2 3])]
                        (for [i (range 35)]
                          (entry (str "extra-" i) (keyword (str "s" i)) 0 [4])))
        result (wc/rebuild-overlay entries {})
        overlays (:overlays result)]
    (is (= 32 (count (:entries result))))
    (is (= (set (keys overlays))
           #{:emissions :transitions :outcomes :portals :durations :risks}))
    (is (= {0 2.0 2 4.0 3 2.0}
           (get-in overlays [:emissions :s :cue-counts])))
    (is (= 4.0 (get-in overlays [:transitions [:s :act] :next-state])))
    (is (= 2.0 (get-in overlays [:outcomes [:s :act] {:reward/external 2}])))
    (is (= 2.0 (get-in overlays [:outcomes [:s :act] 1])))
    (is (= 4.0 (get-in overlays [:portals [:s :next-basin] :exit-a])))
    (is (= 2.0 (get-in overlays [:durations [:s :act] :mean]))
        "a repeated episode holds the sum of its durations")
    (is (= 8.0 (get-in overlays [:durations [:s :act] :total-duration])))
    (is (= 4.0 (get-in overlays [:risks [:s :act] :observations])))
    (is (vector? (:blend-log-weights result)))
    (is (every? number? (:blend-log-weights result)))
    (is (not (contains? result :store)))
    (is (not (contains? result :episodic-store)))
    (is (= result (wc/rebuild-overlay entries {})))))

(deftest eviction-rebuild-leaves-no-overlay-residue
  (let [warm (wc/rebuild-overlay [(entry "a" :s 1 [0])] {})
        empty-context (wc/rebuild-overlay [] {})]
    (is (seq (:outcomes (:overlays warm))))
    (is (= 32 (get-in empty-context [:counters :capacity])))
    (is (= 0 (get-in empty-context [:counters :entries])))
    (is (= {} (:overlays empty-context)))
    (is (= [] (:entries empty-context)))))


(deftest hydration-pools-normalized-distributions-without-double-counting
  (let [hot {:param-probs {:a 0.5 :b 0.5}
             :ep-probs {:a 0.5 :b 0.5} :n-hot 100.0}
        same (wc/hydrate-distribution hot)
        different (wc/hydrate-distribution
                   (assoc hot :ep-probs {:a 0.9 :b 0.1}))
        cold (wc/hydrate-distribution
              {:param-probs {:a 1.0} :ep-probs {:a 0.25 :b 0.75}
               :n-hot 0.0})]
    (is (= {:a 0.5 :b 0.5} same)
        "recalling the same hot event does not sharpen or duplicate evidence")
    (is (< 0.5 (:a different) 0.9))
    (is (= 1.0 (+ (:a different) (:b different))))
    (is (= 1.0 (+ (:a cold 0.0) (:b cold 0.0))))
    (is (= 0.25 (:a cold)))
    (is (= 0.75 (:b cold)))
    (is (= 1.0 (wc/context-weight 0.0 1.0)))))

(deftest prequential-pooling-uses-pre-update-scores-and-edn-weights
  (let [pool (wc/make-prequential-pool [0.0 0.0])
        experts [(double-array [0.5 0.5]) (double-array [0.9 0.1])]
        scored (wc/score-prequential pool experts 0)
        worse (wc/score-prequential scored experts 1)]
    (is (vector? (:mixture scored)))
    (is (vector? (:log-weights scored)))
    (is (> (second (:log-weights scored)) (first (:log-weights scored))))
    (is (< (second (:log-weights worse)) (second (:log-weights scored))))
    (is (= 0.0 (wc/context-gain (assoc-in scored [:expert-log-scores 1]
                                         (get-in scored [:expert-log-scores 0])))))
    (is (pos? (wc/context-gain scored)))))

(deftest parts-of-an-outcome-add-up-by-their-weights
  (let [need {:expert-probs [[0.25 0.5 0.25] [0.1 0.8 0.1]] :outcome 1 :weight 1.0}
        event {:expert-probs [[0.5 0.5] [0.9 0.1]] :outcome 1 :weight 2.0}
        rounded (fn [xs] (mapv #(/ (Math/round (* 1.0e9 (double %))) 1.0e9) xs))
        log #(Math/log (double %))
        param (+ (log 0.5) (* 2.0 (log 0.5)))
        context (+ (log 0.8) (* 2.0 (log 0.1)))
        scored (wc/score-parts {:log-weights [-0.5 -1.0]} [need event])]
    (is (= (rounded [param context]) (rounded (:expert-log-scores scored))))
    (is (neg? (wc/context-gain scored)) "the event outweighs the need")
    (is (= (rounded [(+ (- param context) 0.5)])
           (rounded [(apply - (:log-weights scored))]))
        "the weights take in exactly that")
    (is (= (rounded (:log-weights scored))
           (rounded (:log-weights (wc/score-parts {:log-weights [-0.5 -1.0]} [event need])))))
    (is (pos? (wc/context-gain (wc/score-parts {:log-weights [0.0 0.0]}
                                               [need (assoc event :weight 0.0)]))))
    (is (= (dissoc (wc/score-prequential {:log-weights [0.0 0.0]} (:expert-probs need) 1) :mixture)
           (wc/score-parts {:log-weights [0.0 0.0]} [need]))
        "one part alone is scored as before")
    (is (= {:log-weights [-0.5 -1.0] :expert-log-scores [0.0 0.0]}
           (wc/score-parts {:log-weights [-0.5 -1.0]} [])))))

(deftest stale-regime-context-is-rejected-before-hydration
  (is (false? (wc/context-eligible? {:regime-epoch 2} {:regime-epoch 1})))
  (is (true? (wc/context-eligible? {:regime-epoch 1} {:regime-epoch 1}))))


(deftest contextual-action-model-is-a-transient-pooled-view
  (let [base (belief/make-action-model
              {:actions 1 :states 2 :outcomes 2 :prior 1.0 :forget 1.0})
        base (assoc base
                    :transition-counts [5.0 5.0 0.0 0.0]
                    :outcome-counts [5.0 5.0 0.0 0.0])
        base (belief/with-prepared-cache base {:stale true})
        context {:overlays
                 {:transitions {[:s0 0] {:s1 10.0}}
                  :outcomes {[:s0 0] {1 10.0}}}}
        view (wc/contextual-action-model base [:s0 :s1] context)
        transition (vec (belief/transition-probs view 0 0))
        outcome (vec (belief/outcome-probs view 0 0))]
    (is (< 0.0 (first transition) 0.5))
    (is (> (second transition) 0.5))
    (is (= 1.0 (+ (first transition) (second transition))))
    (is (< 0.0 (first outcome) 0.5))
    (is (> (second outcome) 0.5))
    (is (= (vec (belief/transition-probs base 0 1))
           (vec (belief/transition-probs view 0 1)))
        "rows without episodic evidence retain their Dirichlet posterior")
    (is (not (contains? (:context-transition-probs view) [0 1])))
    (is (identical? base (wc/contextual-action-model
                          base [:s0 :s1] (assoc context :weight-scale 0.0)))
        "what is not trusted at all changes nothing")
    (is (nil? @(belief/prepared-cache-holder view)))
    (let [stripped (wc/strip-context-view view)]
      (is (= (vec (belief/transition-probs base 0 0))
             (vec (belief/transition-probs stripped 0 0))))
      (is (not (contains? stripped :context-transition-probs)))
      (is (not (contains? stripped :context-outcome-probs))))))


(deftest what-is-recalled-of-a-place-without-a-state-is-unknown-while-there-is-room
  ;; It has seen that the first action leads from `here` to the food `there`. It recalls that
  ;; the second one led to `lost` and `gone`, and that it got nothing. It has no state for them
  (doseq [[domain [here there lost gone]] {"rooms" [:kitchen :pantry :cellar :attic] "algebra" [6 3 12 24]}
          [unused some-of-it all-of-it] [[[:slot-2 :slot-3] [0.0 0.25 0.375 0.375] [0.0 0.0 0.5 0.5]]
                                         ;; Then it is shared out by what it knows itself. That is only a
                                         ;; stand-in, as the row does not tell any more that it is unknown
                                         [[] [0.375 0.625] [0.5 0.5]]]]
    (testing (str domain " with " (count unused) " states not used yet")
      (let [ids (into [here there] unused)
            saw (fn [model [state action next-state outcome]]
                  (belief/update-action-model model {:action action :state state :next-state next-state :outcome outcome}))
            known (reduce saw (belief/make-action-model {:actions 2 :states (count ids) :outcomes 2 :prior 0.5 :forget 1.0
                                                         :active-state-indices [0 1]})
                          (take 18 (cycle [[0 0 1 0] [1 0 1 1] [1 1 0 0]])))
            reminded #(wc/contextual-action-model known ids {:overlays {:transitions {[here 1] %} :outcomes {[here 1] {0 4.0}}}})
            only-lost (reminded {lost 4.0})
            in-doubt (wc/contextual-action-model known ids {:weight-scale 0.5 :overlays {:transitions {[here 0] {lost 2.0 there 1.0}}}})]
        (is (= some-of-it (belief/transition-probs (reminded {lost 2.0 gone 1.0 there 1.0}) 1 0)))
        (is (= all-of-it (belief/transition-probs only-lost 1 0)))
        (is (= 1.0 (/ (Math/round (* 1.0e9 (reduce + (belief/transition-probs in-doubt 0 0)))) 1.0e9)))
        (is (= 0 (:chosen (efe/select-action only-lost (merge efe-math/no-parameter-learning
                                                              {:state 0 :horizon 4 :preferences [0.0 2.0] :costs 1.0}))))
            "it goes to the food, and does not take it that nothing costs anything elsewhere")))))

(deftest what-came-of-an-action-is-recalled-as-a-whole-or-refused
  (doseq [[domain here] {"rooms" :kitchen "algebra" 6}]
    (testing domain
      (let [model (partial merge {:actions 1 :states 1 :prior 1.0 :forget 1.0})
            flat (belief/make-action-model (model {:outcomes 2}))
            factored (belief/make-action-model (model {:modalities [{:id :fed :K 3} {:id :seen :K 2}]}))
            reminded (fn [model outcomes]
                       (belief/outcome-probs
                        (wc/contextual-action-model model [here] {:weight-scale 0.5 :overlays {:outcomes {[here 0] outcomes}}})
                        0 0))
            sixth (/ 1.0 6.0)]
        (is (= [0.375 0.625] (reminded flat {0 1.0 1 3.0})))
        (is (= {:fed [sixth sixth (* 4 sixth)] :seen [0.625 0.375]}
               (reminded factored {{:fed 2 :seen 0} 3.0 {:fed 2 :seen 1} 1.0})))
        ;; the parts have names, so an episode of less or more of them is right about each
        (is (= {:fed [sixth sixth (* 4 sixth)] :seen [0.5 0.5]}
               (reminded factored {{:fed 2} 1.0 {:fed 2 :heard 7} 1.0})))
        (doseq [[model fits outcome] [[flat 0 2] [flat 0 -1] [flat 0 0.5] [flat 0 {:fed 1 :seen 0}]
                                      [factored {:fed 1 :seen 1} {:fed 3 :seen 0}]
                                      [factored {:fed 1 :seen 1} {:fed 1 :seen :much}]
                                      [factored {:fed 1 :seen 1} 1]]]
          (is (thrown-with-msg? Exception #"another outcome schema" (reminded model {fits 3.0 outcome 1.0}))
              (pr-str outcome)))))))

(deftest blend-weights-persist-and-scale-context-influence
  (let [entries [(entry "a" :s 1 [0])]
        rebuilt (wc/rebuild-overlay entries {:blend-log-weights [0.2 -0.7]})
        pooled (wc/hydrate-distribution
                {:param-probs {0 1.0 1 0.0} :ep-probs {0 0.0 1 1.0}
                 :n-hot 0.0 :weight-scale 0.0})]
    (is (= [0.2 -0.7] (:blend-log-weights rebuilt)))
    (is (= {0 1.0} pooled))
    (is (< (wc/blend-context-scale [0.0 -4.0]) 0.2))))

(deftest emission-overlay-counts-each-episode-once
  (let [result (wc/rebuild-overlay [(assoc (entry "a" :s 1 [0 2]) :repeat-count 1)] {})]
    (is (= 1.0 (double (get-in result [:overlays :emissions :s :observations]))))
    (is (= 1.0 (double (get-in result [:overlays :emissions :s :cue-counts 0]))))))
