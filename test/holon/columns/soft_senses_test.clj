(ns holon.columns.soft-senses-test
  "Phase 1B (#182.5) controls: correlated bad looks, copied/shuffled agent senses (x2/x5/x20),
  two-of-three sense groups, soft noisy-look likelihoods, and exact sum-to-one with missing senses
  in both spatial (rooms) and abstract (algebra) worlds."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.columns.senses :as senses]
            [holon.columns.structure-test :as structure-test]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

(def ^:private strange @#'structure-test/strange)

(def ^:private twin-worlds
  {"rooms" {:from [0 0]
            :signals [:a :b :c :d]
            :moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]}
            :leads (fn [[x y] sig]
                     (let [[nx ny] (mapv + [x y] ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} sig))]
                       (if (and (<= 0 nx 2) (<= 0 ny 1)) [nx ny] [x y])))}
   "algebra" {:from 0
              :signals [:on :back :jump]
              :moves {:on [1] :back [-1]}
              :leads (fn [n sig]
                       (case sig
                         :on (mod (inc n) 6)
                         :back (mod (dec n) 6)
                         :jump (mod (+ n 3) 6)))}})

(defn- ring-worlds []
  {"rooms" {:from 0 :signals [:on :back] :moves {:on [1] :back [-1]}
            :leads (fn [at sig] (mod (+ at (if (= :on sig) 1 3)) 4))}
   "algebra" {:from 0 :signals [:next :prev] :moves {:next [1] :prev [-1]}
              :leads (fn [at sig] (mod (+ at (if (= :next sig) 1 3)) 4))}})

(defn- weight-at [state pref]
  (let [target (frames/place-ref state pref)]
    (reduce + 0.0 (for [{:keys [place weight]} (frames/place-belief state) :when (= place target)] weight))))

(defn- where-asked
  "Weight at `pref` conditioned on asked views (excluding `never-asked` open view mass when `:views 0`)."
  [state pref]
  (let [open (reduce + 0.0 (map :weight (remove :own (frames/explanations state))))]
    (/ (weight-at state pref) (- 1.0 (double open)))))

(defn- noisy [r pat k]
  (let [gone (set (rng/sample-indices r (count pat) k))]
    (loop [out (set (keep-indexed #(when-not (gone %1) %2) pat))]
      (if (= (count pat) (count out)) (vec (sort out)) (recur (conj out (rng/next-int! r 150)))))))

;; ---------------------------------------------------------- 1. Correlated bad looks

(deftest correlated-bad-looks-learn-and-sum-to-one
  (testing "exact sum-to-one across all failure subsets and look outcomes, correlated vs independent"
    (let [state {:senses {:a {:looks {0 {} 1 {} 2 {}}}
                          :b {:looks {0 {} 1 {} 2 {}}}
                          :c {:looks {0 {} 1 {} 2 {}}}}}
          ;; :a and :b fail together at steps 2, 5, 8, 11 while :c never fails
          usual-cor (reduce (fn [u fail-ab?]
                              (second (senses/believed-of state u {:a 0 :b 0 :c 0} (if fail-ab? #{:a :b} #{}))))
                            {} [false false true false false true false false true false false true])
          ;; independent control: :a fails at 2, 6, 10; :b fails at 4, 8, 12 (never together)
          usual-ind (reduce (fn [u w]
                              (second (senses/believed-of state u {:a 0 :b 0 :c 0} w)))
                            {} [#{} #{} #{:a} #{} #{:b} #{} #{:a} #{} #{:b} #{} #{:a} #{} #{:b}])
          all-subsets [#{} #{:a} #{:b} #{:c} #{:a :b} #{:a :c} #{:b :c} #{:a :b :c}]
          sum-over (fn [usual]
                     (reduce + 0.0
                             (for [w all-subsets
                                   la (if (w :a) [0 1 2 99] [0])
                                   lb (if (w :b) [0 1 2 99] [0])
                                   lc (if (w :c) [0 1 2 99] [0])]
                               (Math/exp (- (double (first (senses/believed-of state usual {:a la :b lb :c lc} w))))))))
          [c-ab-cor] (senses/believed-of state usual-cor {:a 0 :b 0 :c 0} #{:a :b})
          [c-a-cor]  (senses/believed-of state usual-cor {:a 0 :b 0 :c 0} #{:a})
          [c-ac-cor] (senses/believed-of state usual-cor {:a 0 :b 0 :c 0} #{:a :c})
          [c-ab-ind] (senses/believed-of state usual-ind {:a 0 :b 0 :c 0} #{:a :b})
          mbw (senses/may-be-wrong state usual-cor {:a 0 :b 0 :c 0} 12.0)]
      (is (< (Math/abs (- 1.0 (sum-over usual-cor))) 1.0e-12) "correlated model sums to 1.0 exactly")
      (is (< (Math/abs (- 1.0 (sum-over usual-ind))) 1.0e-12) "independent model sums to 1.0 exactly")
      (is (< c-ab-cor c-a-cor) "correlated double failure is cheaper than single unexpected failure")
      (is (< (+ c-ab-cor 4.0) c-ac-cor) "uncorrelated third sense stays expensive")
      (is (< (+ c-ab-cor 2.0) c-ab-ind) "independent control does not falsely correlate")
      (is (= #{:a :b} (second (first mbw))) "may-be-wrong ranks correlated pair first")))
  (testing "branch-and-bound scales cleanly to 20 senses"
    (let [s20 (into {} (for [i (range 20)] [(keyword (str "s" i)) {:looks {0 {} 1 {}}}]))
          t20 (into {} (for [i (range 20)] [(keyword (str "s" i)) 0]))
          t0 (System/currentTimeMillis)
          res (senses/may-be-wrong {:senses s20} {} t20 10.0)
          dt (- (System/currentTimeMillis) t0)]
      (is (seq res))
      (is (< dt 1000) (str "20-sense may-be-wrong took " dt "ms"))))
  (testing "rooms and algebra end-to-end joint bad looks"
    (doseq [[name {:keys [from signals moves leads]}] (ring-worlds)]
      (testing name
        (let [[on back] signals
              base (assoc (ruled/known-to (ruled/by-moves moves)) :next-fit 1000)
              sensed-of (fn [at bad?]
                          (if bad?
                            {:s1 (walks/pattern [:bad :s1]) :s2 (walks/pattern [:bad :s2])}
                            {:s1 (walks/pattern [:s1 at]) :s2 (walks/pattern [:s2 at])}))
              ;; Learn the 4-place world cleanly first
              [st0 at0] (reduce (fn [[st at] i]
                                  (let [sig (when (pos? i) (if (zero? (mod i 5)) back on))
                                        to (if sig (leads at sig) from)]
                                    [(:state (frames/observe-transition st {:signal sig :shows (sensed-of to false)} {:asked {:rules 0 :ties 0 :readings 0 :views 0}})) to]))
                                [base from] (range 24))
              ;; Expose 4 joint bad looks on (:s1, :s2)
              [st-cor _ nats-list]
              (reduce (fn [[st at ns] i]
                        (let [to (leads at on)
                              bad? (zero? (mod i 4))
                              {:keys [state log-likelihood]} (frames/observe-transition st {:signal on :shows (sensed-of to bad?)} {:asked {:rules 0 :ties 0 :readings 0 :views 0}})]
                          [state to (if bad? (conj ns (- (double log-likelihood))) ns)]))
                      [st0 at0 []] (range 1 17))]
          (is (= [] (strange st-cor)))
          (is (< (peek nats-list) (first nats-list))
              (str "repeated joint bad looks become less surprising: " nats-list)))))))

;; ------------------------------------------------- 2. Copied & shuffled agent senses (x2, x5, x20)

(deftest copied-agent-senses-x2-x5-x20-and-shuffled-control
  (doseq [[name {:keys [from signals moves leads]}] (ring-worlds)]
    (testing name
      (let [[on back] signals
            toggle :flip
            all-moves (assoc moves toggle [0])
            step-world (fn [[at mode] sig]
                         (if (= sig toggle)
                           [at (- 1 mode)]
                           [(leads at sig) mode]))
            walk-sigs (vec (take 28 (cycle [on toggle on on back toggle on])))
            traj (vec (reductions step-world [from 0] walk-sigs))
            ;; Fix view directly to known agent senses so we test pure factored agent-sense math up to x20 cleanly
            run-with (fn [k shuffled?]
                       (let [r (rng/make-rng 99)
                             agent-keys (mapv #(keyword (str "m" %)) (range k))
                             own-set (set agent-keys)
                             init (-> (ruled/known-to (ruled/by-moves all-moves))
                                      (assoc :next-fit 1000 :its-own own-set
                                             :hints (into {:look 0.1} (map (fn [s] [s 0.9])) agent-keys)
                                             :asked {:rules 0 :ties 0 :readings 0 :views 0}
                                             :ways 0))
                             [st nats]
                             (reduce (fn [[st nats] [_ [sig [at mode]]]]
                                       (let [ag (into {} (map-indexed
                                                           (fn [j s]
                                                             (let [v (if (and shuffled? (pos? j)) (rng/next-int! r 2) mode)]
                                                               [s (walks/pattern [:ag s v])]))
                                                           agent-keys))
                                             {:keys [state log-likelihood]}
                                             (frames/observe-transition st {:signal sig :shows {:look (walks/pattern [:pl at])} :agent ag}
                                                                        {:guesses 16 :ways 0 :asked {:rules 0 :ties 0 :readings 0 :views 0}})]
                                         [state (- (double nats) (double log-likelihood))]))
                                     [init 0.0]
                                     (map-indexed vector (map vector (cons nil walk-sigs) traj)))]
                         {:state st :nats nats :outline (frames/outline st)
                          :where (where-asked st (frames/place-ref st (dec (count traj))))}))
            single (run-with 1 false)
            x2 (run-with 2 false)
            x5 (run-with 5 false)
            x20 (run-with 20 false)
            shuf5 (run-with 5 true)]
        (is (= (:outline single) (:outline x2) (:outline x5) (:outline x20) (:outline shuf5)) "copies and shuffled copies invent no places")
        ;; After learning goes-by, each extra copy costs only its prior/table (~few nats), NOT linear entropy per step
        (is (< (- (:nats x2) (:nats single)) 20.0) (str "x2 overhead: " (- (:nats x2) (:nats single))))
        (is (< (- (:nats x5) (:nats single)) 60.0) (str "x5 overhead: " (- (:nats x5) (:nats single))))
        (is (< (- (:nats x20) (:nats single)) 240.0) (str "x20 overhead: " (- (:nats x20) (:nats single))))
        ;; Shuffled copies cost strictly MORE than real copies (zero fake gain)
        (is (< (:nats x5) (:nats shuf5)) "shuffled copies give no gain over real copies")
        (is (< (Math/abs (- (:where single) (:where x5))) 0.05) "x5 copies are as sure as single")
        (is (< (Math/abs (- (:where single) (:where x20))) 0.05) "x20 copies are as sure as single")))))

;; ------------------------------------------------------- 3. Two of three senses together

(deftest two-of-three-place-senses-together
  (doseq [[name {:keys [from signals moves leads]}] twin-worlds]
    (testing name
      (let [r (rng/make-rng 17)
            walk-sigs (vec (repeatedly 36 #(nth signals (rng/next-int! r (count signals)))))
            traj (vec (reductions leads from walk-sigs))
            ;; Sense :s1 tells parity/group-A, :s2 is an exact copy of :s1, :s3 tells a distinct feature
            s1-val (fn [at] (if (vector? at) (first at) (mod at 2)))
            s3-val (fn [at] (if (vector? at) (second at) (quot at 2)))
            run-senses (fn [with-copy?]
                         (reduce (fn [[st nats] [sig at]]
                                   (let [shows (cond-> {:s1 (walks/pattern [:s1 (s1-val at)])
                                                        :s3 (walks/pattern [:s3 (s3-val at)])}
                                                 with-copy? (assoc :s2 (walks/pattern [:s2 (s1-val at)])))
                                         {:keys [state log-likelihood]}
                                         (frames/observe-transition st {:signal sig :shows shows}
                                                                    {:guesses 16 :ways 0 :asked {:rules 0 :ties 0 :readings 0 :views 0}})]
                                     [state (- (double nats) (double log-likelihood))]))
                                 [(assoc (ruled/known-to (ruled/by-moves moves)) :next-fit 1000) 0.0]
                                 (map vector (cons nil walk-sigs) traj)))
            [st-two nats-two] (run-senses false)
            [st-three nats-three] (run-senses true)]
        (is (= [] (strange st-three)))
        (is (= (frames/outline st-two) (frames/outline st-three)))
        (is (< (- nats-three nats-two) 25.0) "copy :s2 pays only once while :s3 stays informative")
        ;; Verify exact sum-to-one with :s2 missing on next step
        (let [all-s1 (conj (vec (distinct (map #(walks/pattern [:s1 (s1-val %)]) traj))) (walks/pattern [:s1 :never]))
              all-s3 (conj (vec (distinct (map #(walks/pattern [:s3 (s3-val %)]) traj))) (walks/pattern [:s3 :never]))
              tot (reduce + 0.0
                          (for [p1 all-s1 p3 all-s3]
                            (Math/exp (double (:log-likelihood
                                                (frames/observe-transition st-three {:signal (first signals) :shows {:s1 p1 :s3 p3}}
                                                                           {:guesses 16 :ways 0 :asked {:rules 0 :ties 0 :readings 0 :views 0}}))))))]
          (is (<= 0.98 tot 1.002) (str "sum-to-one with copy missing: " tot)))))))

;; ------------------------------------------------- 4. Soft likelihoods & noisy-look aliasing

(deftest soft-likelihoods-preserve-alternatives-and-beat-hard-commitment
  (doseq [[name {:keys [from signals moves leads]}] (ring-worlds)]
    (testing name
      (let [[on back] signals
            r (rng/make-rng 7)
            ;; Overlapping patterns for places 0 and 1, disjoint for 2 and 3
            pats {0 (vec (range 0 10))
                  1 (vec (range 5 15))
                  2 (vec (range 20 30))
                  3 (vec (range 40 50))}
            rules (ruled/by-moves moves)
            [st0 _] (reduce (fn [[st at] i]
                              (let [sig (when (pos? i) (if (zero? (mod i 7)) back on))
                                    to (if sig (leads at sig) from)
                                    obs (noisy r (pats to) 1)]
                                [(:state (frames/observe-transition st {:signal sig :shows {:look obs}} {})) to]))
                            [(assoc (ruled/known-to rules) :next-fit 1000) from]
                            (range 40))
            ;; Ambiguous sensation halfway between place 0 and place 1 (slightly biased to 1)
            ambig [2 3 4 5 6 7 8 9 10 11 12]
            run-visit (fn [st]
                        (let [r1 (frames/observe-transition st {:signal nil :shows {:look ambig}} {})
                              r2 (frames/observe-transition (:state r1) {:signal on :shows {:look (pats 1)}} {})
                              r3 (frames/observe-transition (:state r2) {:signal on :shows {:look (pats 2)}} {})]
                          [r1 r2 r3]))
            [s1 s2 s3] (run-visit st0)
            [h1 h2 h3] (with-redefs [looks/learn-soft (fn [k s _] (let [[k' id] (looks/learn k s)] [k' id nil]))]
                         (run-visit st0))
            soft-ll (+ (:log-likelihood s1) (:log-likelihood s2) (:log-likelihood s3))
            hard-ll (+ (:log-likelihood h1) (:log-likelihood h2) (:log-likelihood h3))
            p2-ref (frames/place-ref st0 2)
            st1 (:state s1)
            st3 (:state s3)
            ;; EDN snapshot/restore determinism
            rt1 (edn/read-string (pr-str st1))
            rt3 (:state (frames/observe-transition (:state (frames/observe-transition rt1 {:signal on :shows {:look (pats 1)}} {})) {:signal on :shows {:look (pats 2)}} {}))]
        (is (seq (get (:soft st1) (dec (count (:log st1))))) "ambiguous sensation retains soft candidates")
        (is (some :as (:guesses st1)) "alternative guesses carry :as provenance")
        (is (< (+ hard-ll 1.0) soft-ll) (str "soft beats hard commitment: " soft-ll " vs " hard-ll))
        (is (< 0.95 (weight-at st3 p2-ref)) "recovers true place after unambiguous continuation")
        (is (= (frames/outline st3) (frames/outline (:state h3))) "invents no extra places")
        (is (= [] (strange st1)))
        (is (= [] (strange st3)))
        (is (= st3 rt3) "deterministic EDN snapshot/restore")))))

(deftest clean-single-sense-walks-stay-unambiguous-and-bit-for-bit-identical
  (doseq [[name {:keys [from signals moves leads]}] (ring-worlds)]
    (testing name
      (let [[on back] signals
            step-seq (map vector (cons nil (take 20 (cycle [on on back on])))
                          (reductions leads from (take 20 (cycle [on on back on]))))
            run (fn []
                  (reduce (fn [st [sig at]]
                            (:state (frames/observe-transition st {:signal sig :shows {:look (walks/pattern [:clean at])}} {})))
                          (assoc (ruled/known-to (ruled/by-moves moves)) :next-fit 1000)
                          step-seq))
            st-soft (run)
            st-hard (with-redefs [looks/learn-soft (fn [k s _] (let [[k' id] (looks/learn k s)] [k' id nil]))] (run))]
        (is (nil? (:soft st-soft)))
        (is (not-any? :as (:guesses st-soft)))
        (is (= st-hard st-soft) "clean single-sense walks are bit-for-bit identical")))))
