(ns holon.lattice.model-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.hawkes :as hawkes]
            [holon.lattice.ledger :as ledger]
            [holon.lattice.model :as lat]
            [augur.math :as m]))

(defn- cfg [overrides]
  (merge {:channels 1
          :decays [0.5 0.93]
          :forget 0.98
          :level-discount 0.95
          :prior-weight 0.02
          :share {:mu 0.5
                  :self-same 0.1 :self-cross 0.01
                  :parent-same 0.2 :parent-cross 0.002
                  :neighbor-same 0.4 :neighbor-cross 0.001}
          :scale-split [0.85 0.15]
          :max-branching 0.95
          :alpha-l1 1.0
          :prior-normalize :kind
          :disp-update :adaptive-rate
          :disp-rate 0.2
          :forecast-mode :per-channel
          :cusum-enabled false}
         overrides))

(defn- run-online
  "Feed `bins` online; before each bin issue a ledger forecast of P(count>0)
  for [node channel] and resolve it after seeing the bin. Also tracks a
  simple expanding-mean climatology baseline. Returns per-bin Briers."
  [model bins node channel]
  (loop [t 0 m model
         led (ledger/make-ledger)
         clim-briers []
         model-briers []
         mean-rate 0.0
         n-seen 0]
    (if (< t (count bins))
      (let [bin (bins t)
            rates (lat/predict-rates m)
            ^doubles r (get rates node)
            rate (Math/max 0.0 (aget r (long channel)))
            p-model (- 1.0 (Math/exp (- rate)))
            p-clim (if (pos? n-seen)
                     (- 1.0 (Math/exp (- (/ mean-rate (double n-seen)))))
                     0.5)
            [led id] (ledger/issue! led {:prob p-model :node node :channel channel :t t})
            y (aget ^doubles (get bin node) (long channel))
            outcome (if (pos? y) 1 0)
            led (ledger/resolve! led id outcome)
            m (lat/observe! m t bin)]
        (recur (inc t) m led
               (conj clim-briers (* (- p-clim outcome) (- p-clim outcome)))
               (conj model-briers (* (- p-model outcome) (- p-model outcome)))
               (+ mean-rate y) (inc n-seen)))
      {:model m :ledger led :clim-brier clim-briers :model-brier model-briers})))

(defn- mean-brier [xs a b]
  (/ (reduce + (subvec (vec xs) a b)) (- b a)))

(deftest level-decays-preserve-longer-coarse-histories
  (is (= [0.5 0.93] (lat/decays-for-level {} 0)))
  (is (= [0.7 0.97] (lat/decays-for-level {} 1)))
  (is (= [0.85 0.99] (lat/decays-for-level {} 2)))
  (is (= [0.85 0.99] (lat/decays-for-level {} 4)))
  (is (= [0.4 0.8] (lat/decays-for-level {:decays [0.4 0.8]} 2))
      "an explicit flat decay configuration keeps legacy behavior")
  (is (= [0.6 0.95]
         (lat/decays-for-level {:level-decays {2 [0.6 0.95]}} 3)))
  (let [observation (fn [t] {"n" (double-array [1.0])})
        retain (fn [level]
                 (let [decays (lat/decays-for-level {} level)
                       model (lat/create {:nodes [{:id "n" :level level}]}
                                         (cfg {:decays decays}))
                       model (lat/observe! model 0 (observation 0))
                       model (reduce (fn [m t]
                                       (lat/observe! m t {"n" (double-array [0.0])}))
                                     model (range 1 101))
                       h (:h (lat/node model "n"))]
                   (aget ^doubles h 1)))]
    (is (> (retain 2) (retain 1)))
    (is (> (retain 1) (retain 0)))))

(deftest learns-excitation-and-beats-climatology
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        {:keys [bins]} (hawkes/simulate spec 600 42)
        mk (fn [with-link?]
             (lat/create {:nodes [{:id "src" :level 0}
                                  {:id "dst" :level 0
                                   :neighbors (if with-link? ["src"] [])}]} (cfg {})))
        {:keys [model ledger clim-brier model-brier]} (run-online (mk true) bins "dst" 0)
        flat-run (run-online (mk false) bins "dst" 0)
        w (lat/source-weight model "dst" "src" 0 0)
        mb (mean-brier model-brier 200 600)
        cb (mean-brier clim-brier 200 600)
        ls (ledger/scores ledger)]
    (testing "the learned neighbour excitation is positive"
      (is (pos? w))
      (is (> w 0.03) (str "learned source weight " w)))
    (testing "the forecast beats an online climatology baseline after burn-in"
      (is (< mb cb) (str "model brier " mb " clim " cb))
      (is (> (- 1.0 (/ mb cb)) 0.01) (str "brier skill " (- 1.0 (/ mb cb)))))
    (testing "a model with the neighbour link forecasts better than a flat model without it"
      (let [mb-flat (mean-brier (:model-brier flat-run) 200 600)]
        (is (< mb mb-flat) (str "with-link " mb " flat " mb-flat))))
    (testing "ledger scores match the recorded Brier"
      (is (= 600 (:n ls)))
      (is (< (Math/abs (- (:mean-brier ls) (mean-brier model-brier 0 600))) 1e-12)))))

(deftest noise-neighbour-is-shrunk-to-near-zero
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]}
                      {:id "noise" :base [2.0]}
                      {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        {:keys [bins]} (hawkes/simulate spec 1200 43)
        mk (fn [neighbors]
             (lat/create {:nodes [{:id "src" :level 0}
                                  {:id "noise" :level 0}
                                  {:id "dst" :level 0 :neighbors neighbors}]}
                         (cfg {})))
        full (run-online (mk ["src" "noise"]) bins "dst" 0)
        model (:model full)
        w-src (lat/source-weight model "dst" "src" 0 0)
        w-noise (lat/source-weight model "dst" "noise" 0 0)
        mb-full (mean-brier (:model-brier full) 300 1200)]
    (testing "the signal link gets much more weight than the noise link"
      (is (> w-src (* 5.0 (Math/abs (double w-noise))))
          (str "signal " w-src " vs noise " w-noise))
      (is (< w-noise 0.08) (str "noise weight " w-noise)))
    (testing "adding the noise neighbour costs almost nothing against the signal-only model"
      (let [signal-only (run-online (mk ["src"]) bins "dst" 0)
            mb-signal (mean-brier (:model-brier signal-only) 300 1200)]
        (is (<= (- mb-full mb-signal) 0.0003)
            (str "with-noise brier " mb-full " signal-only " mb-signal))))))

(deftest parent-context-helps-a-child-node
  (testing "a node reading its parent's state forecasts better than one without the parent link"
    (let [spec {:channels 1
                :nodes [{:id "region" :base [1.0]}
                        {:id "country" :base [0.2]}]
                :links [{:from "region" :to "country" :decay 0.5 :matrix [[0.9]]}]}
          {:keys [bins]} (hawkes/simulate spec 700 44)
          mk (fn [with-parent?]
               (lat/create {:nodes [{:id "region" :level 1}
                                    {:id "country" :level 0
                                     :parents (if with-parent? ["region"] [])}]}
                           (cfg {})))
          parent-run (run-online (mk true) bins "country" 0)
          flat-run (run-online (mk false) bins "country" 0)
          w (lat/source-weight (:model parent-run) "country" "region" 0 0)
          mb-parent (mean-brier (:model-brier parent-run) 200 700)
          mb-flat (mean-brier (:model-brier flat-run) 200 700)]
      (is (> w 0.01) (str "learned parent weight " w))
      (is (< mb-parent mb-flat)
          (str "parent brier " mb-parent " flat " mb-flat)))))

(deftest forgetting-tracks-a-regime-change
  (testing "a base-rate shift is tracked: the forecast rate drops after the shift"
    (let [bins-hi (:bins (hawkes/simulate {:channels 1 :nodes [{:id "dst" :base [3.0]}]} 400 45))
          bins-lo (:bins (hawkes/simulate {:channels 1 :nodes [{:id "dst" :base [0.4]}]} 300 46))
          model (lat/create {:nodes [{:id "dst" :level 0}]} (cfg {:forget 0.99}))
          [model preds-hi]
          (reduce (fn [[m ps] t]
                    (let [r (aget ^doubles (get (lat/predict-rates m) "dst") 0)
                          m (lat/observe! m t (nth bins-hi t))]
                      [m (conj ps r)]))
                  [model []] (range 400))
          [model preds-lo]
          (reduce (fn [[m ps] t]
                    (let [r (aget ^doubles (get (lat/predict-rates m) "dst") 0)
                          m (lat/observe! m (+ 400 t) (nth bins-lo t))]
                      [m (conj ps r)]))
                  [model []] (range 300))
          mean-hi (mean-brier preds-hi 300 400)
          mean-lo (mean-brier preds-lo 200 300)
          ybar (aget ^doubles (:ybar (lat/node model "dst")) 0)]
      (is (> mean-hi 2.0) (str "rate before shift " mean-hi))
      (is (< mean-lo (* 0.5 mean-hi)) (str "rate after shift " mean-lo " vs " mean-hi))
      (is (< 0.1 ybar 1.5) (str "running mean tracks the low regime: " ybar))
      (is (thrown? Exception (lat/create {:nodes [{:id "dst" :level 0}]} (cfg {:forget 1.0})))
          "forget 1.0 is refused instead of freezing updates"))))

(deftest forecast-distributions-are-well-formed
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        {:keys [bins]} (hawkes/simulate spec 200 47)
        model (lat/create {:nodes [{:id "src" :level 0}
                                   {:id "dst" :level 0 :neighbors ["src"]}]} (cfg {}))
        model (reduce (fn [m t] (lat/observe! m t (nth bins t))) model (range 200))
        f1 (lat/forecast model {:sims 300 :seed 9})
        f2 (lat/forecast model {:sims 300 :seed 9})
        dst (get f1 "dst")
        dst2 (get f2 "dst")]
    (is (= (vec (:mean dst)) (vec (:mean dst2))) "same seed same forecast")
    (is (every? #(<= 0.0 % 1.0) (vec (:p-any dst))))
    (is (every? #(<= 0.0 %) (vec (:mean dst))))
    (is (every? true? (map <= (vec (:lo dst)) (vec (:hi dst)))))
    (is (> (aget ^doubles (:p-any dst) 0) 0.2))))

(deftest bottom-up-children-are-learned-and-blended
  (testing "a parent learns kappa ~ 1 for children whose counts sum to its own,
            and blends its own rate with the children's sum"
    (let [spec {:channels 1
                :nodes [{:id "c1" :base [1.0]} {:id "c2" :base [0.6]}]
                :links [{:from "c1" :to "c1" :decay 0.5 :matrix [[0.8]]}
                        {:from "c2" :to "c2" :decay 0.5 :matrix [[0.4]]}]}
          {:keys [bins]} (hawkes/simulate spec 600 55)
          bins (mapv (fn [b]
                       (let [a (aget ^doubles (get b "c1") 0)
                             bb (aget ^doubles (get b "c2") 0)
                             p (double-array 1)]
                         (aset p 0 (+ a bb))
                         {"c1" (get b "c1") "c2" (get b "c2") "p" p}))
                     bins)
          mk (fn [with-children?]
               (lat/create {:nodes [{:id "c1" :level 0}
                                    {:id "c2" :level 0}
                                    {:id "p" :level (if with-children? 1 0)
                                     :children (if with-children? ["c1" "c2"] [])}]}
                           (cfg {})))
          train (fn [model]
                  (reduce (fn [m t] (lat/observe! m t (nth bins t))) model (range 600)))
          tree (train (mk true))
          flat (train (mk false))
          pnode (lat/node tree "p")
          kappa (aget ^doubles (:kappa pnode) 0)
          loss-own (aget ^doubles (:loss-own pnode) 0)
          loss-ch (aget ^doubles (:loss-ch pnode) 0)
          lam-tree (aget ^doubles (get (lat/predict-rates tree) "p") 0)
          lam-flat (aget ^doubles (get (lat/predict-rates flat) "p") 0)]
      (is (< 0.7 kappa 1.3) (str "kappa " kappa))
      (is (< loss-ch loss-own) (str "children loss " loss-ch " own loss " loss-own))
      (is (> (Math/abs (- lam-tree lam-flat)) 1e-3) "the children contributions move the parent's forecast"))))

(deftest emergent-features-exist-only-at-parents
  (let [spec {:channels 1
              :nodes [{:id "c1" :base [2.0]} {:id "c2" :base [0.5]}]
              :links []}
        {:keys [bins]} (hawkes/simulate spec 100 56)
        bins (mapv (fn [b]
                     (let [a (aget ^doubles (get b "c1") 0)
                           bb (aget ^doubles (get b "c2") 0)
                           p (double-array 1)]
                       (aset p 0 (+ a bb))
                       {"c1" (get b "c1") "c2" (get b "c2") "p" p}))
                   bins)
        model (lat/create {:nodes [{:id "c1" :level 0}
                                   {:id "c2" :level 0}
                                   {:id "p" :level 1 :children ["c1" "c2"]}]}
                          (cfg {}))
        model (reduce (fn [m t] (lat/observe! m t (nth bins t))) model (range 100))
        feats (lat/emergent-features model)
        p (get feats "p")
        rates (lat/predict-rates model)
        cs (aget ^doubles (get rates "c1") 0)
        cs2 (aget ^doubles (get rates "c2") 0)]
    (is (contains? feats "p"))
    (is (not (contains? feats "c1")))
    (is (not (contains? feats "c2")))
    (is (< (Math/abs (- (aget ^doubles (:child-sum p) 0) (+ cs cs2))) 1e-9))
    (is (>= (aget ^doubles (:dispersion p) 0) 0.0))
    (is (<= 0.0 (aget ^doubles (:breadth p) 0) 1.0))
    (is (>= (aget ^doubles (:disagreement p) 0) 0.0))))

(deftest planted-excitation-is-recovered-and-noncausal-copy-is-small
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        bins (:bins (hawkes/simulate spec 3000 43))
        n (count bins)
        shifted (mapv (fn [i]
                        {"src" (get (nth bins (mod (+ i 1500) n)) "src")
                         "dst" (get (nth bins i) "dst")})
                      (range n))
        structure {:nodes [{:id "src" :level 0}
                           {:id "dst" :level 0 :neighbors ["src"]}]}
        train (fn [bs]
                (reduce (fn [m t] (lat/observe! m t (nth bs t)))
                        (lat/create structure (cfg {})) (range (count bs))))
        m-true (train bins)
        m-shift (train shifted)
        w-true (lat/source-weight m-true "dst" "src" 0 0)
        w-shift (lat/source-weight m-shift "dst" "src" 0 0)]
    (testing "the planted neighbour weight is recovered, not just positive"
      (is (> w-true 0.7) (str "learned weight " w-true " (planted 1.2)"))
      (is (< w-true 2.0) (str "learned weight overshot: " w-true)))
    (testing "a shifted non-causal copy of the same source gets a much smaller weight"
      (is (< w-shift (* 0.4 w-true))
          (str "true " w-true " shifted " w-shift))
      (is (< w-shift 0.4) (str "shifted weight " w-shift)))))

(deftest config-and-observation-validation
  (testing "bad configuration is rejected instead of producing NaNs or frozen updates"
    (doseq [bad [{:channels 0}
                 {:decays []}
                 {:decays [1.0 0.5] :scale-split [0.5 0.5]}
                 {:forget 1.0}
                 {:forget 0.0}
                 {:prior-weight 0.0}
                 {:prior-weight -1.0}
                 {:scale-split [1.0]}
                 {:share {:mu 1.5}}
                 {:alpha-l1 -1.0}
                 {:max-growth 0.0}]]
      (is (thrown? Exception (lat/create {:nodes [{:id "a" :level 0}]} (cfg bad)))
          (str "config should be rejected: " bad))))
  (testing "observations are validated for shape, finiteness and known ids"
    (let [m (lat/create {:nodes [{:id "a" :level 0} {:id "b" :level 0}]} (cfg {}))]
      (doseq [bad [{"a" (double-array [1.0 2.0])}
                   {"missing" (double-array [1.0])}
                   {"a" (double-array [Double/NaN])}
                   {"a" (double-array [-0.5])}
                   {"a" (double-array [Double/POSITIVE_INFINITY])}
                   {"a" [1.0]}
                   "not-a-map"]]
        (is (thrown? Exception (lat/observe! m 0 bad))
            (str "observation should be rejected: " bad)))
      (doseq [bad-unit [0.0 -1.0 Double/NaN Double/POSITIVE_INFINITY]]
        (is (thrown? Exception (lat/observe! m 0 {} {:unit bad-unit}))
            (str "observation unit should be rejected: " bad-unit)))
      (let [m1 (lat/observe! m 0 {})]
        (is (= 1 (long (get-in m1 [:stats :bins])))
            "an empty observation map is valid and means both nodes saw zero"))))
  (testing "forecast requires a positive simulation count"
    (let [m (lat/create {:nodes [{:id "a" :level 0}]} (cfg {}))]
      (is (thrown? Exception (lat/forecast m {:sims 0})))
      (is (thrown? Exception (lat/forecast m {:sims -3})))
      (is (map? (lat/forecast m {:sims 1 :seed 2}))))))

(deftest structure-order-does-not-depend-on-level
  (let [obs-seq (fn [t]
                  {"p" (double-array [(double (+ 1 (mod t 3)))])
                   "c" (double-array [(double (mod t 5))])})
        run (fn [structure]
              (reduce (fn [m t] (lat/observe! m t (obs-seq t)))
                      (lat/create structure (cfg {})) (range 40)))
        children-only (run {:nodes [{:id "p" :children ["c"]} {:id "c"}]})
        parents-only (run {:nodes [{:id "p"} {:id "c" :parents ["p"]}]})
        equal-level (run {:nodes [{:id "p" :level 0 :children ["c"]}
                                  {:id "c" :level 0}]})
        lower-parent (run {:nodes [{:id "p" :level 0 :children ["c"]}
                                   {:id "c" :level 2}]})
        rates (fn [m] (into {} (map (fn [[k v]] [k (vec v)]) (lat/predict-rates m))))]
    (doseq [m [children-only parents-only equal-level lower-parent]]
      (is (= [1 0] (:order m)) "child index 1 is predicted before parent index 0")
      (is (< (Math/abs (- (aget ^doubles (:chsum (lat/node m "p")) 0)
                          (aget ^doubles (:lam (lat/node m "c")) 0)))
             1e-12)
          "parent's child sum is the child's fresh prediction, not stale zero")
      (is (every? #(and (>= % 0.0) (< % Double/POSITIVE_INFINITY))
                  (mapcat val (rates m)))))
    (is (= (rates children-only) (rates parents-only)))
    (is (= (rates children-only) (rates equal-level)))
    (is (= (rates children-only) (rates lower-parent)))
    (is (thrown? Exception
                 (lat/create {:nodes [{:id "p" :children ["c"]}
                                      {:id "c" :children ["p"]}]}
                             (cfg {})))
        "a link cycle is rejected")))

(deftest dynamic-links-update-parents-children-and-sources
  (let [m0 (lat/create {:nodes [{:id "c1" :level 1}
                                {:id "f" :level 0}
                                {:id "c2" :level 1}]} (cfg {}))
        m1 (lat/link-child! m0 "c1" "f")
        m2 (lat/link-child! m1 "c2" "f")
        m3 (lat/link-child! m2 "c2" "f")
        fnode (lat/node m3 "f")
        obs (fn [t v] {"c1" (double-array [v]) "c2" (double-array [0.2]) "f" (double-array [v])})
        trained (reduce (fn [m t] (lat/observe! m t (obs t (if (even? t) 1.0 0.0))))
                        m3 (range 60))
        rates (lat/predict-rates trained)]
    (is (= ["c1" "c2"] (:parents fnode)))
    (is (= ["f"] (:children (lat/node m3 "c1"))))
    (is (= ["f"] (:children (lat/node m3 "c2"))))
    (is (= ["f" "c1" "c2"] (vec (:sources fnode))) "new parent sources are appended")
    (is (= 3 (long (:k fnode))))
    (is (= (vec (:parents fnode)) (vec (:parents (lat/node m2 "f"))))
        "link-child! is idempotent")
    (is (identical? m2 m3) "an idempotent link returns the model unchanged")
    (is (identical? (:order m2) (:order m3))
        "an idempotent link does not rebuild the topological order")
    (is (identical? (:rank m2) (:rank m3)))
    (is (every? #(contains? rates (:id %)) (:nodes trained)))
    (is (every? #(let [^doubles a (get rates (:id %))]
                   (and (>= (aget a 0) 0.0) (< (aget a 0) Double/POSITIVE_INFINITY)))
                (:nodes trained)))
    (is (thrown? Exception (lat/link-child! m3 "nope" "f")))
    (is (thrown? Exception (lat/link-child! m3 "f" "f")))))

(deftest kappa-uses-observed-child-sums
  (let [run (fn [vals]
              (let [m (reduce (fn [m [t v]]
                                (let [arr (double-array [(double v)])]
                                  (lat/observe! m t {"c" arr "p" arr})))
                              (lat/create {:nodes [{:id "c" :level 0}
                                                   {:id "p" :level 1 :children ["c"]}]}
                                          (cfg {}))
                              (map-indexed vector vals))]
                (aget ^doubles (:kappa (lat/node m "p")) 0)))
        constant (vec (repeat 400 2.0))
        bursty (vec (map (fn [i] (if (zero? (mod i 10)) 20.0 0.0)) (range 400)))
        outlier (vec (concat (repeat 60 2.0) [690.0] (repeat 139 2.0)))]
    (doseq [[label vs] [["constant" constant] ["bursty" bursty] ["outlier" outlier]]]
      (let [k (run vs)]
        (is (< (Math/abs (- k 1.0)) 1e-9)
            (str label " kappa " k " should be 1 when parent = child sum"))))))

(deftest leaf-predictions-are-capped-like-parents-and-forecasts
  (let [m1 (lat/observe! (lat/create {:nodes [{:id "leaf" :level 0}]}
                                     (cfg {:max-growth 2.0}))
                         0 {"leaf" (double-array [2.0])})
        _ (aset ^doubles (:mu (lat/node m1 "leaf")) 0 1e4)
        ybar (aget ^doubles (:ybar (lat/node m1 "leaf")) 0)
        m2 (lat/observe! m1 1 {})
        lam (aget ^doubles (:lam (lat/node m2 "leaf")) 0)
        cap (* 2.0 (+ 1.0 ybar))]
    (is (<= lam (+ cap 1e-9)) (str "leaf lam " lam " exceeds cap " cap))))

(deftest multi-channel-and-multi-scale-links
  (testing "a two-channel model learns the right channel pair"
    (let [spec {:channels 2
                :nodes [{:id "src" :base [1.5 1.0]} {:id "dst" :base [0.2 0.2]}]
                :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.0 0.0] [0.0 0.8]]}]}
          bins (:bins (hawkes/simulate spec 1500 71))
          m (reduce (fn [m t] (lat/observe! m t (nth bins t)))
                    (lat/create {:nodes [{:id "src" :level 0}
                                         {:id "dst" :level 0 :neighbors ["src"]}]}
                                (cfg {:channels 2 :share {:mu 0.5 :self-same 0.1
                                                          :neighbor-same 0.4
                                                          :neighbor-cross 0.001
                                                          :self-cross 0.001
                                                          :parent-cross 0.001}}))
                    (range 1500))]
      (is (> (lat/source-weight m "dst" "src" 0 0) 0.4))
      (is (> (lat/source-weight m "dst" "src" 1 1) 0.3))
      (is (< (Math/abs (lat/source-weight m "dst" "src" 0 1)) 0.15))
      (is (< (Math/abs (lat/source-weight m "dst" "src" 1 0)) 0.15))))
  (testing "three decay scales are supported end to end"
    (let [spec {:channels 1
                :nodes [{:id "src" :base [1.5]} {:id "dst" :base [0.3]}]
                :links [{:from "src" :to "dst" :decay 0.65 :matrix [[0.9]]}]}
          bins (:bins (hawkes/simulate spec 2500 72))
          cfg3 (cfg {:decays [0.3 0.65 0.93] :scale-split [0.3 0.4 0.3]})
          m (reduce (fn [m t] (lat/observe! m t (nth bins t)))
                    (lat/create {:nodes [{:id "src" :level 0}
                                         {:id "dst" :level 0 :neighbors ["src"]}]}
                                cfg3)
                    (range 2500))]
      (is (= 3 (alength ^doubles (:h (lat/node m "src")))))
      (is (> (lat/source-weight m "dst" "src" 0 0) 0.3))
      (is (= 3 (count (:scale-split (:config (lat/create {:nodes [{:id "a" :level 0}]}
                                                        {:decays [0.3 0.6 0.9]}))))))
      (is (every? #(let [^doubles a (get (lat/predict-rates m) (:id %))]
                     (and (>= (aget a 0) 0.0) (< (aget a 0) Double/POSITIVE_INFINITY)))
                  (:nodes m))))))

(deftest sparse-active-observation-skips-inactive-nodes
  (let [m0 (lat/create {:nodes [{:id "a" :level 0} {:id "b" :level 0}]} (cfg {}))
        m1 (reduce (fn [m t]
                     (lat/observe! m t {"a" (double-array [1.0])} {:active ["a"]}))
                   m0 (range 10))
        a (lat/node m1 "a")
        b (lat/node m1 "b")]
    (is (= 10.0 (aget ^doubles (:obs a) 0)))
    (is (= 0.0 (aget ^doubles (:obs b) 0)))
    (is (pos? (aget ^doubles (:ybar a) 0)))
    (is (= 0.0 (aget ^doubles (:ybar b) 0)))
    (is (thrown? Exception (lat/observe! m1 10 {} {:active ["missing"]})))
    (testing "an observation for a known node outside :active is not silently dropped"
      (lat/observe! m1 10 {"a" (double-array [1.0])
                           "b" (double-array [2.0])} {:active ["a"]})
      (is (= 1.0 (aget ^doubles (:obs b) 0)) "b was observed even though not listed in :active")
      (is (pos? (aget ^doubles (:ybar b) 0))))))

(deftest sparse-mode-keeps-child-rates-fresh-like-dense
  (let [struct {:nodes [{:id "c1" :level 0} {:id "c2" :level 0}
                        {:id "p" :level 1 :children ["c1" "c2"]}]}
        run (fn [sparse?]
              (let [m0 (lat/create struct (cfg {}))
                    step (fn [m vals]
                           (if sparse?
                             (lat/observe! m 0 vals {:active ["p" "c1"]})
                             (lat/observe! m 0 vals)))
                    m1 (reduce step m0
                               (repeat 5 {"p" (double-array [50.0])
                                          "c1" (double-array [50.0])
                                          "c2" (double-array [50.0])}))]
                (reduce (fn [m _]
                          (step m {"p" (double-array [2.0])
                                   "c1" (double-array [2.0])}))
                        m1 (range 30))))
        ms (run false)
        mp (run true)
        c2-lam-s (aget ^doubles (:lam (lat/node ms "c2")) 0)
        c2-lam-p (aget ^doubles (:lam (lat/node mp "c2")) 0)
        chsum-s (aget ^doubles (:chsum (lat/node ms "p")) 0)
        chsum-p (aget ^doubles (:chsum (lat/node mp "p")) 0)
        pred-s (aget ^doubles (get (lat/predict-rates ms ["p"]) "p") 0)
        pred-p (aget ^doubles (get (lat/predict-rates mp ["p"]) "p") 0)]
    (is (< (Math/abs (- c2-lam-s c2-lam-p)) 1e-9)
        "absent child c2 decays to the same fresh rate in sparse and dense mode")
    (is (< (Math/abs (- chsum-s chsum-p)) 1e-9)
        "parent child-sum matches dense mode")
    (is (< (Math/abs (- pred-s pred-p)) 1e-9)
        "predict-rates agrees with training-time blending")
    (is (< c2-lam-p 10.0) "the formerly high inactive child decayed")))

(deftest noncausal-copy-is-shrunk-across-seeds
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        structure {:nodes [{:id "src" :level 0}
                           {:id "dst" :level 0 :neighbors ["src"]}]}
        train (fn [bins]
                (reduce (fn [m t] (lat/observe! m t (nth bins t)))
                        (lat/create structure (cfg {})) (range (count bins))))]
    (doseq [seed (range 42 54)]
      (let [bins (:bins (hawkes/simulate spec 3000 seed))
            n (count bins)
            shifted (mapv (fn [i]
                            {"src" (get (nth bins (mod (+ i 1500) n)) "src")
                             "dst" (get (nth bins i) "dst")})
                          (range n))
            w-true (lat/source-weight (train bins) "dst" "src" 0 0)
            w-shift (lat/source-weight (train shifted) "dst" "src" 0 0)]
        (is (> w-true 0.7) (str "seed " seed " true weight " w-true))
        (is (< w-shift 0.25) (str "seed " seed " non-causal weight " w-shift))
        (is (< w-shift (* 0.4 w-true)) (str "seed " seed " true " w-true " shift " w-shift))))))

(deftest scoped-predictions-forecasts-and-features-match-full
  (let [struct {:nodes [{:id "c1" :level 0} {:id "c2" :level 0}
                        {:id "p" :level 1 :children ["c1" "c2"]}]}
        m0 (lat/create struct (cfg {}))
        m (reduce (fn [m t]
                    (lat/observe! m t {"c1" (double-array [(double (mod t 3))])
                                       "c2" (double-array [(double (mod t 2))])
                                       "p" (double-array [(double (+ (mod t 3) (mod t 2)))])}))
                  m0 (range 30))
        full (lat/predict-rates m)
        sub (lat/predict-rates m ["p"])
        fsub (lat/forecast m {:sims 20 :seed 5 :nodes ["p"]})
        efull (lat/emergent-features m)
        esub (lat/emergent-features m ["p"])]
    (is (= (set (keys full)) (set (keys (lat/predict-rates m)))))
    (is (= (vec (get full "p")) (vec (get sub "p")))
        "a parent request evaluates its child closure to the same rate")
    (is (= (vec (get full "c1")) (vec (get (lat/predict-rates m ["c1"]) "c1"))))
    (is (= #{"p"} (set (keys fsub))))
    (is (= (vec (:mean (get fsub "p")))
           (vec (:mean (get (lat/forecast m {:sims 20 :seed 5 :nodes ["p"]}) "p")))))
    (is (= #{"p"} (set (keys esub))))
    (is (= (vec (:disagreement (get efull "p")))
           (vec (:disagreement (get esub "p")))))
    (is (thrown? Exception (lat/forecast m {:sims 2 :nodes ["nope"]})))
    (is (thrown? Exception (lat/predict-rates m ["nope"])))
    (is (thrown? Exception (lat/emergent-features m ["nope"])))))


(defn- cusum-obs [^double v]
  (let [a (double-array 1)] (aset a 0 v) a))

(defn- shift-run
  "Stream a Poisson rate shift 1 -> 5 through one node at `seed`, with
  optional CUSUM. Returns post-shift squared prediction error, steps until
  the prediction is within 25% of the new rate (above 3), alarm count, last
  flag bin, active steps and final strength."
  [seed cusum?]
  (let [g (m/rng (+ 1000 seed))
        pre 500 post 300
        model0 (lat/create {:nodes [{:id "dst" :level 0}]}
                           (cfg {:cusum-enabled cusum? :cusum-h 8.0
                                 :cusum-forget 0.85 :cusum-disp-power 0.0}))]
    (loop [t 0 md model0 post-err 0.0 recover nil alarms 0 active 0]
      (if (< t (+ pre post))
        (let [rate (if (< t pre) 1.0 5.0)
              arr (cusum-obs (double (m/poisson! g rate)))
              pred (aget ^doubles (get (lat/predict-rates md) "dst") 0)
              md2 (lat/observe! md t {"dst" arr})
              flag (lat/regime-flag md2 "dst" 0)
              st (lat/regime-strength md2 "dst" 0)
              recover (if (and (nil? recover) (>= t pre)
                               (> pred 3.0) (< (Math/abs (- pred 5.0)) 1.5))
                        (- t pre) recover)]
          (recur (inc t) md2
                 (if (>= t pre) (+ post-err (* (- pred (aget arr 0))
                                              (- pred (aget arr 0)))) post-err)
                 recover
                 (if (= t flag) (inc alarms) alarms)
                 (if (pos? st) (inc active) active)))
        {:post post-err :recover (or recover post) :alarms alarms
         :flag (lat/regime-flag md "dst" 0) :model md
         :active active :strength (lat/regime-strength md "dst" 0)}))))

(deftest cusum-detects-shift-recovers-faster-and-decays-back
  (let [seeds (range 1 16)
        fixed (mapv #(shift-run % false) seeds)
        cus    (mapv #(shift-run % true) seeds)
        mean (fn [f xs] (/ (reduce + (map f xs)) (double (count xs))))]
    (testing "every seed alarms after the shift and recovers faster than fixed forgetting"
      (is (every? #(>= (long (:flag %)) 500) cus))
      (is (every? #(<= (long (:flag %)) 530) cus))
      (is (every? #(pos? (long (:alarms %))) cus))
      (is (every? true? (mapv (fn [a b] (< (double (:recover b)) (double (:recover a))))
                              fixed cus))
          (str "fixed " (mapv :recover fixed) " cusum " (mapv :recover cus)))
      (is (< (double (mean :recover cus)) (double (mean :recover fixed))))
      (is (< (double (mean :post cus)) (double (mean :post fixed)))))
    (testing "alarm strength decays to zero (no persistent regime flag)"
      (is (every? #(<= (long (:active %)) 60) cus))
      (is (every? #(zero? (double (:strength %))) cus)))))

(deftest cusum-disabled-is-inert-and-deterministic
  (let [stream (mapv (fn [t] (cusum-obs (double (mod t 3)))) (range 20))
        run (fn [overrides]
              (reduce (fn [[preds m] [t arr]]
                        [(conj preds (vec (get (lat/predict-rates m) "dst")))
                         (lat/observe! m t {"dst" arr})])
                      [[] (lat/create {:nodes [{:id "dst" :level 0}]} (cfg overrides))]
                      (map vector (range) stream)))]
    (let [[p-off m-off] (run {:cusum-enabled false})
          [p-false m-false] (run {:cusum-enabled false})]
      (is (= p-off p-false) "disabled CUSUM is deterministic")
      (is (every? #(= -1 (long (lat/regime-flag % "dst" 0))) [m-off m-false]))
      (is (every? #(zero? (double (lat/regime-strength % "dst" 0))) [m-off m-false]))
      (is (every? #(not (lat/regime-active? % "dst" 0)) [m-off m-false])))
    (let [struct {:nodes [{:id "dst" :level 0}]}
          m-default (lat/create struct {})
          m-on (lat/create struct {:cusum-enabled true})]
      (is (= (vec (:config m-default)) (vec (:config m-on)))))))

(deftest cusum-stationary-no-regression-and-no-false-persistent-alarms
  (let [run-stat
        (fn [seed rate cusum?]
          (let [g (m/rng (+ 3000 seed))
                m0 (lat/create {:nodes [{:id "dst" :level 0}]}
                               (cfg {:cusum-enabled cusum? :cusum-h 8.0
                                     :cusum-forget 0.85 :cusum-disp-power 0.0}))]
            (loop [t 0 md m0 pe 0.0 alarms 0 active 0 max-run 0 run 0]
              (if (< t 1000)
                (let [arr (cusum-obs (double (m/poisson! g rate)))
                      pred (aget ^doubles (get (lat/predict-rates md) "dst") 0)
                      md2 (lat/observe! md t {"dst" arr})
                      st (lat/regime-strength md2 "dst" 0)
                      active? (pos? st)
                      run (if active? (inc run) 0)]
                  (recur (inc t) md2
                         (+ pe (* (- pred (aget arr 0)) (- pred (aget arr 0))))
                         (if (= t (lat/regime-flag md2 "dst" 0)) (inc alarms) alarms)
                         (if active? (inc active) active)
                         (max max-run run) run))
                {:pe pe :alarms alarms :active active :max-run max-run
                 :model md}))))]
    (doseq [rate [2.0 10.0]]
      (let [seeds (range 1 11)
            fixed (mapv #(run-stat % rate false) seeds)
            cus (mapv #(run-stat % rate true) seeds)
            total (fn [k xs] (reduce + (map k xs)))]
        (is (<= (double (total :pe cus)) (* 1.01 (double (total :pe fixed))))
            (str "stationary rate " rate " squared error regressed: "
                 (total :pe cus) " vs " (total :pe fixed)))
        (is (<= (long (total :alarms cus)) 2)
            (str "too many stationary false alarms at rate " rate))
        (is (every? #(<= (long (:max-run %)) 45) cus)
            "an alarm never stays active beyond the decay window")
        (is (<= (long (total :active cus)) 100)
            "regime adaptation stays a small fraction of stationary steps")))))

(deftest cusum-multichannel-flags-only-the-shifted-channel
  (let [g (m/rng 77)
        m0 (lat/create {:nodes [{:id "dst" :level 0}]}
                       (cfg {:channels 2 :cusum-enabled true
                             :cusum-h 8.0 :cusum-forget 0.85 :cusum-disp-power 0.0
                             :share {:mu 0.5 :self-same 0.1 :self-cross 0.0
                                     :parent-same 0.2 :parent-cross 0.0
                                     :neighbor-same 0.4 :neighbor-cross 0.0}}))
        m (reduce (fn [md t]
                    (let [a (double-array 2)]
                      (aset a 0 (double (m/poisson! g (if (< t 150) 1.0 8.0))))
                      (aset a 1 (double (m/poisson! g 2.0)))
                      (lat/observe! md t {"dst" a})))
                  m0 (range 200))
        f0 (lat/regime-flag m "dst" 0)
        f1 (lat/regime-flag m "dst" 1)]
    (is (>= f0 150) "shifted channel raised a timestamped alarm")
    (is (= -1 f1) "stationary channel was not flagged")
    (is (zero? (double (lat/regime-strength m "dst" 1))))
    (is (not (lat/regime-active? m "dst" 1)))
    (is (not (lat/regime-active? m "dst" 0))
        "alarm adaptation decayed back by the end of the stream")))

(deftest cusum-sparse-inactive-nodes-decay-lazily
  (let [m0 (lat/create {:nodes [{:id "a" :level 0} {:id "b" :level 0}]}
                       (cfg {:cusum-enabled true}))
        obs-b (fn [v] {"b" (cusum-obs v)})
        alarm-at (loop [t 0 md m0]
                   (if (< t 300)
                     (let [v (if (< t 100) 1.0 5.0)
                           md2 (lat/observe! md t (obs-b v))]
                       (if (and (>= t 100) (>= (long (lat/regime-flag md2 "b" 0)) 100))
                         [t md2]
                         (recur (inc t) md2)))
                     [nil md]))
        [t-alarm m-alarm] alarm-at]
    (is (some? t-alarm) "node b alarmed after the shift")
    (is (pos? (double (lat/regime-strength m-alarm "b" 0))))
    ;; keep only node a active for 60 bins so b is skipped while time advances
    (let [m-skip (reduce (fn [md t]
                           (lat/observe! md t {"a" (cusum-obs 1.0)} {:active ["a"]}))
                         m-alarm
                         (range (inc t-alarm) (+ t-alarm 61)))
          ;; read before b is observed again: both models share its arrays
          skipped (double (lat/regime-strength m-skip "b" 0))
          m-back (lat/observe! m-skip (+ t-alarm 61)
                               {"a" (cusum-obs 1.0) "b" (cusum-obs 1.0)}
                               {:active ["a" "b"]})]
      (is (= 0.0 skipped)
          "skipped bins decay b's regime strength, not hold it forever")
      (is (= 0.0 (double (lat/regime-strength m-back "b" 0)))
          "b reactivates with no stale adaptation strength")
      (is (not (lat/regime-active? m-back "b" 0))))))

(deftest regime-strength-of-a-skipped-node-is-what-its-next-bin-starts-from
  (let [seen (double-array [1.0 1.0])
        m0 (lat/observe! (lat/create {:nodes [{:id "a" :level 0} {:id "b" :level 0}]}
                                     (cfg {:channels 2 :cusum-enabled true}))
                         0 {"a" seen "b" seen})
        ^doubles strength (:regime-strength (lat/node m0 "b"))
        _ (do (aset strength 0 0.8) (aset strength 1 0.0012))
        told (fn [m] (mapv #(lat/regime-strength m "b" %) [0 1]))]
    (is (= [0.8 0.0012] (told m0)))
    (let [m (reduce (fn [m t] (lat/observe! m t {"a" seen} {:active ["a"]})) m0 (range 1 4))
          after-three (told m)]
      (is (= [true false] (mapv #(lat/regime-active? m "b" %) [0 1])) "too little to matter is none")
      (is (= [0.8 0.0012] (vec strength)) "reading it does not change the node")
      (#'lat/observe-decay-regimes! m [((:index m) "b")] 4)
      (is (= [(aget strength 0) 0.0] after-three)))))

(deftest cusum-config-validation
  (doseq [bad [{:cusum-warmup -1} {:cusum-warmup 1.5}
               {:cusum-k -0.1} {:cusum-h 0.0} {:cusum-h -2.0}
               {:cusum-forget 0.0} {:cusum-forget 1.0}
               {:cusum-level-discount 0.0} {:cusum-level-discount 1.5}
               {:cusum-decay -0.1} {:cusum-decay 1.2}
               {:cusum-disp-power -0.1}]]
    (is (thrown? Exception (lat/create {:nodes [{:id "a" :level 0}]} (cfg bad)))
        (str "bad cusum config should be rejected: " bad)))
  (is (map? (lat/create {:nodes [{:id "a" :level 0}]}
                        (cfg {:cusum-enabled true :cusum-k 0.5 :cusum-h 8.0
                              :cusum-forget 0.85 :cusum-level-discount 0.3
                              :cusum-decay 0.85})))))


(deftest forecast-samples-option-matches-summary-and-is-off-by-default
  (let [m0 (lat/create {:nodes [{:id "dst" :level 0}]}
                       (cfg {:channels 2 :coverage? false}))
        m (reduce (fn [m t]
                    (let [a (double-array 2)]
                      (aset a 0 (double (mod t 4)))
                      (aset a 1 (double (mod t 3)))
                      (lat/observe! m t {"dst" a})))
                  m0 (range 30))
        f-default (lat/forecast m {:sims 40 :seed 7})
        f-samples (lat/forecast m {:sims 40 :seed 7 :samples? true})
        d (get f-default "dst")
        s (get f-samples "dst")]
    (is (not (contains? d :samples))
        "default forecast output has no :samples key")
    (is (= (vec (:mean d)) (vec (:mean s)))
        "adding samples does not change the mean draws")
    (is (= (vec (:p-any d)) (vec (:p-any s))))
    (is (= (vec (:lo d)) (vec (:lo s))))
    (is (= (vec (:hi d)) (vec (:hi s))))
    (is (= 2 (count (:samples s))))
    (dotimes [c 2]
      (let [^doubles arr (nth (:samples s) c)
            n (alength arr)
            mean (/ (reduce + (map #(aget arr %) (range n))) (double n))
            p-any (/ (double (count (filter #(pos? (aget arr %)) (range n)))) (double n))
            sorted (sort (map #(aget arr %) (range n)))]
        (is (= 40 n))
        (is (< (Math/abs (- mean (aget ^doubles (:mean s) c))) 1e-12))
        (is (< (Math/abs (- p-any (aget ^doubles (:p-any s) c))) 1e-12))
        (is (= (double (nth sorted (quot n 10))) (aget ^doubles (:lo s) c)))
        (is (= (double (nth sorted (quot (* 9 n) 10))) (aget ^doubles (:hi s) c)))
        (is (every? #(>= (aget arr %) 0.0) (range n)))))))


(deftest default-priors-are-bnm-like-and-recover-a-planted-neighbor-link
  (let [m (lat/create {:nodes [{:id "a" :level 0}]})]
    (is (= 0.5 (double (get-in m [:config :prior-weight]))))
    (is (= {:mu 0.8 :self-same 0.6 :self-cross 0.01
            :parent-same 0.05 :parent-cross 0.002
            :neighbor-same 0.03 :neighbor-cross 0.001}
           (get-in m [:config :share]))))
  (let [spec {:channels 1
              :nodes [{:id "src" :base [2.0]} {:id "dst" :base [0.25]}]
              :links [{:from "src" :to "dst" :decay 0.5 :matrix [[1.2]]}]}
        bins (:bins (hawkes/simulate spec 600 42))
        structure {:nodes [{:id "src" :level 0}
                           {:id "dst" :level 0 :neighbors ["src"]}]}
        m (reduce (fn [m t] (lat/observe! m t (nth bins t)))
                  (lat/create structure {:channels 1}) (range 600))]
    (is (> (lat/source-weight m "dst" "src" 0 0) 0.01))
    (is (< (aget ^doubles (:lam (lat/node m "dst")) 0) 2.0))))


(defn- arr-vec [^doubles a]
  (mapv #(aget a (long %)) (range (alength a))))

(defn- stream-run
  "Observe a one-node one-channel stream for all bins, scoring 10/90
  coverage from forecasts on eval bins [start, end)."
  [stream {:keys [start end seed] :or {seed 1}}]
  (let [m0 (lat/create {:nodes [{:id "a" :level 0}]}
                       {:channels 1 :alpha-l1 1.0 :prior-normalize :kind
                        :disp-update :adaptive-rate :disp-rate 0.2
                        :forecast-mode :per-channel})
        n (count stream)
        res
        (loop [t 0 m m0 covered 0 rows 0 psum 0.0 ypos 0.0]
          (if (< t n)
            (let [yv (double (nth stream t))
                  eval? (and (>= t start) (< t end))
                  f (when eval? (get (lat/forecast m {:sims 64 :seed (+ (long seed) t)}) "a"))
                  ^doubles lo (:lo f)
                  ^doubles hi (:hi f)
                  ^doubles pa (:p-any f)
                  cov (if eval?
                        (let [l (aget lo 0) h (aget hi 0)]
                          (if (and (<= l yv) (<= yv h)) 1.0 0.0))
                        0.0)
                  pv (if eval? (aget pa 0) 0.0)
                  yp (if (> yv 0.0) 1.0 0.0)
                  y (double-array [yv])
                  m2 (lat/observe! m t {"a" y})]
              (recur (inc t) m2
                     (+ covered (if eval? cov 0.0))
                     (+ rows (if eval? 1 0))
                     (+ psum (if eval? pv 0.0))
                     (+ ypos (if eval? yp 0.0))))
            {:model m :coverage (/ covered (max 1 rows))
             :rows rows :mean-p (/ psum (max 1 rows))
             :mean-pos (/ ypos (max 1 rows))}))]
    res))

(defn- make-stream [kind n seed]
  (let [g (m/rng seed)]
    (case kind
      :poisson (vec (repeatedly n #(double (m/poisson! g 2.0))))
      :overdispersed (vec (repeatedly n #(double (m/neg-binomial! g 2.0 4.0))))
      :underdispersed
      (vec (repeatedly n
                       #(double (loop [i 0 s 0]
                                  (if (< i 8)
                                    (recur (inc i) (if (< (m/next-double! g) 0.25) (inc s) s))
                                    s)))))
      :fractional (vec (repeatedly n #(* 0.25 (double (m/poisson! g 1.2))))))))

(deftest dispersion-and-coverage-calibration-hits-nominal-on-synthetic-streams
  (doseq [[kind nominal-range] [[:poisson [0.74 0.86]]
                                [:overdispersed [0.72 0.88]]
                                [:underdispersed [0.72 0.88]]]]
    (testing (str (name kind) " stream coverage near nominal")
      (let [{:keys [model coverage rows]} (stream-run (make-stream kind 600 101)
                                                      {:start 300 :end 600 :seed 7})
            ^doubles disp (:disp (lat/node model "a"))]
        (is (= 300 rows))
        (is (<= (first nominal-range) coverage (second nominal-range))
            (str (name kind) " coverage " coverage " range " nominal-range))
        (case kind
          :overdispersed (is (> (aget disp 0) 2.0)
                             (str "overdispersed learned disp " (aget disp 0)))
          :underdispersed (is (< (aget disp 0) 0.85)
                              (str "underdispersed learned disp " (aget disp 0)))
          :poisson (is (< 0.5 (aget disp 0) 1.8)
                       (str "poisson learned disp " (aget disp 0))))))))

(deftest fractional-stream-calibrates-exceedance-and-coverage
  (let [{:keys [model coverage mean-p mean-pos]} (stream-run (make-stream :fractional 700 303)
                                                              {:start 350 :end 700 :seed 9})
        ^doubles frac (:frac (lat/node model "a"))
        ^doubles cal-n (:cal-n (lat/node model "a"))]
    (is (= 1.0 (aget frac 0)) "fractional observations select the continuous branch")
    (is (pos? (reduce + (arr-vec cal-n))) "outcome exceedance table is learned")
    (is (< (Math/abs (- mean-p mean-pos)) 0.12)
        (str "calibrated P(y>0) " mean-p " vs empirical " mean-pos))
    (is (<= 0.70 coverage 0.88) (str "fractional coverage " coverage))))

(deftest coverage-calibration-is-outcome-driven-not-feedback-from-forecasts
  (let [stream (make-stream :poisson 160 404)
        m0 (lat/create {:nodes [{:id "a" :level 0}]}
                       {:channels 1 :forecast-mode :per-channel})
        run (fn [with-forecasts?]
              (loop [t 0 m m0]
                (if (< t (count stream))
                  (do
                    (when with-forecasts?
                      (lat/forecast m {:sims 32 :seed (+ 11 t) :samples? true}))
                    (lat/observe! m t {"a" (double-array [(double (nth stream t))])})
                    (recur (inc t) m))
                  m)))
        m-a (run true)
        m-b (run false)
        node-a (lat/node m-a "a")
        node-b (lat/node m-b "a")]
    (is (= (arr-vec (:disp node-a)) (arr-vec (:disp node-b)))
        "forecast calls do not alter dispersion learning")
    (is (= (arr-vec (:res-hist node-a)) (arr-vec (:res-hist node-b)))
        "forecast calls do not alter outcome residual quantiles")
    (is (= (arr-vec (:cal-n node-a)) (arr-vec (:cal-n node-b))))
    (is (= (arr-vec (:cal-pos node-a)) (arr-vec (:cal-pos node-b))))
    (let [fa1 (get (lat/forecast m-a {:sims 32 :seed 1 :samples? true}) "a")
          fa2 (get (lat/forecast m-a {:sims 64 :seed 99 :samples? true}) "a")
          fb (get (lat/forecast m-b {:sims 32 :seed 1}) "a")]
      (is (= (arr-vec (:lo fa1)) (arr-vec (:lo fa2)) (arr-vec (:lo fb)))
          "calibrated 10/90 bounds do not depend on forecast seed or samples")
      (is (= (arr-vec (:hi fa1)) (arr-vec (:hi fa2)) (arr-vec (:hi fb))))
      (is (= (arr-vec (:lo fa1)) (arr-vec (:lo fb))))
      (is (pos? (count (:samples fa1)))))))

(deftest stage2b-config-validation
  (let [m {:nodes [{:id "a" :level 0}]}]
    (doseq [bad [{:disp-rate -0.1} {:disp-rate 1.5}
                 {:disp-rate-min 0.0} {:disp-rate-min 0.5 :disp-rate 0.1}
                 {:disp-min 0.0} {:disp-min 2.0 :disp-max 1.0}
                 {:calib-edges []} {:calib-edges [0.5 0.4 1.0]}
                 {:calib-edges [0.5 0.9]} {:calib-edges [0.0 1.2]}
                 {:calib-shrink -1.0} {:calib-forget 0.0}
                 {:cov-bins 1} {:cov-bins 2.5}
                 {:cov-lo 1.0 :cov-hi 0.0} {:cov-forget 0.0}
                 {:cov-qlo 0.5 :cov-qhi 0.4} {:cov-qlo 0.0}
                 {:cov-min -1.0}
                 {:shock nil} {:shock {:sd -0.1}} {:shock {:sd 0.2 :volume 0}}
                 {:level-noise -0.1}]]
      (is (thrown? Exception (lat/create m bad))
          (str "bad stage 2B config should be rejected: " bad)))))


(deftest constant-rate-dispersion-is-about-the-issued-rate
  (let [ids ["a" "b"]
        observed (fn [threshold unit opts]
                   (let [m0 (lat/create {:nodes [{:id "a" :level 0 :neighbors ["b"]}
                                                 {:id "b" :level 0 :neighbors ["a"]}]}
                                        (cfg {:channels 2 :max-branching 0.3 :alpha-l1 0.0
                                              :share {:mu 0.05 :self-same 0.05 :self-cross 0.005
                                                      :parent-same 0.05 :parent-cross 0.005
                                                      :neighbor-same 0.8 :neighbor-cross 0.02}
                                              :disp-update :constant-rate :disp-rate 0.1
                                              :sparse-pure-threshold threshold}))
                         g (m/rng 123)
                         counts (fn [] (into {} (for [id ids]
                                                  [id (double-array [(* unit (m/poisson! g 20.0))
                                                                     (* unit (m/poisson! g 1.0))])])))
                         opts (assoc opts :unit unit)
                         burst (into {} (for [id ids] [id (double-array [(* unit 60.0) (* unit 6.0)])]))
                         m (reduce #(lat/observe! %1 %2 (counts) opts) m0 (range 159))
                         m (lat/observe! m 159 burst opts)
                         issued (update-vals (lat/predict-rates m) vec)
                         before (mapv #(vec (:disp (lat/node m %))) ids)
                         y [(* unit 34.0) (* unit 3.0)]
                         after (lat/observe! m 160 (into {} (for [id ids] [id (double-array y)])) opts)]
                     (doseq [[id disp] (map vector ids before)
                             :let [node (lat/node after id)]]
                       (is (= (issued id) (vec (:calib-pred node))))
                       (is (< (* 5.0 unit) (- (aget ^doubles (:lam node) 0) (first (issued id))))
                           "after a burst it learns with a much higher rate than it issued")
                       (is (= (map (fn [d l y] (Math/max unit (+ (* (- 1.0 0.1) d)
                                                                 (* 0.1 (/ (* (- y l) (- y l)) (Math/max unit l))))))
                                   disp (issued id) y)
                              (vec (:disp node)))))
                     (mapv #(vec (:disp (lat/node after %))) ids)))]
    (doseq [unit [1.0 0.5]
            :let [dense (observed 16 unit {})]]
      (testing "with the pure and the native kernels of a sparse observation too"
        (is (= dense (observed 16 unit {:active ids}) (observed 0 unit {:active ids})))))))

(deftest calibration-uses-projected-issued-rates
  (let [struct {:nodes [{:id "a" :level 0 :neighbors ["b"]}
                        {:id "b" :level 0 :neighbors ["a"]}]}
        m0 (lat/create struct (cfg {:channels 2 :max-branching 0.3 :alpha-l1 0.0
                                    :share {:mu 0.05 :self-same 0.05 :self-cross 0.005
                                            :parent-same 0.05 :parent-cross 0.005
                                            :neighbor-same 0.8 :neighbor-cross 0.02}}))
        g (m/rng 123)
        obs-bin (fn []
                  {"a" (double-array [(double (m/poisson! g 20.0))
                                      (double (m/poisson! g 1.0))])
                   "b" (double-array [(double (m/poisson! g 20.0))
                                      (double (m/poisson! g 1.0))])})
        m (reduce (fn [m t] (lat/observe! m t (obs-bin))) m0 (range 160))
        rates (lat/predict-rates m)
        ^doubles pa (get rates "a")
        ^doubles ua (:lam (lat/node m "a"))
        diff (max (Math/abs (- (aget pa 0) (aget ua 0)))
                  (Math/abs (- (aget pa 1) (aget ua 1))))]
    (is (> diff 0.05) (str "projection should differ for test, diff " diff))
    (let [^doubles disp (:disp (lat/node m "a"))
          prev-disp (aget disp 0)
          prev-disp1 (aget disp 1)
          before-rates (lat/predict-rates m)
          ^doubles before-a (get before-rates "a")
          yb (double-array [20.0 1.0])
          m2 (lat/observe! m 160 {"a" yb "b" yb})
          nd (lat/node m2 "a")
          ^doubles pred (:calib-pred nd)
          ^doubles after-lam (:lam nd)]
      (is (< (Math/abs (- (aget pred 0) (aget before-a 0))) 1e-9)
          "calibration prediction is the projected issued rate")
      (is (> (Math/abs (- (aget after-lam 0) (aget before-a 0))) 0.01)
          "the unprojected :lam differs on this case")
      (let [eta (max 0.005 (min 0.2 (/ 1.0 (+ 10.0 (* 0.25 161.0)))))
            dev (- 20.0 (aget before-a 0))
            dep (/ (* dev dev) (aget before-a 0))
            expected (+ (* (- 1.0 eta) prev-disp) (* eta dep))]
        (is (< (Math/abs (- (aget ^doubles (:disp nd) 0) expected)) 1e-9))
        (is (< (Math/abs (- (aget ^doubles (:disp nd) 1)
                             (+ (* (- 1.0 eta) prev-disp1)
                                (* eta (/ (Math/pow (- 1.0 (aget before-a 1)) 2.0)
                                          (aget before-a 1))))))
               1e-9))))
    ;; coverage remains near nominal on the projection-different stream
    (let [g2 (m/rng 321)
          obs-bin2 (fn []
                     {"a" (double-array [(double (m/poisson! g2 20.0))
                                         (double (m/poisson! g2 1.0))])
                      "b" (double-array [(double (m/poisson! g2 20.0))
                                         (double (m/poisson! g2 1.0))])})
          [m3 cov n]
          (loop [t 160 m m cov 0 n 0]
            (if (< t 360)
              (let [fc (lat/forecast m {:sims 64 :seed (+ 17 t)})
                    bin (obs-bin2)
                    c (reduce + (for [id ["a" "b"]]
                                  (let [^doubles y (get bin id)
                                        ^doubles lo (:lo (get fc id))
                                        ^doubles hi (:hi (get fc id))]
                                    (double (count (filter true?
                                                           (for [k (range 2)]
                                                             (and (>= (aget y k) (aget lo k))
                                                                  (<= (aget y k) (aget hi k))))))))))
                    m' (lat/observe! m t bin)]
                (recur (inc t) m' (+ cov c) (+ n 4)))
              [m cov n]))]
      (is (<= 0.70 (/ (double cov) (double n)) 0.90)
          (str "projection-stream coverage " (/ (double cov) (double n))))
      (is (map? (lat/forecast m3 {:sims 8}))))))


(defn- stage2c-run
  "Run one node on `stream` with `model0`. Returns mean Poisson log score;
  for a shifted stream (shift-at, post-mean) also returns the first index
  where three consecutive point predictions are within 25% of post-mean."
  [model0 stream shift-at post-mean]
  (loop [t 0 m model0 logsum 0.0 streak 0 recover nil]
    (if (< t (count stream))
      (let [yv (double (nth stream t))
            pred (Math/max 1e-9 (aget ^doubles (get (lat/predict-rates m) "dst") 0))
            ls (+ pred (- (* yv (Math/log pred))) (m/log-gamma (+ 1.0 yv)))
            good? (and shift-at (>= t shift-at)
                       (<= (* 0.75 post-mean) pred (* 1.25 post-mean)))
            streak' (if good? (inc streak) 0)
            rec (if (and shift-at (nil? recover) (>= streak' 3))
                  (- (- t 2) shift-at) recover)
            m2 (lat/observe! m t {"dst" (double-array [yv])})]
        (recur (inc t) m2 (+ logsum ls) streak' rec))
      {:recovery recover :log (/ logsum (double (count stream)))})))

(deftest stage2c-defaults-adapt-changepoints-without-stationary-regression
  (let [m0 (lat/create {:nodes [{:id "dst" :level 0}]} {:channels 1})
        cfg (:config m0)]
    (is (= 0.96 (double (:level-discount cfg))))
    (is (true? (:cusum-enabled cfg)))
    (is (= 4.5 (double (:cusum-h cfg))))
    (is (= 0.98 (double (:cusum-forget cfg))))
    (is (= 1.0 (double (:cusum-disp-power cfg))))
    (is (= 0.3 (double (:cusum-level-discount cfg)))))
  (let [struct {:nodes [{:id "dst" :level 0}]}
        old-cfg {:channels 1 :level-discount 0.95 :cusum-enabled false
                 :cusum-h 8.0 :cusum-forget 0.85 :cusum-level-discount 0.3
                 :cusum-decay 0.85 :cusum-disp-power 1.0
                 :alpha-l1 1.0 :prior-normalize :kind
                 :disp-update :adaptive-rate :disp-rate 0.2}
        stat-stream (fn [seed]
                      (let [g (m/rng (+ 9000 seed))]
                        (vec (repeatedly 500 #(double (m/poisson! g 2.0))))))
        stat (fn [cfg]
               (/ (reduce + (for [seed (range 4)]
                              (:log (stage2c-run (lat/create struct cfg)
                                                 (stat-stream seed) nil nil))))
                  (double 4)))
        new-cfg {:channels 1 :alpha-l1 1.0 :prior-normalize :kind
                 :disp-update :adaptive-rate :disp-rate 0.2}
        log-new (stat new-cfg)
        log-old (stat old-cfg)
        g (m/rng 90210)
        pre 400 post 300
        shift-stream (vec (concat (repeatedly pre #(double (m/poisson! g 1.5)))
                                  (repeatedly post #(double (m/poisson! g 5.0)))))
        r-new (:recovery (stage2c-run (lat/create struct new-cfg)
                                      shift-stream pre 5.0))
        r-old (:recovery (stage2c-run (lat/create struct old-cfg)
                                      shift-stream pre 5.0))]
    (is (<= log-new (+ log-old 1e-6))
        (str "default stationary log " log-new " vs old " log-old))
    (is (some? r-new))
    (is (some? r-old))
    (is (< (long r-new) (long r-old))
        (str "default recovery " r-new " vs old " r-old))))


(deftest issued-rates-match-predict-rates-with-parent-blend-and-sparse
  (let [struct {:nodes [{:id "c1" :level 0}
                        {:id "c2" :level 0}
                        {:id "p" :level 1 :children ["c1" "c2"]}]}
        m0 (lat/create struct (cfg {:channels 1 :cusum-enabled false}))
        g (m/rng 44)
        mk (fn []
             {"c1" (double-array [(double (m/poisson! g 3.0))])
              "c2" (double-array [(double (m/poisson! g 2.0))])
              "p" (double-array [(double (m/poisson! g 4.0))])})
        m (reduce (fn [md t] (lat/observe! md t (mk))) m0 (range 80))
        pre (lat/predict-rates m)
        bin (mk)
        m2 (lat/observe! m 80 bin)
        pre2 (lat/predict-rates m2)
        ids ["c1" "c2" "p"]]
    (doseq [id ids]
      (let [^doubles got (:calib-pred (lat/node m2 id))
            ^doubles want (get pre id)]
        (is (< (Math/abs (- (aget got 0) (aget want 0))) 1e-12)
            (str "dense issued rate matches predict-rates for " id))))
    (let [bin2 (mk)
          m-sparse (lat/observe! m2 81 bin2 {:active ["p"]})]
      (is (every? (fn [id]
                    (let [^doubles got (:calib-pred (lat/node m-sparse id))
                          ^doubles all (get pre2 id)]
                      (and (< (Math/abs (- (aget got 0) (aget all 0))) 1e-12)
                           (>= (aget got 0) 0.0))))
                  ids)))))


(deftest multi-step-forecast-default-equality-paths-and-validation
  (let [m0 (lat/create {:nodes [{:id "a" :level 0}]} {:channels 2})
        g (m/rng 31)
        bins (vec (for [t (range 80)]
                    (let [a (double-array 2)]
                      (aset a 0 (double (m/poisson! g (if (< t 40) 2.0 3.0))))
                      (aset a 1 (double (m/poisson! g 1.5)))
                      a)))
        m (reduce (fn [mm t] (lat/observe! mm t {"a" (nth bins t)})) m0 (range 80))
        f-one (lat/forecast m {:sims 48 :seed 7 :samples? true})
        f-h1 (lat/forecast m {:sims 48 :seed 7 :horizon 1 :samples? true})
        f-a (lat/forecast m {:sims 48 :seed 11 :horizon 4 :samples? true :paths? true})
        f-b (lat/forecast m {:sims 48 :seed 11 :horizon 4 :samples? true :paths? true})
        f-c (lat/forecast m {:sims 48 :seed 12 :horizon 4 :samples? true :paths? true})
        a-map (get f-a "a")
        b-map (get f-b "a")
        ^objects paths (:paths a-map)
        ^objects totals (:samples a-map)]
    (is (= (vec (:mean (get f-one "a"))) (vec (:mean (get f-h1 "a")))))
    (is (= (vec (:lo (get f-one "a"))) (vec (:lo (get f-h1 "a")))))
    (is (= (vec (:hi (get f-one "a"))) (vec (:hi (get f-h1 "a")))))
    (is (every? true? (map (fn [^doubles x ^doubles y] (java.util.Arrays/equals x y))
                           (:samples (get f-one "a")) (:samples (get f-h1 "a")))))
    (is (= (vec (:mean a-map)) (vec (:mean b-map))) "same seed deterministic horizon>1")
    (doseq [c (range 2)]
      (let [^doubles pa (nth paths c)
            ^doubles ta (nth totals c)
            n (* 48 4)]
        (is (= n (alength pa)))
        (is (= 48 (alength ta)))
        (dotimes [s 48]
          (let [sum (loop [t 0 acc 0.0]
                      (if (< t 4)
                        (recur (inc t) (+ acc (aget pa (+ (* s 4) t))))
                        acc))]
            (is (< (Math/abs (- sum (aget ta s))) 1e-9)
                (str "path sum equals total sample c=" c " sim=" s))))
        (let [sum (loop [s 0 acc 0.0] (if (< s 48) (recur (inc s) (+ acc (aget ta s))) acc))
              mean (/ sum 48.0)
              any (loop [s 0 cnt 0] (if (< s 48) (recur (inc s) (if (pos? (aget ta s)) (inc cnt) cnt)) cnt))
              sorted (java.util.Arrays/copyOf ta 48)]
          (java.util.Arrays/sort sorted)
          (is (< (Math/abs (- mean (aget ^doubles (:mean a-map) c))) 1e-9))
          (is (< (Math/abs (- (/ (double any) 48.0) (aget ^doubles (:p-any a-map) c))) 1e-9))
          (is (= (aget sorted (quot 48 10)) (aget ^doubles (:lo a-map) c)))
          (is (= (aget sorted (quot (* 9 48) 10)) (aget ^doubles (:hi a-map) c)))
          (is (<= (aget ^doubles (:lo a-map) c) (aget ^doubles (:hi a-map) c)))))
      (is (not= (vec (:mean a-map)) (vec (:mean (get f-c "a")))) "different seed differs"))
    (doseq [bad [{:horizon 0} {:horizon -2} {:horizon 1.5}
                 {:shock "nope"} {:shock {:sd -0.1}} {:shock {:sd 0.2 :volume 0}}
                 {:level-noise -0.1}]]
      (is (thrown? Exception (lat/forecast m (merge {:sims 8} bad)))
          (str "bad multi-step forecast option " bad)))
    (is (thrown? Exception (lat/forecast m {:sims 8 :horizon 2 :nodes ["nope"]})))))

(deftest multi-step-forecast-hierarchy-shock-noise-and-synthetic-coverage
  (let [struct {:nodes [{:id "c1" :level 0}
                        {:id "c2" :level 0}
                        {:id "p" :level 1 :children ["c1" "c2"]}]}
        g0 (m/rng 55)
        mkbin (fn []
                (let [c1v (double (m/poisson! g0 2.0))
                      c2v (double (m/poisson! g0 1.0))
                      pv (+ c1v (double (m/poisson! g0 1.0)))]
                  {"c1" (double-array [c1v])
                   "c2" (double-array [c2v])
                   "p" (double-array [pv])}))
        m (reduce (fn [mm t] (lat/observe! mm t (mkbin)))
                  (lat/create struct {:channels 1}) (range 60))
        f (lat/forecast m {:sims 32 :seed 3 :horizon 3 :nodes ["p"] :samples? true :paths? true})]
    (is (= #{"p"} (set (keys f))))
    (is (= 1 (count (:paths (get f "p")))))
    (is (= (* 32 3) (alength ^doubles (first (:paths (get f "p"))))))
    (is (every? #(every? (fn [v] (and (>= (double v) 0.0) (< (Math/abs (double v)) 1e30)))
                        (vec %))
                (:paths (get f "p")))))
  ;; one-node synthetic multi-step coverage, shocks/level noise widen intervals
  (let [g (m/rng 9)
        bins (vec (repeatedly 600 #(double (m/poisson! g 2.0))))
        train (fn [cfg]
                (reduce (fn [mm t]
                          (lat/observe! mm t {"a" (double-array [(nth bins t)])}))
                        (lat/create {:nodes [{:id "a" :level 0}]}
                                    (merge {:channels 1 :forecast-mode :per-channel} cfg))
                        (range 300)))
        m (train {})
        m-shock (train {:shock {:sd 0.4 :volume 20.0}})
        m-noise (train {:level-noise 2.0})
        f0 (get (lat/forecast m {:sims 96 :seed 4 :horizon 5 :samples? true}) "a")
        f-shock (get (lat/forecast m-shock {:sims 96 :seed 4 :horizon 5}) "a")
        f-noise (get (lat/forecast m-noise {:sims 96 :seed 4 :horizon 5 :samples? true}) "a")
        width (fn [fm] (- (aget ^doubles (:hi fm) 0) (aget ^doubles (:lo fm) 0)))
        variance (fn [fm]
                   (let [^doubles ta (first (:samples fm))
                         n (alength ta)
                         mean (/ (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget ta i))) s))
                                 (double n))]
                     (/ (loop [i 0 s 0.0]
                          (if (< i n)
                            (let [d (- (aget ta i) mean)]
                              (recur (inc i) (+ s (* d d))))
                            s))
                        (double n))))
        covres
        (loop [t 300 mm m cov 0 n 0]
          (if (< t 600)
            (let [fc (get (lat/forecast mm {:sims 64 :seed t :horizon 5}) "a")
                  ^doubles lo (:lo fc)
                  ^doubles hi (:hi fc)
                  inside (if (and (<= (aget lo 0) (reduce + (subvec bins t (+ t 5))))
                                   (<= (reduce + (subvec bins t (+ t 5))) (aget hi 0)))
                           1 0)
                  mm2 (reduce (fn [mx k]
                                (lat/observe! mx (+ t k)
                                              {"a" (double-array [(nth bins (+ t k))])}))
                              mm (range 5))]
              (recur (+ t 5) mm2 (+ cov inside) (inc n)))
            {:cov (/ (double cov) (double n)) :n n}))]
    (is (> (double (width f-shock)) (* 1.2 (double (width f0))))
        (str "shock widens period range " (width f-shock) " vs " (width f0)))
    (is (> (double (variance f-noise)) (* 1.05 (double (variance f0))))
        (str "level noise raises period variance " (variance f-noise) " vs " (variance f0)))
    (is (<= 0.72 (:cov covres) 0.92) (str "multi-step coverage " covres))))


(deftest multi-step-forecast-subset-includes-non-descendant-sources
  ;; subset forecasting a leaf must include its parent/neighbor sources
  ;; (transitively), not just its descendants.
  (let [struct {:nodes [{:id "p" :level 1 :children ["c"]}
                        {:id "c" :level 0 :neighbors ["n"]}
                        {:id "n" :level 0 :neighbors ["c"]}]}
        g0 (m/rng 123)
        mkbin (fn []
                (let [cv (double (m/poisson! g0 1.5))
                      nv (double (m/poisson! g0 2.0))
                      pv (+ cv (double (m/poisson! g0 0.8)))]
                  {"c" (double-array [cv])
                   "n" (double-array [nv])
                   "p" (double-array [pv])}))
        m (reduce (fn [mm t] (lat/observe! mm t (mkbin)))
                  (lat/create struct {:channels 1}) (range 50))
        fc (lat/forecast m {:sims 24 :seed 5 :horizon 3 :nodes ["c"]
                            :samples? true :paths? true})
        fc-one (lat/forecast m {:sims 24 :seed 5 :nodes ["c"]})
        fc-full (lat/forecast m {:sims 24 :seed 5 :horizon 3 :nodes ["c" "n" "p"]})
        finite? (fn [x] (and (double? x) (>= (double x) 0.0) (< (double x) 1e30)))
        c-map (get fc "c")]
    (is (= #{"c"} (set (keys fc))))
    (is (= #{"c" "n" "p"} (set (keys fc-full))))
    (is (contains? fc-full "c"))
    (is (every? finite? (vec (:mean c-map))))
    (is (every? finite? (vec (:lo c-map))))
    (is (every? finite? (vec (:hi c-map))))
    (is (= (* 24 3) (alength ^doubles (first (:paths c-map)))))
    (is (= 24 (alength ^doubles (first (:samples c-map)))))
    (is (every? finite? (vec (:mean (get fc-one "c")))))
    ;; subset and full forecasts both succeed; draws differ because the RNG
    ;; stream order depends on which nodes are simulated (documented).
    (is (= #{"c" "p" "n"} (set (keys (lat/forecast m {:sims 8 :seed 2 :horizon 2})))))
    (is (every? finite? (vec (:mean (get (lat/forecast m {:sims 24 :seed 5 :horizon 3 :nodes ["p"]}) "p")))))))

(deftest restructure-link-retention-and-pool-reuse
  (let [s0 {:nodes [{:id "p" :kind :country :level 1 :children ["c1"]}
                    {:id "c1" :kind :country :level 0}]}
        m0 (reduce (fn [m t]
                     (lat/observe! m t {"p" (double-array [(+ 1.0 (double (mod t 3)))])
                                        "c1" (double-array [(double (mod t 2))])}))
                   (lat/create s0 {:channels 1}) (range 30))
        pool (lat/learn-pool m0)
        s1 {:nodes [{:id "p" :kind :country :level 1 :children ["c1" "c2"]}
                    {:id "c1" :kind :country :level 0}
                    {:id "c2" :kind :country :level 0 :neighbors ["c1"]}]}
        m1 (lat/restructure m0 s1)
        p1 (lat/node m1 "p")
        c1 (lat/node m1 "c1")
        c2 (lat/node m1 "c2")]
    (is (= ["c1" "c2"] (vec (:children p1))) "new child link retained")
    (is (= ["p"] (vec (:parents c1))))
    (is (= ["p"] (vec (:parents c2))))
    (is (= ["c1"] (vec (:neighbors c2))))
    (is (= #{"p"} (set (keep #(when (= :parent (second %)) (first %))
                             (map vector (:sources c2) (:kinds c2))))))
    (is (every? zero? (vec (:sa c2))))
    (is (= (arr-vec (:mu-share (lat/node (lat/create s1 {:channels 1} pool) "c2")))
           (arr-vec (:mu-share c2)))
        "surviving/new nodes get pooled priors when pooling is on")
    ;; pooling false reuses the old pool rather than recomputing it
    (let [m-pool (lat/create s0 {:channels 1 :pooling false} pool)
          m-np (lat/restructure m-pool s1)
          want (arr-vec (:mu-share (lat/node (lat/create s1 {:channels 1} pool) "c2")))]
      (is (identical? pool (:pool m-np)))
      (is (= want (arr-vec (:mu-share (lat/node m-np "c2"))))))))

(deftest node-kind-resolution-and-pool-roundtrip
  (is (= :default (:kind (lat/node (lat/create {:nodes [{:id "otherwise" :level 0}]}
                                             {:channels 1})
                                 "otherwise")))
      "unkinded nodes get the generic :default kind")
  (is (every? #(= :default (:kind (lat/node (lat/create {:nodes [{:id % :level 0}]} {:channels 1}) %)))
              ["r/asia" "s/western-asia" "USA|FRA" "USA:GOV" "USA.12" "USA:*" "world"])
      "core does not apply bnm id regexes")
  (is (= :custom (:kind (lat/node (lat/create {:nodes [{:id "x" :kind :custom :level 0}]}
                                             {:channels 1})
                                 "x"))))
  (let [m (lat/create {:nodes [{:id "USA" :level 0}]}
                      {:channels 1 :kind-fn (fn [id] (if (re-matches #"[A-Z]{3}" id) :country :other))})]
    (is (= :country (:kind (lat/node m "USA")))))
  (let [m (lat/create {:nodes [{:id "explicit" :kind :given :level 0}]}
                      {:channels 1 :kind-fn (constantly :ignored)})]
    (is (= :given (:kind (lat/node m "explicit")))
        "explicit :kind wins over :kind-fn"))
  (is (thrown? Exception (lat/create {:nodes [{:id "a" :level 0}]}
                                     {:channels 1 :kind-fn 42})))
  (let [struct (fn [] {:nodes [{:id "USA" :level 0 :neighbors ["FRA"]}
                               {:id "FRA" :level 0 :neighbors ["USA"]}]})
        g (m/rng 12)
        m (reduce (fn [mm t]
                    (let [a (double-array [(double (m/poisson! g 2.0))])
                          b (double-array [(double (m/poisson! g 1.0))])]
                      (lat/observe! mm t {"USA" a "FRA" b})))
                  (lat/create (struct) {:channels 1 :kind-fn (constantly :country)})
                  (range 40))
        pool (lat/learn-pool m)
        data (lat/pool->data pool)
        restored (lat/data->pool data)]
    (is (seq (:mu pool)))
    (is (seq (:shares pool)))
    (is (= (:mu pool) (:mu restored)))
    (is (= (set (keys (:shares pool))) (set (keys (:shares restored)))))
    (doseq [k (keys (:shares pool))]
      (is (= (vec (aget ^doubles (get (:shares pool) k)))
             (vec (aget ^doubles (get (:shares restored) k))))))
    (let [m2 (lat/create (struct) {:channels 1 :kind-fn (constantly :country)} pool)
          ^doubles mu-share (:mu-share (lat/node m2 "USA"))
          want (nth (get-in pool [:mu :country]) 0)]
      (is (true? (get-in m2 [:config :pooling])))
      (is (< (Math/abs (- (aget mu-share 0) (double want))) 1e-12))
      (let [^doubles prior (:prior (lat/node m2 "USA"))
            tot (loop [i 0 acc 0.0]
                  (if (< i (alength prior)) (recur (inc i) (+ acc (aget prior i))) acc))]
        (is (< (Math/abs (- tot (- 1.0 (aget mu-share 0)))) 1e-9))))))

(deftest learn-pool-ignores-quiet-nodes-and-restructure-uses-pool-for-new-nodes
  (let [g (m/rng 71)
        bins (vec (repeatedly 80 #(double (m/poisson! g 2.0))))
        train (fn [ids]
                (let [struct {:nodes (mapv (fn [id] {:id id :kind :country :level 0}) ids)}]
                  (reduce (fn [mm t]
                            (let [obs (into {} (for [id ids]
                                                 [id (double-array
                                                      [(if (= id "QUIET") 0.0 (nth bins t))])]))]
                              (lat/observe! mm t obs)))
                          (lat/create struct {:channels 1})
                          (range 80))))
        m-busy (train ["A1" "B2"])
        m-with-q (train ["A1" "B2" "QUIET"])
        pool-busy (lat/learn-pool m-busy)
        pool-q (lat/learn-pool m-with-q)]
    (is (= (:mu pool-busy) (:mu pool-q))
        "an all-zero quiet node contributes no evidence to pooled mu shares")
    (is (= (set (keys (:shares pool-busy))) (set (keys (:shares pool-q))))
        "quiet node does not add evidence to pooled source shares")
    (doseq [k (keys (:shares pool-busy))]
      (is (= (vec (aget ^doubles (get (:shares pool-busy) k)))
             (vec (aget ^doubles (get (:shares pool-q) k))))
          (str "quiet node does not change pooled share " k)))
    (let [new-struct {:nodes [{:id "A1" :kind :country :level 0 :neighbors ["B2"]}
                              {:id "B2" :kind :country :level 0 :neighbors ["A1"]}
                              {:id "NEW1" :kind :country :level 0 :neighbors ["A1" "B2"]}]}
          mr (lat/restructure m-busy new-struct)
          new-node (lat/node mr "NEW1")
          pool (lat/learn-pool m-busy)
          want-mu (vec (get-in pool [:mu :country]))]
      (is (= want-mu (arr-vec (:mu-share new-node)))
          "new node's baseline share comes from the learned kind pool")
      (is (zero? (aget ^doubles (:obs new-node) 0)))
      (is (zero? (aget ^doubles (:ybar new-node) 0)))
      (is (every? #(zero? (aget ^doubles (:res-total new-node) (long %))) (range 1)))
      (is (every? #(== 0.0 (aget ^doubles (:sa new-node) (long %)))
                  (range (alength ^doubles (:sa new-node)))))
      (is (every? #(== 0.0 (aget ^doubles (:ta new-node) (long %)))
                  (range (alength ^doubles (:ta new-node))))))))

(deftest restructure-carries-surviving-stats-links-and-drops-without-leakage
  (let [g (m/rng 99)
        mkbin (fn [t]
                (let [a (double (m/poisson! g 2.5))
                      b (double (m/poisson! g 1.5))
                      c (double (+ (m/poisson! g 1.0) (* 0.3 b)))]
                  {"A" (double-array [a])
                   "B" (double-array [b])
                   "C" (double-array [c])}))
        old-struct {:nodes [{:id "A" :kind :country :level 0 :neighbors ["C"]}
                            {:id "B" :kind :country :level 0 :neighbors ["C"]}
                            {:id "C" :kind :country :level 0 :neighbors ["A" "B"]}]}
        old (reduce (fn [mm t] (lat/observe! mm t (mkbin t)))
                    (lat/create old-struct {:channels 1 :pooling false})
                    (range 60))
        old-c (lat/node old "C")
        old-b (lat/node old "B")
        old-alpha (arr-vec (:alpha old-c))
        old-ta (arr-vec (:ta old-c))
        old-c-srcs (:sources old-c)
        old-c-idx (zipmap old-c-srcs (range))
        j-b-old (get old-c-idx "B")
        old-b-sa (arr-vec (:sa old-b))
        new-struct {:nodes [{:id "C" :kind :country :level 0 :neighbors ["B" "D"]}
                            {:id "B" :kind :country :level 0 :neighbors ["C"]}
                            {:id "D" :kind :country :level 0 :neighbors ["C"]}]}
        new (lat/restructure old new-struct)
        new-c (lat/node new "C")
        new-b (lat/node new "B")
        new-c-srcs (:sources new-c)
        new-c-idx (zipmap new-c-srcs (range))
        j-b-new (get new-c-idx "B")
        sc (* 2 1) ; scales * channels
        k-old (long (:k old-c))
        k-new (long (:k new-c))
        block (fn [^doubles arr ^long k ^long j]
                (vec (for [c (range 1) q (range sc)]
                       (aget arr (+ (* c k sc) (* j sc) q)))))]
    (testing "structure links are rebuilt from the new structure"
      (is (= ["B" "D"] (vec (:neighbors new-c))))
      (is (= ["C" "B" "D"] (vec (:sources new-c))))
      (is (= [:self :neighbor :neighbor] (vec (:kinds new-c))))
      (is (= ["C"] (vec (:neighbors new-b)))))
    (testing "surviving source blocks and node stats carry"
      (is (= (block ^doubles (:alpha old-c) k-old j-b-old)
             (block ^doubles (:alpha new-c) k-new j-b-new)))
      (is (= (block ^doubles (:sa old-c) k-old j-b-old)
             (block ^doubles (:sa new-c) k-new j-b-new)))
      (is (= (block ^doubles (:ta old-c) k-old j-b-old)
             (block ^doubles (:ta new-c) k-new j-b-new)))
      (is (= (arr-vec (:h old-b)) (arr-vec (:h new-b))))
      (is (= (arr-vec (:ybar old-b)) (arr-vec (:ybar new-b))))
      (is (= (arr-vec (:disp old-b)) (arr-vec (:disp new-b))))
      (is (= (arr-vec (:res-hist old-b)) (arr-vec (:res-hist new-b))))
      (is (= (arr-vec (:cal-n old-b)) (arr-vec (:cal-n new-b))))
      (is (= (arr-vec (:sa old-b)) old-b-sa)))
    (testing "dropped sources and new sources do not inherit old blocks"
      (is (not (contains? new-c-idx "A")))
      (let [j-d (get new-c-idx "D")
            ^doubles sa-new (:sa new-c)
            ^doubles ta-new (:ta new-c)]
        (doseq [c (range 1) q (range sc)]
          (is (zero? (aget sa-new (+ (* c k-new sc) (* j-d sc) q))))
          (is (zero? (aget ta-new (+ (* j-d sc) q))))))
      (let [new-node-d (lat/node new "D")]
        (is (zero? (aget ^doubles (:obs new-node-d) 0)))
        (is (zero? (aget ^doubles (:ybar new-node-d) 0)))
        (is (every? #(== 1.0 (aget ^doubles (:disp new-node-d) (long %))) (range 1)))
        (is (every? #(zero? (aget ^doubles (:res-total new-node-d) (long %))) (range 1))))
      (is (nil? (lat/node new "A")) "dropped node is absent from restructured model"))
    (testing "old model arrays are not mutated by restructure"
      (is (= old-alpha (arr-vec (:alpha old-c))))
      (is (= old-ta (arr-vec (:ta old-c)))))
    (testing "restructure back after removal does not resurrect earlier stats"
      (let [mid (lat/restructure new {:nodes [{:id "C" :kind :country :level 0}]})
            back (lat/restructure mid old-struct)]
        (is (zero? (aget ^doubles (:obs (lat/node back "A")) 0)))
        (is (zero? (aget ^doubles (:ybar (lat/node back "A")) 0)))))))

(deftest fast-forecast-paths-are-bit-deterministic-and-read-only
  (let [st {:nodes [{:id "c" :kind :country :level 1 :children ["a" "b"]}
                    {:id "a" :kind :dyad :level 0 :parents ["c"] :neighbors ["b"]}
                    {:id "b" :kind :dyad :level 0 :parents ["c"] :neighbors ["a"]}]}
        m0 (lat/create st (cfg {:channels 2 :cusum-enabled true}))
        bins (vec (for [t (range 40)]
                    {"a" (double-array [(double (mod t 3)) (+ 0.25 (* 0.5 (mod t 4)))])
                     "b" (double-array [(double (mod (+ t 1) 2)) (+ 0.1 (* 0.25 (mod (+ t 2) 3)))])
                     "c" (double-array [(double (mod (+ t 2) 4)) (+ 0.5 (* 0.5 (mod t 3)))])}))
        m (reduce (fn [mm t] (lat/observe! mm t (nth bins t))) m0 (range 40))
        snap (fn [model]
               (vec (for [node (:nodes model)]
                      [(:id node)
                       (vec (for [k [:h :ybar :mu :alpha :sa :ta :disp :cal-n :cal-pos
                                    :calib-pred :res-hist :res-scale :res-total]]
                              (let [^doubles a (get node k)]
                                (vec (map #(Double/doubleToLongBits (aget a %))
                                          (range (alength a)))))))])))
        before (snap m)
        eq-bits (fn [^doubles x ^doubles y]
                  (and (= (alength x) (alength y))
                       (every? true? (map #(= (Double/doubleToLongBits (aget x %))
                                              (Double/doubleToLongBits (aget y %)))
                                          (range (alength x))))))
        f1 (lat/forecast m {:sims 32 :seed 5 :horizon 4 :samples? true :paths? true})
        f2 (lat/forecast m {:sims 32 :seed 5 :horizon 4 :samples? true :paths? true})
        g1 (lat/forecast m {:sims 16 :seed 5 :nodes ["a"]})
        g2 (lat/forecast m {:sims 16 :seed 5 :nodes ["a"]})]
    (is (= before (snap m)) "forecast does not mutate node state")
    (doseq [id ["a" "b" "c"]]
      (let [x (get f1 id) y (get f2 id)]
        (doseq [k [:mean :p-any :lo :hi]]
          (is (eq-bits (get x k) (get y k)) (str id " " k)))
        (doseq [c (range 2)]
          (is (eq-bits (nth (:samples x) c) (nth (:samples y) c)) (str id " samples " c))
          (is (eq-bits (nth (:paths x) c) (nth (:paths y) c)) (str id " paths " c)))))
    (doseq [k [:mean :p-any :lo :hi]]
      (is (eq-bits (get-in g1 ["a" k]) (get-in g2 ["a" k])) (str "one-step " k)))))

(deftest restructure-carries-issued-prediction-array
  (let [st {:nodes [{:id "a" :kind :dyad :level 0}]}
        m0 (lat/create st (cfg {:channels 2}))
        m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array [(double t) (+ 0.5 (double t))])}))
                  m0 (range 6))
        ^doubles before (:calib-pred (lat/node m "a"))
        m2 (lat/restructure m st)
        ^doubles after (:calib-pred (lat/node m2 "a"))]
    (is (= (vec (map #(Double/doubleToLongBits (aget before %)) (range 2)))
           (vec (map #(Double/doubleToLongBits (aget after %)) (range 2)))))))

(defn- sparse-state-bits [m]
  (let [dkeys [:mu :alpha :smu :tmu :h :ybar :lam-own :lam :lam-ch :chsum
               :calib-pred :obs :frac :disp :cal-n :cal-pos :cal-scale
               :cusum-pos :cusum-neg :regime-strength :res-hist :res-scale
               :res-total :kappa :sk :tk :loss-own :loss-ch]
        lkeys [:regime-flag :regime-last]]
    (mapv (fn [node]
            (into {}
                  (for [k (concat dkeys lkeys)]
                    [k (some-> (get node k) vec)])))
          (:nodes m))))

(deftest sparse-observe-pure-native-and-cache-agree
  (let [structure {:nodes [{:id "p" :level 2}
                           {:id "c1" :level 0 :parents ["p"]}
                           {:id "c2" :level 0 :parents ["p"]}]}
        config (cfg {:channels 2
                     :decays [0.5 0.9]
                     :cusum-enabled true
                     :coverage? true
                     :calib? true})
        mk (fn [threshold]
             (lat/create structure (assoc config :sparse-pure-threshold threshold)))
        m-pure (mk 100)
        m-native (mk 0)
        obs1 {"c1" (double-array [1.0 0.5])}
        obs2 {"c2" (double-array [0.2 2.0])}
        obs-dense {"p" (double-array [0.3 0.4])
                   "c1" (double-array [0.0 1.0])}
        step! (fn [m b obs opts]
                (lat/observe! m b obs opts))
        ;; two cached sparse calls with the same active set, then a different
        ;; set, a dense call and sparse again; link-child invalidates closure
        [m-pure m-native]
        (let [m-pure (step! m-pure 1 obs1 {:active ["c1"]})
              m-native (step! m-native 1 obs1 {:active ["c1"]})
              m-pure (step! m-pure 2 obs1 {:active ["c1"]})
              m-native (step! m-native 2 obs1 {:active ["c1"]})
              m-pure (step! m-pure 3 obs2 {:active ["c2"]})
              m-native (step! m-native 3 obs2 {:active ["c2"]})
              m-pure (step! m-pure 4 obs-dense nil)
              m-native (step! m-native 4 obs-dense nil)
              m-pure (step! m-pure 5 obs1 {:active ["p"]})
              m-native (step! m-native 5 obs1 {:active ["p"]})
              m-pure (lat/link-child! m-pure "c1" "c2")
              m-native (lat/link-child! m-native "c1" "c2")
              m-pure (step! m-pure 6 obs2 {:active ["c2"]})
              m-native (step! m-native 6 obs2 {:active ["c2"]})]
          [m-pure m-native])]
    (is (= (sparse-state-bits m-pure) (sparse-state-bits m-native)))
    (let [f1 (lat/forecast m-pure {:horizon 2 :sims 4 :seed 7 :samples? true})
          f2 (lat/forecast m-native {:horizon 2 :sims 4 :seed 7 :samples? true})]
      (is (= (keys f1) (keys f2)))
      (doseq [id (keys f1)]
        (is (= (mapv vec (get-in f1 [id :samples]))
               (mapv vec (get-in f2 [id :samples]))))))))

(deftest sparse-observe-cache-hits-match-uncached
  (let [structure {:nodes [{:id "p" :level 2}
                           {:id "c1" :level 0 :parents ["p"]}
                           {:id "c2" :level 0 :parents ["p"]}]}
        config (cfg {:channels 2 :decays [0.5 0.9] :cusum-enabled true
                     :coverage? true :calib? true})
        mk (fn [] (lat/create structure config))
        clear! (fn [m]
                 (let [sc (:scratch m)]
                   (aset ^objects (:closure-cache sc) 0 nil)
                   (aset ^objects (:flat-cache sc) 0 nil))
                 m)
        obs1 {"c1" (double-array [1.0 0.5])}
        obs2 {"c2" (double-array [0.2 2.0])}
        run (fn [m clear?]
              (reduce (fn [m [b obs active]]
                        (let [m (if clear? (clear! m) m)]
                          (lat/observe! m b obs {:active active})))
                      m
                      [[1 obs1 ["c1"]] [2 obs1 ["c1"]] [3 obs1 ["c1"]]
                       [4 obs2 ["c2"]] [5 obs2 ["p"]] [6 obs2 ["p"]]]))
        a (run (mk) false)
        b (run (mk) true)]
    (is (= (sparse-state-bits a) (sparse-state-bits b)))))

(deftest core-defaults-match-bnm-model-semantics
  (let [m (lat/create {:nodes [{:id "a" :level 0}]})
        cfg (:config m)]
    (is (= 0.0 (double (:alpha-l1 cfg))))
    (is (= :total (:prior-normalize cfg)))
    (is (= :constant-rate (:disp-update cfg)))
    (is (= 0.02 (double (:disp-rate cfg))))
    (is (= :posterior-nb (:forecast-mode cfg)))
    (is (false? (:param-uncertainty cfg)))
    (is (= #{} (:bottom-up cfg)))))


(deftest reference-forecast-is-default-with-param-uncertainty-and-bottom-up
  (let [struct {:nodes [{:id "c1" :kind :leaf :level 0}
                        {:id "c2" :kind :leaf :level 0}
                        {:id "p" :kind :country :level 1 :children ["c1" "c2"]}]}
        g (m/rng 811)
        mkbin (fn []
                (let [v1 (double (m/poisson! g 2.0))
                      v2 (double (m/poisson! g 1.0))]
                  {"c1" (double-array [v1])
                   "c2" (double-array [v2])
                   "p" (double-array [(+ v1 v2 (double (m/poisson! g 0.5)))])}))
        base {:channels 1 :bottom-up #{:country} :param-uncertainty true
              :shock {:sd 0.4 :volume 20.0}}
        train (fn [cfg]
                (reduce (fn [mm t] (lat/observe! mm t (mkbin)))
                        (lat/create struct cfg) (range 60)))
        m (train base)
        m-plain (train (assoc base :param-uncertainty false))
        f (lat/forecast m {:sims 32 :seed 9 :horizon 3 :samples? true})
        f2 (lat/forecast m {:sims 32 :seed 9 :horizon 3 :samples? true})
        f-plain (lat/forecast m-plain {:sims 32 :seed 9 :horizon 3 :samples? true})
        p (get f "p") c1 (get f "c1") c2 (get f "c2")]
    (is (= :posterior-nb (get-in m [:config :forecast-mode])))
    (is (= #{"p" "c1" "c2"} (set (keys f))))
    (is (= (mapv vec (:samples p)) (mapv vec (:samples (get f2 "p")))))
    (doseq [c (range 1)]
      (let [^doubles sp (nth (:samples p) c)
            ^doubles s1 (nth (:samples c1) c)
            ^doubles s2 (nth (:samples c2) c)]
        (dotimes [s 32]
          (is (< (Math/abs (- (aget sp s) (+ (aget s1 s) (aget s2 s)))) 1e-9)
              (str "bottom-up total is children sum sim " s)))))
    (is (not= (mapv vec (:samples p)) (mapv vec (:samples (get f-plain "p"))))
        "parameter uncertainty changes reference forecast draws")))

(deftest posterior-nb-forecast-respects-topological-order-for-parent-first-structures
  (let [struct {:nodes [{:id "top" :kind :top :level 2 :children ["mid"]}
                        {:id "mid" :kind :mid :level 1 :children ["leaf"]}
                        {:id "leaf" :kind :leaf :level 0}]}
        g (m/rng 909)
        obs (fn [t]
              (let [v (double (m/poisson! g 2.0))]
                {"leaf" (double-array [v])
                 "mid" (double-array [(double (m/poisson! g 1.0))])
                 "top" (double-array [(double (m/poisson! g 1.0))])}))
        m (reduce (fn [mm t] (lat/observe! mm t (obs t)))
                  (lat/create struct {:channels 1 :bottom-up #{:top :mid}})
                  (range 60))
        f (lat/forecast m {:sims 64 :seed 7 :horizon 3 :samples? true :paths? true})
        ^doubles top (get-in f ["top" :samples 0])
        ^doubles mid (get-in f ["mid" :samples 0])
        ^doubles leaf (get-in f ["leaf" :samples 0])
        ^doubles top-p (get-in f ["top" :paths 0])
        ^doubles mid-p (get-in f ["mid" :paths 0])
        ^doubles leaf-p (get-in f ["leaf" :paths 0])]
    (is (not= (:order m) [0 1 2]) "parent-first structure is reordered")
    (dotimes [s 64]
      (is (< (Math/abs (- (aget top s) (aget leaf s))) 1e-9)
          (str "top total tracks leaf sim " s))
      (is (< (Math/abs (- (aget mid s) (aget leaf s))) 1e-9)
          (str "mid total tracks leaf sim " s)))
    (dotimes [i (alength top-p)]
      (is (< (Math/abs (- (aget top-p i) (aget leaf-p i))) 1e-9)
          (str "top path tracks leaf " i))
      (is (< (Math/abs (- (aget mid-p i) (aget leaf-p i))) 1e-9)
          (str "mid path tracks leaf " i)))))

(defn- sample-var ^double [^doubles a]
  (let [n (alength a)
        mean (/ (loop [i 0 s 0.0] (if (< i n) (recur (inc i) (+ s (aget a i))) s)) n)]
    (/ (loop [i 0 s 0.0]
         (if (< i n)
           (let [d (- (aget a i) mean)] (recur (inc i) (+ s (* d d))))
           s))
       (double n))))

(deftest posterior-nb-shock-spread-uses-channel-names-with-generic-fallback
  (let [struct {:nodes [{:id "a" :level 0}]}
        h (m/rng 55)
        bins (vec (repeatedly 50 #(double (m/poisson! h 2.0))))
        observe! (fn [cfg]
                   (let [C (long (:channels cfg))]
                     (reduce (fn [mm t]
                               (let [a (double-array C)]
                                 (dotimes [c C] (aset a c (double (nth bins t))))
                                 (lat/observe! mm t {"a" a})))
                             (lat/create struct cfg) (range 50))))
        var-of (fn [m c]
                 (let [f (lat/forecast m {:sims 500 :seed 11 :horizon 1 :samples? true})
                       ^doubles xs (nth (get-in f ["a" :samples]) c)]
                   (sample-var xs)))]
    (let [m3 (observe! {:channels 3
                        :channel-names [:a :b :c]
                        :shock {:sd 0.05 :volume 20.0}
                        :spread {[:shock :default :c] {:sd 2.0}}})
          va (var-of m3 0)
          vc (var-of m3 2)]
      (is (> vc va) "provided channel name selects its shock spread"))
    (let [m9 (observe! {:channels 9
                        :shock {:sd 0.05 :volume 20.0}
                        :spread {[:shock :default :ch8] {:sd 2.0}}})
          va (var-of m9 0)
          v8 (var-of m9 8)]
      (is (> v8 va) "channels beyond six fall back to generated :chN names"))
    (is (thrown? Exception
                 (lat/create struct {:channels 3 :channel-names "not-a-seq"})))))

(deftest unit-scaling-consistent-across-disp-cusum-calib-and-forecasts
  (testing "make-node initializes dispersion at Poisson in the default unit"
    (doseq [mode [:constant-rate :adaptive-rate]]
      (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                          {:channels 2 :disp-update mode})]
        (is (= [1.0 1.0] (arr-vec (:disp (lat/node m "a"))))
            (str mode " initial disp")))))
  (testing "restructure initializes new nodes' disp to the old unit in both modes"
    (doseq [mode [:constant-rate :adaptive-rate]]
      (let [m0 (lat/create {:nodes [{:id "a" :level 0}]}
                           {:channels 1 :disp-update mode})
            m (lat/observe! m0 0 {"a" (double-array [1.0])} {:unit 2.5})
            m2 (lat/restructure m {:nodes [{:id "a" :level 0}
                                           {:id "b" :level 0}]})]
        (is (= [2.5] (arr-vec (:disp (lat/node m2 "b"))))
            (str mode " restructure new disp"))
        (is (= 2.5 (:unit m2))))))
  (testing "CUSUM reads dispersion relative to unit"
    (let [mk (fn [u]
               (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                                   {:channels 1 :cusum-enabled true :cusum-warmup 0
                                    :cusum-h 100.0 :cusum-disp-power 1.0
                                    :disp-update :constant-rate})]
                 (assoc-in m [:nodes 0 :disp] (double-array [u]))))
          y (double-array [5.0])
          m1 (lat/observe! (assoc (mk 1.0) :unit 1.0) 0 {"a" y} {:unit 1.0})
          m2 (lat/observe! (assoc (mk 2.5) :unit 2.5) 0 {"a" y} {:unit 2.5})]
      (is (< (Math/abs (- (aget ^doubles (:cusum-pos (lat/node m1 "a")) 0)
                          (aget ^doubles (:cusum-pos (lat/node m2 "a")) 0)))
             1e-12)
          "scaled disp/unit gives identical CUSUM accumulators")
      (is (= (lat/regime-flag m1 "a" 0) (lat/regime-flag m2 "a" 0)))))
  (testing "fractional exceedance calibration reads dispersion relative to unit"
    (let [mk (fn []
               (let [m0 (lat/create {:nodes [{:id "a" :level 0}]}
                                    {:channels 1 :disp-update :adaptive-rate
                                     :calib? true :coverage? false
                                     :cusum-enabled false :forecast-mode :per-channel})]
                 (reduce (fn [m t]
                           (lat/observe! m t {"a" (double-array [0.5])} {:unit 1.0}))
                         m0 (range 12))))
          m1 (assoc-in (mk) [:nodes 0 :disp] (double-array [0.5]))
          m2 (assoc-in (assoc (mk) :unit 2.5) [:nodes 0 :disp] (double-array [1.25]))
          y (double-array [0.5])
          o1 (lat/observe! (assoc m1 :unit 1.0) 12 {"a" y} {:unit 1.0})
          o2 (lat/observe! m2 12 {"a" y} {:unit 2.5})]
      (is (= (arr-vec (:cal-n (lat/node o1 "a")))
             (arr-vec (:cal-n (lat/node o2 "a"))))
          "same relative dispersion selects the same exceedance bin")
      (is (= (arr-vec (:cal-pos (lat/node o1 "a")))
             (arr-vec (:cal-pos (lat/node o2 "a")))))))
  (testing "per-channel forecasts divide stored dispersion by unit"
    (let [train (fn []
                  (let [m0 (lat/create {:nodes [{:id "a" :level 0}]}
                                       {:channels 1 :forecast-mode :per-channel
                                        :coverage? false :disp-update :constant-rate
                                        :cusum-enabled false})]
                    (reduce (fn [m t]
                              (lat/observe! m t {"a" (double-array [(double (mod t 4))])}))
                            m0 (range 20))))
          m1 (assoc (assoc-in (train) [:nodes 0 :disp] (double-array [1.0])) :unit 1.0)
          m2 (assoc (assoc-in (train) [:nodes 0 :disp] (double-array [2.5])) :unit 2.5)
          f1 (lat/forecast m1 {:sims 128 :seed 7 :samples? true})
          f2 (lat/forecast m2 {:sims 128 :seed 7 :samples? true})
          h1 (lat/forecast m1 {:sims 48 :seed 3 :horizon 3 :samples? true})
          h2 (lat/forecast m2 {:sims 48 :seed 3 :horizon 3 :samples? true})
          s1 (lat/forecast m1 {:sims 48 :seed 4 :horizon 2 :shock {:sd 0.1} :samples? true})
          s2 (lat/forecast m2 {:sims 48 :seed 4 :horizon 2 :shock {:sd 0.1} :samples? true})]
      (is (= (vec (first (get-in f1 ["a" :samples])))
             (vec (first (get-in f2 ["a" :samples]))))
          "one-step per-channel draws match for scaled disp/unit")
      (is (= (vec (first (get-in h1 ["a" :samples])))
             (vec (first (get-in h2 ["a" :samples]))))
          "fast multistep per-channel draws match for scaled disp/unit")
      (is (= (vec (first (get-in s1 ["a" :samples])))
             (vec (first (get-in s2 ["a" :samples]))))
          "slow multistep per-channel draws match for scaled disp/unit"))))

(deftest posterior-nb-fractional-uses-continuous-calibration-and-deterministic
  (let [m0 (lat/create {:nodes [{:id "a" :level 0}]}
                       {:channels 1 :forecast-mode :posterior-nb})
        vals (vec (for [t (range 60)]
                    (if (zero? (mod t 5)) 0.0 (+ 0.2 (* 0.15 (mod t 4))))))
        m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array [(double (nth vals t))])}))
                  m0 (range 60))
        node (lat/node m "a")
        f1 (get (lat/forecast m {:sims 256 :seed 5 :samples? true}) "a")
        f2 (get (lat/forecast m {:sims 256 :seed 5 :samples? true}) "a")
        ^doubles s1 (first (:samples f1))
        ^doubles s2 (first (:samples f2))
        non-int (count (filter #(let [x (aget s1 %)]
                                  (> (Math/abs (- x (Math/floor x))) 1e-6))
                              (range (alength s1))))]
    (is (= 1.0 (aget ^doubles (:frac node) 0)))
    (is (pos? (reduce + (arr-vec (:cal-n node))))
        "fractional channel learns exceedance calibration")
    (is (pos? (aget ^doubles (:res-total node) 0)))
    (is (pos? non-int) "posterior-nb fractional draws are continuous, not discrete counts")
    (is (= (vec s1) (vec s2)) "same seed is deterministic")
    (is (<= (aget ^doubles (:lo f1) 0)
            (aget ^doubles (:hi f1) 0))))
  (testing "integer posterior-nb channels do not spend work on unused residual histograms"
    (let [m (reduce (fn [mm t]
                      (lat/observe! mm t {"a" (double-array [(double (mod t 3))])}))
                    (lat/create {:nodes [{:id "a" :level 0}]}
                                {:channels 1 :forecast-mode :posterior-nb})
                    (range 20))]
      (is (zero? (aget ^doubles (:res-total (lat/node m "a")) 0))))))

(deftest posterior-nb-multistep-and-bottom-up-fractional-bounds-use-sample-quantiles
  (testing "horizon > 1 fractional forecasts use multi-step sample quantiles"
    (let [m (reduce (fn [mm t]
                      (let [v (if (zero? (mod t 7))
                                0.0
                                (+ 0.25 (* 0.5 (double (mod t 5)))))]
                        (lat/observe! mm t {"a" (double-array [v])})))
                    (lat/create {:nodes [{:id "a" :level 0}]}
                                {:channels 1 :forecast-mode :posterior-nb})
                    (range 80))
          node (lat/node m "a")
          sims 128
          f (get (lat/forecast m {:sims sims :seed 17 :horizon 2
                                  :samples? true}) "a")
          ^doubles sorted (aclone ^doubles (first (:samples f)))]
      (java.util.Arrays/sort sorted)
      (is (= 1.0 (aget ^doubles (:frac node) 0)))
      (is (>= (aget ^doubles (:res-total node) 0) 10.0))
      (is (= (aget sorted (quot sims 10)) (aget ^doubles (:lo f) 0))
          "horizon 2 lo uses sample quantile, not one-bin residual hist")
      (is (= (aget sorted (quot (* 9 sims) 10)) (aget ^doubles (:hi f) 0))
          "horizon 2 hi uses sample quantile, not one-bin residual hist")))
  (testing "bottom-up fractional parents use child-sum sample quantiles"
    (let [struct {:nodes [{:id "c1" :kind :leaf :level 0}
                          {:id "c2" :kind :leaf :level 0}
                          {:id "p" :kind :country :level 1
                           :children ["c1" "c2"]}]}
          m (reduce (fn [mm t]
                      (let [v1 (+ 0.2 (* 0.1 (double (mod t 3))))
                            v2 (+ 0.3 (* 0.15 (double (mod (inc t) 4))))]
                        (lat/observe! mm t {"c1" (double-array [v1])
                                            "c2" (double-array [v2])
                                            "p" (double-array [(+ v1 v2)])})))
                    (lat/create struct {:channels 1 :bottom-up #{:country}
                                        :forecast-mode :posterior-nb})
                    (range 60))
          pnode (lat/node m "p")
          sims 128
          f (lat/forecast m {:sims sims :seed 21 :samples? true})
          ^doubles ps (first (get-in f ["p" :samples]))
          ^doubles c1s (first (get-in f ["c1" :samples]))
          ^doubles c2s (first (get-in f ["c2" :samples]))
          ^doubles sorted (aclone ps)]
      (java.util.Arrays/sort sorted)
      (is (= 1.0 (aget ^doubles (:frac pnode) 0)))
      (is (>= (aget ^doubles (:res-total pnode) 0) 10.0))
      (dotimes [s sims]
        (is (< (Math/abs (- (aget ps s) (+ (aget c1s s) (aget c2s s))))
               1e-9)))
      (is (= (aget sorted (quot sims 10))
             (aget ^doubles (:lo (get f "p")) 0))
          "bottom-up parent lo uses child-sum sample quantile")
      (is (= (aget sorted (quot (* 9 sims) 10))
             (aget ^doubles (:hi (get f "p")) 0))
          "bottom-up parent hi uses child-sum sample quantile"))))

(deftest posterior-nb-sparse-request-matches-needed-closure-and-is-deterministic
  (let [n 40
        struct {:nodes (mapv (fn [i] {:id (str "n" i) :level 0}) (range n))}
        cfg0 {:channels 1 :forecast-mode :posterior-nb :cusum-enabled false
              :pooling false}
        train (fn [ids]
                (reduce (fn [mm t]
                          (let [obs (into {} (for [id ids
                                                   :let [i (Long/parseLong (subs id 1))]]
                                               [id (double-array
                                                    [(double (+ 1 (mod (+ i t) 3)))])]))]
                            (lat/observe! mm t obs)))
                        (lat/create (if (< (count ids) n)
                                      {:nodes [{:id "n0" :level 0}]}
                                      struct)
                                    cfg0)
                        (range 6)))
        m-full (train (mapv #(str "n" %) (range n)))
        m-single (train ["n0"])
        f-full (lat/forecast m-full {:sims 24 :seed 9 :horizon 1})
        f-sub (lat/forecast m-full {:sims 24 :seed 9 :horizon 1 :nodes ["n0"]})
        f-single (lat/forecast m-single {:sims 24 :seed 9 :horizon 1})
        f-sub-samples (lat/forecast m-full {:sims 24 :seed 9 :horizon 1
                                           :nodes ["n0"] :samples? true})
        f-single-samples (lat/forecast m-single {:sims 24 :seed 9 :horizon 1
                                                 :samples? true})]
    (is (= n (count (keys f-full))))
    (is (= #{"n0"} (set (keys f-sub))))
    (is (= (vec (:mean (get f-sub "n0")))
           (vec (:mean (get f-single "n0"))))
        "a sparse request simulates only the requested node's needed closure")
    (is (not= (vec (:mean (get f-full "n0")))
              (vec (:mean (get f-sub "n0"))))
        "a full forecast still simulates the whole lattice's stream")
    (is (= (vec (first (get-in f-sub-samples ["n0" :samples])))
           (vec (first (get-in f-single-samples ["n0" :samples]))))
        "sparse posterior-nb draws match the single-node closure stream")
    (is (= (vec (first (get-in f-sub-samples ["n0" :samples])))
           (vec (first (get-in (lat/forecast m-full
                                             {:sims 24 :seed 9 :horizon 1 :nodes ["n0"]
                                              :samples? true})
                               ["n0" :samples]))))
        "sparse request is deterministic for a fixed seed")))

(deftest posterior-nb-uses-forecast-spread-option-for-shocks
  (let [struct {:nodes [{:id "a" :kind :country :level 0}]}
        g (m/rng 12)
        m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array
                                             [(double (m/poisson! g 2.0))])}))
                  (lat/create struct {:channels 1}) (range 40))
        no-spread (lat/forecast m {:sims 128 :seed 4 :samples? true})
        zero-spread (lat/forecast m {:sims 128 :seed 4 :samples? true
                                     :spread {[:shock :country :ch0] {:sd 0.0}}})
        learned (lat/forecast m {:sims 128 :seed 4 :samples? true
                                 :spread {[:shock :country :ch0] {:sd 0.8}}})]
    (is (= (vec (first (get-in no-spread ["a" :samples])))
           (vec (first (get-in zero-spread ["a" :samples]))))
        "zero learned shock does not alter the default stream")
    (is (not= (vec (first (get-in no-spread ["a" :samples])))
              (vec (first (get-in learned ["a" :samples]))))
        "a positive learned shock widens draws even with config shock sd 0")
    (is (>= (- (aget ^doubles (:hi (get learned "a")) 0)
               (aget ^doubles (:lo (get learned "a")) 0))
            (- (aget ^doubles (:hi (get no-spread "a")) 0)
               (aget ^doubles (:lo (get no-spread "a")) 0))))))

;; --- direct phase tests for observe! and forecast-multistep helpers ----------------------

(defn- arr-bits [^doubles a]
  (vec (for [i (range (alength a))]
         (Double/doubleToLongBits (aget a i)))))

(defn- full-cfg [overrides]
  (merge lat/defaults (cfg overrides)))

(deftest observe-phase-active-closure-and-cache
  (let [struct {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                        {:id "c1" :level 0 :parents ["p"]}
                        {:id "c2" :level 0 :parents ["p"]}]}
        m (lat/create struct (cfg {:channels 1}))
        idx (:index m)
        dense (#'lat/observe-active-idxs m nil {})
        sparse1 (#'lat/observe-active-idxs m ["p"] {})]
    (is (= (vec (range (count (:nodes m)))) dense))
    (is (= (set [(idx "p") (idx "c1") (idx "c2")]) (set sparse1)))
    (is (= 3 (count sparse1)))
    (is (identical? sparse1 (#'lat/observe-active-idxs m ["p"] {}))
        "cached closure is returned unchanged for the same seed and structure")
    (let [obs-closure (#'lat/observe-active-idxs
                       m ["c1"] {"c2" (double-array [1.0])})]
      (is (= (set [(idx "c1") (idx "c2")]) (set obs-closure))
          "observed ids seed the active closure"))
    (let [before (#'lat/observe-active-idxs m ["c1"] {})
          m2 (lat/link-child! m "c1" "c2")
          after (#'lat/observe-active-idxs m2 ["c1"] {})]
      (is (= (set [(idx "c1")]) (set before)))
      (is (= (set [(idx "c1") (idx "c2")]) (set after))
          "new link bumps :struct-gen and invalidates the closure cache"))
    (let [e (try (#'lat/observe-active-idxs m ["missing"] {})
                 nil
                 (catch Exception ex ex))]
      (is (some? e))
      (is (= {:id "missing"} (ex-data e))))))

(deftest observe-phase-scatter-ys
  (let [m (lat/create {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                               {:id "c1" :level 0 :parents ["p"]}
                               {:id "c2" :level 0 :parents ["p"]}]}
                      (cfg {}))
        scratch (:scratch m)
        ys (:ys scratch)
        idx (:index m)
        slot (:slot scratch)
        obs1 {"c1" (double-array [2.0])}
        active (#'lat/observe-active-idxs m ["p"] obs1)]
    (#'lat/observe-scatter-ys! m active obs1 true)
    (let [c1-slot (long (aget ^longs slot (long (idx "c1"))))
          p-slot (long (aget ^longs slot (long (idx "p"))))]
      (is (identical? (get obs1 "c1") (aget ^objects ys c1-slot)))
      (is (identical? (:zero-c scratch) (aget ^objects ys p-slot)))
      (is (= [0.0] (vec (aget ^doubles (aget ^objects ys p-slot))))))
    (let [obs2 {"p" (double-array [3.0])}]
      (#'lat/observe-scatter-ys! m (vec (range (count (:nodes m)))) obs2 false)
      (is (identical? (get obs2 "p")
                      (aget ^objects ys (long (idx "p")))))
      (is (identical? (:zero-c scratch)
                      (aget ^objects ys (long (idx "c1"))))))))

(deftest observe-phase-pack-flats-cache
  (let [m0 (lat/create {:nodes [{:id "a" :level 0} {:id "b" :level 0}]}
                       (cfg {:channels 1}))
        m (lat/observe! m0 0 {"a" (double-array [1.0])})
        scratch (:scratch m)
        active [0]
        ^longs fg (:flat-gen scratch)
        m1 (#'lat/observe-pack-flats! m active true)
        gen1 (aget fg 0)
        ^doubles hf (:h-flat scratch)
        ^doubles ha (:h (lat/node m "a"))]
    (is (= (arr-bits ha) (arr-bits (java.util.Arrays/copyOf hf 2)))
        "sparse packing copies the active node's histories")
    (is (= active (:idxs (aget ^objects (:flat-cache scratch) 0))))
    (is (identical? m1 (#'lat/observe-pack-flats! m1 active true))
        "cache hit returns the model without repacking")
    (is (= gen1 (aget fg 0)))
    (let [m2 (#'lat/observe-pack-flats! m1 [1] true)]
      (is (some? m2))
      (is (= (inc gen1) (aget fg 0)) "new active set misses and repacks")
      (is (= [1] (:idxs (aget ^objects (:flat-cache scratch) 0)))))))

(deftest observe-phase-decay-regimes
  (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                      (cfg {:channels 2 :cusum-enabled true :cusum-decay 0.5}))
        node (lat/node m "a")
        ^doubles rs (:regime-strength node)
        ^longs lasts (:regime-last node)]
    (aset rs 0 0.8)
    (aset rs 1 0.4)
    (aset lasts 0 2)
    (aset lasts 1 4)
    (#'lat/decay-regime-node! node 5 2 0.5)
    (is (= (* 0.8 0.25) (aget rs 0)) "stale bin decays by decay^gap")
    (is (= 0.4 (aget rs 1)) "channel seen in the previous bin is unchanged")
    (is (= [2 4] [(aget lasts 0) (aget lasts 1)])))
  (let [m (lat/create {:nodes [{:id "a" :level 0} {:id "b" :level 0}]}
                      (cfg {:channels 1 :cusum-enabled true :cusum-decay 0.5}))
        a (lat/node m "a")
        b (lat/node m "b")]
    (aset ^doubles (:regime-strength a) 0 0.8)
    (aset ^longs (:regime-last a) 0 0)
    (aset ^doubles (:regime-strength b) 0 0.6)
    (aset ^longs (:regime-last b) 0 0)
    (#'lat/observe-decay-regimes! m [((:index m) "a")] 3)
    (is (= (* 0.8 0.25) (aget ^doubles (:regime-strength a) 0)))
    (is (= 0.6 (aget ^doubles (:regime-strength b) 0))
        "inactive nodes are not decayed by observe-decay-regimes!")))

(deftest observe-phase-predict-dense-sparse-bits
  (let [struct {:nodes [{:id "p" :level 1 :children ["c1"]}
                        {:id "c1" :level 0 :parents ["p"]}]}
        config (cfg {:channels 2})
        obs (fn [t]
              {"p" (double-array [(+ 1.0 (double (mod t 3))) 0.5])
               "c1" (double-array [0.25 (+ 1.0 (double (mod t 2)))])})
        train (fn []
                (reduce (fn [mm t] (lat/observe! mm t (obs t)))
                        (lat/create struct config) (range 4)))
        md (train)
        mp (train)
        mn (train)
        expected (lat/predict-rates md)
        active (#'lat/observe-active-idxs mp ["p" "c1"] {})]
    (#'lat/observe-predict! md (vec (range 2)) false false)
    (#'lat/observe-pack-flats! mp active true)
    (#'lat/observe-predict! mp active true true)
    (#'lat/observe-pack-flats! mn active true)
    (#'lat/observe-predict! mn active true false)
    (doseq [id ["p" "c1"]]
      (let [nd (lat/node md id)
            np (lat/node mp id)
            nn (lat/node mn id)
            want ^doubles (get expected id)]
        (is (= (arr-bits want) (arr-bits (:calib-pred nd)))
            (str "dense issued rate for " id))
        (is (= (arr-bits (:calib-pred nd)) (arr-bits (:calib-pred np)))
            (str "pure sparse issued rate matches dense for " id))
        (is (= (arr-bits (:calib-pred nd)) (arr-bits (:calib-pred nn)))
            (str "native sparse issued rate matches dense for " id))
        (is (= (arr-bits (:lam-own nd)) (arr-bits (:lam-own np)))
            (str "pure sparse own rate matches dense for " id))
        (is (= (arr-bits (:lam nd)) (arr-bits (:lam nn)))
            (str "native sparse blended rate matches dense for " id))))))

(deftest observe-phase-constant-dispersion-step
  (doseq [small? [true false]]
    (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                        (cfg {:channels 2 :disp-update :constant-rate
                              :disp-rate 0.2 :calib? false}))
          node (lat/node m "a")
          ^doubles disp (:disp node)
          ^doubles lam (:lam node)
          ^doubles calib-pred (:calib-pred node)
          y (double-array [5.0 0.0])
          lctx {:small? small? :const-disp? true :C 2 :unit 0.5
                :disp-rate 0.2
                :cal-edges-arr (double-array [0.02 1.0])
                :cd-ip (long-array [2 2 0])
                :cd-dp (double-array [0.9 0.05 100.0 0.2 0.005 0.5])}]
      (aset lam 0 4.0)
      (aset lam 1 0.0)
      (aset calib-pred 0 4.0)
      (aset calib-pred 1 0.0)
      (aset disp 0 3.0)
      (aset disp 1 1.0)
      (#'lat/observe-calibrate-disp! lctx node y)
      ;; c0: .8*3 + .2*((5-4)^2/(max .5 4)) = 2.45
      ;; c1: .8*1 + .2*0 = .8 (no floor trigger)
      (is (= (+ (* 0.8 3.0) (* 0.2 (/ 1.0 4.0))) (aget disp 0))
          (str "constant-rate formula small?=" small?))
      (let [l (Math/max 1e-6 0.0)
            expected (+ (* (- 1.0 0.2) 1.0)
                        (* 0.2 (/ (* (- 0.0 l) (- 0.0 l))
                                  (Math/max 0.5 l))))]
        (is (= expected (aget disp 1))
            (str "constant-rate zero-dev channel small?=" small?))))
    (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                        (cfg {:channels 1 :disp-update :constant-rate
                              :disp-rate 0.2 :calib? false}))
          node (lat/node m "a")
          ^doubles disp (:disp node)
          y (double-array [1.0])
          lctx {:small? small? :const-disp? true :C 1 :unit 10.0
                :disp-rate 0.2
                :cal-edges-arr (double-array [1.0])
                :cd-ip (long-array [1 1 0])
                :cd-dp (double-array [0.9 0.05 100.0 0.2 0.005 10.0])}]
      (aset ^doubles (:lam node) 0 1.0)
      (aset ^doubles (:calib-pred node) 0 1.0)
      (aset disp 0 1.0)
      (#'lat/observe-calibrate-disp! lctx node y)
      (is (= 10.0 (aget disp 0)) "constant dispersion is floored at unit"))))

(deftest observe-phase-residual-histogram
  (let [lctx {:cov-nb 4 :cov-elo 0.0 :cov-ehi 1.0 :pnb? true :C 2 :cov-rho 0.5}
        y0 (double-array [0.0])
        y1 (double-array [(Math/expm1 0.25)])
        y2 (double-array [(Math/expm1 10.0)])
        lam (double-array [0.0])]
    (is (= 0 (long (#'lat/res-hist-bin lctx y0 lam 0))))
    (is (= 1 (long (#'lat/res-hist-bin lctx y1 lam 0))))
    (is (= 3 (long (#'lat/res-hist-bin lctx y2 lam 0)))
        "bin is clamped to nb-1"))
  (let [node {:res-hist (double-array [1.0 2.0 3.0 4.0 1.0 2.0 3.0 4.0])
              :res-scale (double-array [0.5 1.0e-101])}
        ^doubles hist (:res-hist node)]
    (is (= 0.25 (#'lat/res-hist-scale! node 0 4 0.5)))
    (is (= 0.25 (aget ^doubles (:res-scale node) 0)))
    (is (= 1.0 (aget hist 0)) "normal path leaves hist untouched")
    (let [s0 (* 0.5 1.0e-101)
          got (#'lat/res-hist-scale! node 1 4 0.5)]
      (is (= 1.0 got))
      (is (= 1.0 (aget ^doubles (:res-scale node) 1)))
      (doseq [j (range 4)]
        (is (= (* s0 (+ 1.0 (double j))) (aget hist (+ 4 j)))
            (str "lazy decay scales hist row entry " j)))))
  (let [m (lat/create {:nodes [{:id "a" :level 0}]} (cfg {:channels 2}))
        node (lat/node m "a")
        ^doubles frac (:frac node)
        ^doubles lam (:calib-pred node)
        y (double-array [1.0 (Math/expm1 0.25)])
        lctx {:C 2 :pnb? true :cov-nb 4 :cov-elo 0.0 :cov-ehi 1.0
              :cov-rho 0.5}]
    (aset frac 0 0.0)
    (aset frac 1 1.0)
    (aset lam 0 0.0)
    (aset lam 1 0.0)
    (#'lat/observe-res-hist! lctx node y)
    (is (= 0.0 (aget ^doubles (:res-total node) 0))
        "integer channel skipped in posterior-nb mode")
    (is (= 1.0 (aget ^doubles (:res-total node) 1)))
    (is (= (/ 1.0 0.5) (aget ^doubles (:res-hist node) (+ 4 1)))
        "fractional channel updates its histogram bin at 1/scale weight")
    (let [lctx2 (assoc lctx :pnb? false)]
      (#'lat/observe-res-hist! lctx2 node y)
      (is (= 1.0 (aget ^doubles (:res-total node) 0))
          "non-pnb mode updates integer channels too"))))

(deftest observe-phase-blend-track-and-se
  (let [m (lat/create {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                               {:id "c1" :level 0 :parents ["p"]}
                               {:id "c2" :level 0 :parents ["p"]}]}
                      (cfg {:channels 2}))
        node (lat/node m "p")
        scratch (:scratch m)
        lctx {:nodes (:nodes m)
              :obs {"c1" (double-array [1.0 2.0])
                    "c2" (double-array [3.0 0.5])}
              :scratch scratch :C 2 :blend-rb 0.5 :wu 2.0}
        y (double-array [2.0 1.5])]
    (dotimes [c 2]
      (aset ^doubles (:rho-c scratch) c 0.5)
      (aset ^doubles (:loss-own node) c 2.0)
      (aset ^doubles (:loss-ch node) c 3.0)
      (aset ^doubles (:sk node) c 4.0)
      (aset ^doubles (:tk node) c 5.0)
      (aset ^doubles (:kappa node) c 0.2)
      (aset ^doubles (:lam-own node) c (if (zero? c) 1.0 2.0))
      (aset ^doubles (:lam-ch node) c (if (zero? c) 2.0 1.0)))
    (#'lat/observe-blend-track! lctx node y)
    (let [^doubles obs-ch (:obs-ch scratch)]
      (is (= 4.0 (aget obs-ch 0)))
      (is (= 2.5 (aget obs-ch 1)))
      (doseq [c (range 2)]
        (let [yc (aget y c)
              eo (- (Math/log1p yc)
                    (Math/log1p (Math/max 0.0 (aget ^doubles (:lam-own node) c))))
              ec (- (Math/log1p yc)
                    (Math/log1p (Math/max 0.0 (aget ^doubles (:lam-ch node) c))))
              rc (aget ^doubles (:rho-c scratch) c)
              sk (+ (* rc 4.0) yc)
              tk (+ (* rc 5.0) (aget obs-ch c))
              kappa (/ (+ 2.0 sk) (+ 2.0 tk))]
          (is (= (+ (* 0.5 2.0) (* eo eo))
                 (aget ^doubles (:loss-own node) c)))
          (is (= (+ (* 0.5 3.0) (* ec ec))
                 (aget ^doubles (:loss-ch node) c)))
          (is (= sk (aget ^doubles (:sk node) c)))
          (is (= tk (aget ^doubles (:tk node) c)))
          (is (= kappa (aget ^doubles (:kappa node) c))))))
    (let [own (:lam-own node)
          d0 (- (Math/log1p 0.0) (Math/log1p 1.0))
          d1 (- (Math/log1p 1.0) (Math/log1p 2.0))
          se (+ (* d0 d0) (* d1 d1))]
      (aset ^doubles own 0 1.0)
      (aset ^doubles own 1 2.0)
      (is (= se (#'lat/observe-node-se node (double-array [0.0 1.0]) 2))))))

(deftest observe-phase-history-cache-and-refresh
  (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                      (cfg {:channels 2 :decays [0.5 0.25]}))
        node (lat/node m "a")
        ^doubles h (:h node)
        y (double-array [4.0 2.0])
        decays (double-array [0.5 0.25])]
    (dotimes [i 4] (aset h i (double i)))
    (#'lat/observe-advance-history! node y decays 2)
    (is (= (+ (* 0.5 0.0) (* 0.5 4.0)) (aget h 0)))
    (is (= (+ (* 0.5 1.0) (* 0.5 2.0)) (aget h 1)))
    (is (= (+ (* 0.25 2.0) (* 0.75 4.0)) (aget h 2)))
    (is (= (+ (* 0.25 3.0) (* 0.75 2.0)) (aget h 3))))
  (let [m (lat/create {:nodes [{:id "a" :level 0} {:id "b" :level 0}]}
                      (cfg {:channels 1 :decays [0.5] :scale-split [1.0]}))
        ha (:h (lat/node m "a"))
        hb (:h (lat/node m "b"))
        ys (object-array [(double-array [2.0]) (double-array [0.0])])]
    (aset ^doubles ha 0 1.0)
    (aset ^doubles hb 0 1.0)
    (#'lat/observe-advance-histories! m [0] ys)
    (is (= 1.5 (aget ^doubles ha 0)))
    (is (= 1.0 (aget ^doubles hb 0)) "inactive node history stays unchanged")
    (let [^doubles hf (:h-flat (:scratch m))]
      (aset hf 0 9.0)
      (aset hf 1 9.0)
      (#'lat/observe-sync-hflat! m [1])
      (is (= 9.0 (aget hf 0)))
      (is (= 1.0 (aget hf 1)) "sync copies only active node histories")))
  (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                      (cfg {:channels 2 :cusum-enabled true :cusum-decay 0.5}))
        node (lat/node m "a")
        ^doubles rs (:regime-strength node)
        ^longs lasts (:regime-last node)]
    (aset rs 0 0.2)
    (aset rs 1 0.001)
    (aset lasts 0 -1)
    (aset lasts 1 -1)
    (#'lat/observe-refresh-cusum! node 7 2 (:config m))
    (is (= 0.1 (aget rs 0)))
    (is (= 0.0 (aget rs 1)) "below-threshold regime strength drops to zero")
    (is (= [7 7] [(aget lasts 0) (aget lasts 1)]))))

(deftest observe-phase-refresh-all
  (let [m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array [(double (+ 1 (mod t 3)))])}))
                  (lat/create {:nodes [{:id "a" :level 0}]}
                              (cfg {:channels 1 :cusum-enabled true}))
                  (range 8))
        node (lat/node m "a")
        mu-before (arr-bits (:mu node))
        ^doubles rs (:regime-strength node)
        ^longs lasts (:regime-last node)]
    (aset ^doubles (:mu node) 0 0.0)
    (aset rs 0 0.4)
    (aset lasts 0 -1)
    (#'lat/observe-refresh-all! m [((:index m) "a")]
                               {:small? false :cusum? true :bin 12})
    (is (= mu-before (arr-bits (:mu node)))
        "refresh reconstructs mu from sufficient statistics")
    (is (= (* 0.85 0.4) (aget rs 0))
        "cusum regime strength decays by :cusum-decay after refresh")
    (is (= 12 (aget lasts 0)))))

(deftest forecast-phase-noise-options-and-output-idxs
  (let [base (full-cfg {:shock {:sd 0.3 :volume 12.0} :level-noise 0.4})
        opts (#'lat/forecast-noise-options base nil nil)
        op (#'lat/forecast-noise-options base {:sd 0.0 :volume 7.0} 0.0)]
    (is (= {:shock-sd 0.3 :shock-volume 12.0 :level-noise 0.4} opts))
    (is (= {:shock-sd 0.0 :shock-volume 7.0 :level-noise 0.0} op))
    (is (= "forecast :shock must be a map"
           (try (#'lat/forecast-noise-options base "bad" 0.0)
                (catch Exception e (ex-message e)))))
    (is (= "forecast :shock :sd must be non-negative"
           (try (#'lat/forecast-noise-options base {:sd -0.1} 0.0)
                (catch Exception e (ex-message e)))))
    (is (= "forecast :shock :volume must be positive"
           (try (#'lat/forecast-noise-options base {:volume 0.0} 0.0)
                (catch Exception e (ex-message e)))))
    (is (= "forecast :level-noise must be non-negative"
           (try (#'lat/forecast-noise-options base nil -0.2)
                (catch Exception e (ex-message e)))))
    (let [e (try (#'lat/validate-shock-bounds! nil "bad" 0.0 20.0)
                 nil
                 (catch Exception ex ex))]
      (is (= {:shock "bad"} (ex-data e)))))
  (let [m (lat/create {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                               {:id "c1" :level 0 :parents ["p"]}
                               {:id "c2" :level 0 :parents ["p"]}]}
                      (cfg {}))
        nodes (:nodes m)
        order (:order m)
        p-nodes (#'lat/forecast-select-nodes m ["p"])
        c1-nodes (#'lat/forecast-select-nodes m ["c1"])
        p-out (#'lat/forecast-output-idxs nodes order p-nodes)
        c1-out (#'lat/forecast-output-idxs nodes order c1-nodes)
        p-ids (set (map :id p-nodes))]
    (is (= (filterv #(contains? p-ids (:id (nth nodes %))) order) p-out))
    (is (= ["p"] (mapv #(:id (nth nodes %)) p-out)))
    (is (= ["c1"] (mapv #(:id (nth nodes %)) c1-out)))))

(deftest forecast-phase-fast-table-copy-and-pack
  (let [m (lat/create {:nodes [{:id "p" :level 1 :children ["c1"]}
                               {:id "c1" :level 0 :parents ["p"]}]}
                      (cfg {:channels 2 :decays [0.5 0.93]}))
        nodes (:nodes m)
        order (:order m)
        C 2 K (count (:calib-edges (:config m))) n 2 u 2.0
        dispflat (double-array (* n C))
        fracflat (double-array (* n C))
        calscale (double-array (* n C))
        calnflat (double-array (* n C K))
        calposflat (double-array (* n C K))
        tctx {:nodes nodes :order order :C C :K K :u u
              :dispflat dispflat :fracflat fracflat :calscale calscale
              :calnflat calnflat :calposflat calposflat}]
    (doseq [i (range n)]
      (let [node (nth nodes i)
            ^doubles d (:disp node)
            ^doubles fr (:frac node)
            ^doubles cs (:cal-scale node)
            ^doubles cn (:cal-n node)
            ^doubles cp (:cal-pos node)]
        (dotimes [c C]
          (aset d c (+ 1.0 (* i 10.0) c))
          (aset fr c (+ 0.25 (* c 0.5)))
          (aset cs c (+ 1.5 (* i 0.25)))
          (dotimes [k K]
            (aset cn (+ (* c K) k) (+ 100.0 i (* 10 c) k))
            (aset cp (+ (* c K) k) (+ 200.0 i (* 10 c) k))))))
    (#'lat/forecast-copy-fast-tables! tctx)
    (doseq [i (range n)]
      (let [b (* i C)
            kb (* b K)]
        (dotimes [c C]
          (is (= (/ (+ 1.0 (* i 10.0) c) u)
                 (aget ^doubles dispflat (+ b c))))
          (is (= (+ 0.25 (* c 0.5)) (aget ^doubles fracflat (+ b c))))
          (is (= (+ 1.5 (* i 0.25)) (aget ^doubles calscale (+ b c))))
          (dotimes [k K]
            (is (= (+ 100.0 i (* 10 c) k)
                   (aget ^doubles calnflat (+ kb (* c K) k))))
            (is (= (+ 200.0 i (* 10 c) k)
                   (aget ^doubles calposflat (+ kb (* c K) k))))))))
    (let [sc (* 2 C)
          total-alpha (reduce + (for [idx order]
                                  (* C (long (:k (nth nodes idx))) sc)))
          total-src (reduce + (for [idx order] (long (:k (nth nodes idx)))))
          total-ch (reduce + (for [idx order]
                               (alength ^longs (:child-idx (nth nodes idx)))))
          pctx {:nodes nodes :order order :C C :sc sc
                :muflat (double-array (* n C))
                :kappaflat (double-array (* n C))
                :loflat (double-array (* n C))
                :lcflat (double-array (* n C))
                :alphaflat (double-array total-alpha)
                :alphaoff (long-array n)
                :srcflat (long-array total-src)
                :srcoff (long-array n)
                :srccnt (long-array n)
                :chflat (long-array total-ch)
                :wflat (double-array total-ch)
                :choff (long-array n)
                :chcnt (long-array n)}]
      (#'lat/forecast-pack-params! pctx)
      (doseq [idx order]
        (let [node (nth nodes idx)
              b (* idx C)
              aoff (aget ^longs (:alphaoff pctx) idx)
              soff (aget ^longs (:srcoff pctx) idx)
              coff (aget ^longs (:choff pctx) idx)
              k (long (:k node))
              alen (* C k sc)
              nch (alength ^longs (:child-idx node))]
          (is (= (vec (for [c (range C)]
                        (aget ^doubles (:mu node) c)))
                 (vec (for [c (range C)]
                        (aget ^doubles (:muflat pctx) (+ b c))))))
          (is (= (vec (for [q (range alen)]
                        (aget ^doubles (:alpha node) q)))
                 (vec (for [q (range alen)]
                        (aget ^doubles (:alphaflat pctx) (+ aoff q))))))
          (is (= k (aget ^longs (:srccnt pctx) idx)))
          (is (= (vec (for [q (range k)]
                        (aget ^longs (:src node) q)))
                 (vec (for [q (range k)]
                        (aget ^longs (:srcflat pctx) (+ soff q))))))
          (is (= nch (aget ^longs (:chcnt pctx) idx)))
          (is (= (vec (for [q (range nch)]
                        (aget ^longs (:child-idx node) q)))
                 (vec (for [q (range nch)]
                        (aget ^longs (:chflat pctx) (+ coff q))))))
          (let [[_ weights] (#'lat/child-activity-weights node)]
            (is (= (vec (for [q (range nch)] (aget ^doubles weights q)))
                   (vec (for [q (range nch)]
                          (aget ^doubles (:wflat pctx) (+ coff q))))))))))))

(deftest forecast-phase-shock-level-and-history-steps
  (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                      (cfg {:channels 2}))
        levels (object-array [(double-array [7.0 -3.0])])
        shocks (object-array [(double-array [9.0 9.0])])
        ctx {:nodes (:nodes m) :C 2 :levels levels :shocks shocks
             :g (m/rng 11) :shock-sd 0.0 :shock-volume 20.0}]
    (#'lat/forecast-init-path-node! ctx 0)
    (is (= [0.0 0.0] (vec (aget ^doubles (aget levels 0)))))
    (is (= [1.0 1.0] (vec (aget ^doubles (aget shocks 0))))))
  (let [m (lat/create {:nodes [{:id "a" :level 0}]} (cfg {:channels 2}))
        node (lat/node m "a")
        ^doubles yb (:ybar node)]
    (aset yb 0 4.0)
    (aset yb 1 0.0)
    (let [levels (object-array [(double-array [7.0 -3.0])])
          shocks (object-array [(double-array [9.0 9.0])])
          ctx {:nodes (:nodes m) :C 2 :levels levels :shocks shocks
               :g (m/rng 11) :shock-sd 0.4 :shock-volume 20.0}
          g2 (m/rng 11)
          sd0 (* 0.4 (Math/sqrt (/ 20.0 (+ 20.0 4.0))))
          sd1 (* 0.4 (Math/sqrt (/ 20.0 (+ 20.0 0.0))))
          e0 (Math/exp (- (* sd0 (m/normal! g2)) (* 0.5 sd0 sd0)))
          e1 (Math/exp (- (* sd1 (m/normal! g2)) (* 0.5 sd1 sd1)))]
      (#'lat/forecast-init-path-node! ctx 0)
      (let [^doubles sh (aget shocks 0)]
        (is (= (Double/doubleToLongBits e0) (Double/doubleToLongBits (aget sh 0))))
        (is (= (Double/doubleToLongBits e1) (Double/doubleToLongBits (aget sh 1)))))
      (is (= [0.0 0.0] (vec (aget ^doubles (aget levels 0)))))))
  (let [levels (object-array [(double-array [1.0 2.0])])
        ctx {:levels levels :C 2 :g (m/rng 13) :step 0.25 :level-noise 0.5}
        g2 (m/rng 13)
        z0 (m/normal! g2)
        z1 (m/normal! g2)]
    (#'lat/forecast-level-node! ctx 0)
    (let [^doubles lv (aget levels 0)]
      (is (= (+ 1.0 (* 0.25 z0)) (aget lv 0)))
      (is (= (+ 2.0 (* 0.25 z1)) (aget lv 1)))))
  (let [levels (object-array [(double-array [1.0 2.0])])
        ctx {:order [0] :levels levels :C 2 :g (m/rng 13) :step 0.25
             :level-noise 0.0}
        g2 (m/rng 13)]
    (#'lat/forecast-level-step! ctx)
    (is (= [1.0 2.0] (vec (aget ^doubles (aget levels 0)))))
    (is (= (m/normal! (:g ctx)) (m/normal! g2))
        "zero level-noise consumes no RNG draws"))
  (let [ys (object-array [(double-array [4.0 2.0])])
        sim-hf (double-array [1.0 2.0 3.0 4.0])
        ctx {:ys ys :sim-hf sim-hf :decays [0.5 0.25] :C 2 :S 2 :sc 4}]
    (#'lat/forecast-history-node! ctx 0)
    (is (= [2.5 2.0 3.75 2.5]
           (vec (for [i (range 4)] (aget sim-hf i))))
        "history step matches scale-major, channel-minor decay formula")))

(deftest forecast-phase-accumulate-draw-copy-and-summary
  (let [C 2 sims 3 horizon 2
        y (double-array [1.0 0.5])
        ys (object-array [y])
        totals (object-array [(object-array [(double-array sims)
                                             (double-array sims)])])
        paths (object-array [(object-array [(double-array (* sims horizon))
                                            (double-array (* sims horizon))])])
        ctx {:ys ys :totals totals :paths paths :paths? true :C C
             :horizon horizon}]
    (aset ^doubles (aget ^objects (aget totals 0) 0) 1 2.0)
    (#'lat/forecast-accum-node! ctx 0 1 0)
    (is (= 3.0 (aget ^doubles (aget ^objects (aget totals 0) 0) 1)))
    (is (= 0.5 (aget ^doubles (aget ^objects (aget totals 0) 1) 1)))
    (is (= 1.0 (aget ^doubles (aget ^objects (aget paths 0) 0) 2)))
    (is (= 0.5 (aget ^doubles (aget ^objects (aget paths 0) 1) 2))))
  (let [m (lat/create {:nodes [{:id "a" :level 0}]}
                      (cfg {:channels 2}))
        node (lat/node m "a")
        ys (object-array [(double-array 2)])
        shocks (object-array [(double-array [1.5 0.5])])
        levels (object-array [(double-array [0.2 -0.1])])
        ratesflat (double-array [2.0 0.5])
        scratch (:scratch m)
        edges ^doubles (:cal-edges scratch)
        sy ^doubles (:pav-y scratch)
        sw ^doubles (:pav-w scratch)
        st ^longs (:pav-t scratch)
        ctx {:model m :nodes (:nodes m) :ys ys :shocks shocks :levels levels
             :ratesflat ratesflat :g (m/rng 21) :C 2 :level-noise 1.0
             :edges edges :sy sy :sw sw :st st :u 1.0}
        g2 (m/rng 21)
        half-var 0.5
        expected (double-array 2)]
    (let [^doubles lv (aget levels 0)]
      (dotimes [c 2]
        (let [lf (Math/exp (- (aget lv c) half-var))
              eff (* (aget ratesflat c) (aget ^doubles (aget shocks 0) c) lf)]
          (aset expected c
                (#'lat/draw-sim-count m node c eff g2 edges sy sw st 1.0)))))
    (#'lat/forecast-draw-node! ctx 0 half-var)
    (is (= (arr-bits expected) (arr-bits (aget ^doubles (aget ys 0))))
        "non-fast draw matches draw-sim-count with level/shock effects"))
  (let [C 2 sims 3 output-idxs [1]
        totflat (double-array (* (count output-idxs) C sims))
        ta (double-array sims)
        tb (double-array sims)
        totals (object-array [nil (object-array [ta tb])])
        ctx {:output-idxs output-idxs :totals totals :C C :sims sims
             :totflat totflat}]
    (dotimes [i 6] (aset totflat i (+ 1.0 i)))
    (#'lat/forecast-copy-fast-totals! ctx)
    (is (= [1.0 2.0 3.0] (vec (for [i (range sims)] (aget ta i)))))
    (is (= [4.0 5.0 6.0] (vec (for [i (range sims)] (aget tb i))))))
  (let [sims 10 C 2 horizon 2
        a0 (double-array (range 10))
        a1 (double-array (map #(if (even? %) 5.0 0.0) (range 10)))
        tot (object-array [a0 a1])
        p0 (double-array (* sims horizon))
        p1 (double-array (* sims horizon))
        paths (object-array [(object-array [p0 p1])])
        totals (object-array [tot])
        ctx {:index {"a" 0} :totals totals :paths paths :paths? true
             :samples? true :C C :sims sims :horizon horizon
             :forecast-nodes [{:id "a"}]}]
    (let [[id res] (#'lat/forecast-summary-node! ctx {:id "a"})]
      (is (= "a" id))
      (is (= 4.5 (aget ^doubles (:mean res) 0)))
      (is (= 2.5 (aget ^doubles (:mean res) 1)))
      (is (= (/ 9.0 10.0) (aget ^doubles (:p-any res) 0)))
      (is (= 0.5 (aget ^doubles (:p-any res) 1)))
      (is (= 1.0 (aget ^doubles (:lo res) 0)))
      (is (= 9.0 (aget ^doubles (:hi res) 0)))
      (is (= 0.0 (aget ^doubles (:lo res) 1)))
      (is (= 5.0 (aget ^doubles (:hi res) 1)))
      (is (identical? a0 (first (:samples res))))
      (is (identical? p0 (first (:paths res)))))
    (let [out (#'lat/forecast-summarize! ctx)]
      (is (= #{"a"} (set (keys out))))
      (is (= 4.5 (aget ^doubles (:mean (get out "a")) 0))))))

(deftest observe-phase-constant-dispersion-updates-calib-table-only
  (doseq [small? [true false]]
    (let [cfg0 (cfg {:channels 2 :disp-update :constant-rate :calib? true
                     :disp-rate 0.2 :disp-rate-min 0.005
                     :disp-min 0.05 :disp-max 100.0})
          m (lat/create {:nodes [{:id "a" :level 0}]} cfg0)
          node (lat/node m "a")
          K (count (:calib-edges (:config m)))
          edges (double-array (map double (:calib-edges (:config m))))
          y (double-array [5.0 0.5])
          ^doubles frac (:frac node)
          ^doubles disp (:disp node)
          ^doubles calibpred (:calib-pred node)
          ^doubles lam (:lam node)
          ^doubles caln (:cal-n node)
          ^doubles calpos (:cal-pos node)
          ^doubles calscale (:cal-scale node)
          cd-dp (double-array [0.9 0.05 100.0 0.2 0.005 0.5])
          cd-ip (long-array [2 K 1])
          lctx {:small? small? :const-disp? true :calib? true :C 2
                :unit 0.5 :disp-rate 0.2 :cal-edges-arr edges
                :cd-ip cd-ip :cd-dp cd-dp}]
      (aset frac 0 0.0)
      (aset frac 1 1.0)
      (aset disp 0 3.0)
      (aset disp 1 1.0)
      (aset calibpred 0 4.0)
      (aset calibpred 1 0.5)
      (aset lam 0 4.0)
      (aset lam 1 0.5)
      (dotimes [i (* 2 K)] (aset caln i 0.0) (aset calpos i 0.0))
      (aset calscale 0 1.0)
      (aset calscale 1 1.0)
      (dotimes [c 2] (aset ^doubles (:obs node) c 10.0))
      (#'lat/observe-calibrate-disp! lctx node y)
      (is (= (+ (* (- 1.0 0.2) 3.0)
                (* 0.2 (/ (* (- 5.0 4.0) (- 5.0 4.0)) (Math/max 0.5 4.0))))
             (aget disp 0))
          (str "constant-rate ch0 small?=" small?))
      (is (= (+ (* (- 1.0 0.2) 1.0)
                (* 0.2 (/ (* (- 0.5 0.5) (- 0.5 0.5)) (Math/max 0.5 0.5))))
             (aget disp 1))
          (str "constant-rate ch1 small?=" small?))
      (is (zero? (aget caln 0)) "integer channel keeps zero calibration table")
      (is (zero? (aget calpos 0)))
      (is (= 1.0 (aget calscale 0)) "skipped channel keeps calibration scale")
      (let [raw-p (- 1.0 (Math/exp (- (* 0.5 (Math/log 2.0)))))
            b (loop [i 0]
                (if (< i K)
                  (if (<= raw-p (aget edges i)) i (recur (inc i)))
                  (dec K)))
            inv (/ 1.0 0.9)]
        (is (= inv (aget caln (+ K b)))
            (str "fractional channel updates calib table small?=" small?))
        (is (= inv (aget calpos (+ K b))))
        (is (every? zero? (for [i (range K)] (aget caln i)))
            "integer row remains untouched")
        (is (= 0.9 (aget calscale 1)))))))

(deftest constant-rate-posterior-nb-skips-unused-calib-and-integer-res-hist
  (let [m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array [(double (mod t 3))])}))
                  (lat/create {:nodes [{:id "a" :level 0}]}
                              {:channels 1 :forecast-mode :posterior-nb})
                  (range 20))
        node (lat/node m "a")
        caln (:cal-n node)
        calpos (:cal-pos node)
        disp (:disp node)]
    (is (zero? (reduce + (arr-vec caln)))
        "constant-rate posterior-nb integer channel skips exceedance table")
    (is (zero? (reduce + (arr-vec calpos))))
    (is (every? #(and (>= (double %) 0.0) (< (double %) 1e30))
                (arr-vec disp)))
    (let [f1 (lat/forecast m {:sims 48 :seed 7 :samples? true})
          f2 (lat/forecast m {:sims 48 :seed 7 :samples? true})]
      (is (= (mapv vec (get-in f1 ["a" :samples]))
             (mapv vec (get-in f2 ["a" :samples]))))))
  (let [m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array [0.5])}))
                  (lat/create {:nodes [{:id "a" :level 0}]}
                              {:channels 1 :forecast-mode :posterior-nb})
                  (range 12))
        node (lat/node m "a")]
    (is (pos? (reduce + (arr-vec (:cal-n node))))
        "fractional posterior-nb channel still learns exceedance table")
    (is (pos? (aget ^doubles (:res-total node) 0))
        "fractional posterior-nb channel still updates residual histogram")))

(deftest posterior-nb-flat-buffer-microbench
  (let [g (m/rng 9101)
        struct {:nodes [{:id "c1" :kind :leaf :level 0 :parents ["p"]}
                        {:id "c2" :kind :leaf :level 0 :parents ["p"]}
                        {:id "p" :kind :country :level 1 :children ["c1" "c2"]}]}
        m (reduce (fn [mm t]
                    (let [c1 (if (zero? (mod (+ t 1) 5))
                               (+ 0.25 (* 0.5 (mod t 3)))
                               (double (m/poisson! g (if (< t 20) 1.5 3.0))))
                          c2 (double (m/poisson! g 1.2))
                          pv (+ c1 c2 (double (m/poisson! g 0.5)))]
                      (lat/observe! mm t
                                    {"c1" (double-array [c1 (+ 0.5 (double (mod t 4)))])
                                     "c2" (double-array [c2 0.25])
                                     "p" (double-array [pv (+ 1.0 c1)])})))
                  (lat/create struct {:channels 2 :forecast-mode :posterior-nb
                                      :bottom-up #{:country} :cusum-enabled true})
                  (range 35))
        opts {:sims 400 :seed 11 :horizon 4 :samples? true :paths? true}
        bench (fn []
                (dotimes [_ 3] (lat/forecast m opts))
                (let [reps 5
                      t0 (System/nanoTime)]
                  (dotimes [_ reps] (lat/forecast m opts))
                  (/ (- (System/nanoTime) t0) 1e6 reps)))
        ms (bench)]
    (println (format "posterior-nb 3-node 2ch sims=400 h=4 avg %.2f ms"
                     (double ms)))
    ;; Baseline boxed persistent-vector loop measured ~19-21 ms on this
    ;; workload; flat native kernel measures ~4.5-5 ms (bit-identical draws).
    ;; Timing is informational by default (CI/load-sensitive), gated with
    ;; HOLON_PERF_ASSERT=1.
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< ms 15.0)
          (str "posterior-nb forecast " ms " ms suggests boxed simulation loop")))))

(defn- node-array-copy [node]
  (into {}
        (for [k [:h :obs :ybar :mu :alpha :lam-own :lam :lam-ch :chsum :calib-pred]]
          [k (vec (get node k))])))

(deftest perceptual-observation-does-not-zero-fill-inactive-siblings
  (let [struct {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                        {:id "c1" :level 0}
                        {:id "c2" :level 0}]}
        mk (fn [] (lat/create struct (cfg {:alpha-l1 0.0 :prior-normalize :total})))
        obs (fn [v] (double-array [(double v)]))
        seed-model (fn []
                     (reduce (fn [m t]
                               (lat/observe! m t
                                             {"p" (obs 5.0) "c1" (obs 5.0) "c2" (obs 5.0)}
                                             {:active ["p" "c1" "c2"]}))
                             (mk) (range 3)))
        c2-before (node-array-copy (lat/node (seed-model) "c2"))
        bins0 3
        mp (reduce (fn [m t]
                     (lat/observe! m t {"p" (obs 2.0) "c1" (obs 2.0)}
                                   {:active ["p" "c1"]
                                    :observation-mode :perceptual}))
                   (seed-model) (range 3 10))
        mc (reduce (fn [m t]
                     (lat/observe! m t {"p" (obs 2.0) "c1" (obs 2.0)}
                                   {:active ["p" "c1"]}))
                   (seed-model) (range 3 10))]
    (is (= c2-before (node-array-copy (lat/node mp "c2")))
        "inactive sibling is not fed zero observations or updated")
    (is (not= c2-before (node-array-copy (lat/node mc "c2")))
        "default calendar mode still zero-fills absent children")
    (is (= (+ bins0 7) (long (get-in mp [:stats :bins])))
        "calendar bins advance once per contextual observation")
    (is (> (aget ^doubles (:obs (lat/node mp "c1")) 0) 3.0))
    (is (> (aget ^doubles (:obs (lat/node mp "p")) 0) 3.0))
    (is (thrown? Exception
                 (lat/observe! (seed-model) 10 {"p" (obs 1.0)}
                               {:observation-mode :bogus})))))

(deftest perceptual-multi-child-prediction-calibration-and-cusum-stable
  (let [children ["c1" "c2" "c3"]
        struct {:nodes [{:id "p" :level 1 :children children}
                        {:id "c1" :level 0}
                        {:id "c2" :level 0}
                        {:id "c3" :level 0}]}
        config (cfg {:channels 1
                     :decays [0.5 0.93]
                     :prior-weight 1.0
                     :alpha-l1 0.0
                     :prior-normalize :total
                     :cusum-enabled true
                     :cusum-h 4.5
                     :cusum-disp-power 1.0})
        m (reduce (fn [model t]
                    (let [ch (nth children (mod (long t) 3))]
                      (lat/observe! model t
                                    {ch (double-array [2.0])
                                     "p" (double-array [2.0])}
                                    {:active [ch "p"]
                                     :observation-mode :perceptual})))
                  (lat/create struct config)
                  (range 120))
        rates (lat/predict-rates m)
        parent-pred (aget ^doubles (get rates "p") 0)
        child-preds (mapv #(aget ^doubles (get rates %) 0) children)
        pnode (lat/node m "p")
        parent-calib (aget ^doubles (:calib-pred pnode) 0)
        parent-disp (aget ^doubles (:disp pnode) 0)]
    (testing "parent prediction reflects each observed fine child's shared activity"
      (is (every? #(< (Math/abs (- 2.0 (double %))) 0.5) child-preds)
          (str "child predictions " child-preds))
      (is (< (Math/abs (- 2.0 (double parent-pred))) 0.5)
          (str "parent prediction " parent-pred " should track observed children, not sum siblings"))
      (is (< (Math/abs (- 2.0 (double parent-calib))) 0.5)
          (str "parent issued calibration rate " parent-calib)))
    (testing "calibration dispersion and CUSUM stay stable across fine siblings"
      (is (< parent-disp 1.15)
          (str "parent dispersion " parent-disp " should not be inflated by sibling sum"))
      (is (= -1 (lat/regime-flag m "p" 0)))
      (is (zero? (double (lat/regime-strength m "p" 0)))))))

(deftest calendar-mode-ignores-child-coobservation-weights
  (let [struct {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                        {:id "c1" :level 0}
                        {:id "c2" :level 0}]}
        cfg (cfg {:channels 1 :cusum-enabled false})
        m (lat/create struct cfg)
        pnode (lat/node m "p")
        cw (var-get (resolve 'holon.lattice.model/child-activity-weights))]
    (aset ^doubles (:obs pnode) 0 5.0)
    (aset ^doubles (:child-coobs pnode) 0 5.0)
    (aset ^doubles (:child-coobs pnode) 1 0.0)
    (is (= [1.0 1.0] (vec (second (cw pnode))))
        "calendar parents use unweighted child aggregation")
    (aset ^doubles (:child-coobs pnode) 0 3.0)
    (is (= [1.0 1.0] (vec (second (cw pnode)))))
    (let [mp (lat/create struct cfg)
          mp (lat/observe! mp 0 {"p" (double-array [5.0]) "c1" (double-array [2.0])}
                           {:observation-mode :perceptual})
          pp (lat/node mp "p")]
      (is (true? (:perceptual? pp)))
      (is (every? #(<= 0.0 (double %) 1.0)
                  (second (cw pp)))))))

(deftest perceptual-coarse-forecasts-reconcile-across-samplers
  (let [children ["c1" "c2" "c3"]
        struct {:nodes [{:id "p" :level 1 :children children}
                        {:id "c1" :level 0}
                        {:id "c2" :level 0}
                        {:id "c3" :level 0}]}
        config (cfg {:channels 1
                     :decays [0.5 0.93]
                     :prior-weight 1.0
                     :alpha-l1 0.0
                     :prior-normalize :total
                     :cusum-enabled false
                     :forecast-mode :posterior-nb})
        m (reduce (fn [model t]
                    (let [ch (nth children (mod (long t) 3))]
                      (lat/observe! model t
                                    {ch (double-array [2.0])
                                     "p" (double-array [2.0])}
                                    {:active [ch "p"]
                                     :observation-mode :perceptual})))
                  (lat/create struct config)
                  (range 120))
        rates (lat/predict-rates m)
        parent-pred (aget ^doubles (get rates "p") 0)
        pnb1 (aget ^doubles (:mean (get (lat/forecast
                                         m {:sims 2000 :seed 1}) "p")) 0)
        pnb4-map (lat/forecast m {:sims 2000 :seed 1 :horizon 4})
        pnb4 (aget ^doubles (:mean (get pnb4-map "p")) 0)
        child4 (mapv #(aget ^doubles (:mean (get pnb4-map %)) 0) children)
        child4-mean (/ (reduce + 0.0 child4) (double (count children)))
        slow4 (aget ^doubles
                    (:mean (get (lat/forecast
                                 (assoc-in m [:config :forecast-mode] :per-channel)
                                 {:sims 2000 :seed 1 :horizon 4})
                                "p")) 0)
        pnode (lat/node m "p")]
    (is (= [40.0 40.0 40.0] (vec (:child-coobs pnode)))
        "per-edge co-observations split parent exposure across fine children")
    (is (< (Math/abs (- 2.0 (double parent-pred))) 0.5))
    (is (< (Math/abs (- (double parent-pred) (double pnb1))) 0.35)
        (str "posterior-nb horizon-1 parent " pnb1
             " must reconcile to predict-rates " parent-pred))
    (is (< (Math/abs (- (double pnb4) (double child4-mean))) 1.2)
        (str "posterior-nb multistep parent " pnb4
             " should track weighted child average " child4-mean))
    (is (< (Math/abs (- (double slow4) (double child4-mean))) 1.2)
        (str "multistep parent " slow4
             " should match posterior-nb weighted aggregation"))))

(deftest perceptual-shared-children-use-per-parent-coobservations
  (let [config (cfg {:channels 1
                     :decays [0.5 0.93]
                     :prior-weight 1.0
                     :alpha-l1 0.0
                     :prior-normalize :total
                     :cusum-enabled false
                     :forecast-mode :posterior-nb})
        mk (fn []
             (let [m0 (lat/create
                       {:nodes [{:id "p1" :level 1}
                                {:id "p2" :level 1}
                                {:id "c1" :level 0}
                                {:id "c2" :level 0}]}
                       config)]
               (-> m0
                   (lat/link-child! "p1" "c1")
                   (lat/link-child! "p2" "c1")
                   (lat/link-child! "p1" "c2")
                   (lat/link-child! "p2" "c2"))))
        m (reduce (fn [model t]
                    (let [k (mod (long t) 4)
                          pid (if (contains? #{0 2} k) "p1" "p2")
                          cid (if (contains? #{0 1} k) "c1" "c2")
                          v (if (= cid "c1") 2.0 6.0)]
                      (lat/observe! model t
                                    {pid (double-array [v])
                                     cid (double-array [v])}
                                    {:observation-mode :perceptual})))
                  (mk) (range 40))
        rates (lat/predict-rates m)
        f1 (lat/forecast m {:sims 1000 :seed 1})
        f4 (lat/forecast m {:sims 1000 :seed 1 :horizon 4})
        slow4 (lat/forecast
               (assoc-in m [:config :forecast-mode] :per-channel)
               {:sims 1000 :seed 1 :horizon 4})
        mean1 (fn [fc id] (aget ^doubles (:mean (get fc id)) 0))
        child-pnb1 (/ (+ (mean1 f1 "c1") (mean1 f1 "c2")) 2.0)
        child-pnb4 (/ (+ (mean1 f4 "c1") (mean1 f4 "c2")) 2.0)
        child-slow4 (/ (+ (mean1 slow4 "c1") (mean1 slow4 "c2")) 2.0)]
    (is (= [10.0 10.0] (vec (:child-coobs (lat/node m "p1")))))
    (is (= [10.0 10.0] (vec (:child-coobs (lat/node m "p2")))))
    (is (= [20.0] (vec (:obs (lat/node m "c1"))))
        "shared child keeps its total observation count without per-edge overcount")
    (doseq [pid ["p1" "p2"]]
      (is (< (Math/abs (- (aget ^doubles (get rates pid) 0)
                          (double child-pnb1)))
             0.8)
          (str pid " predict-rates should use per-edge weights"))
      (is (< (Math/abs (- (mean1 f1 pid) (double child-pnb1))) 0.8)
          (str pid " posterior-nb horizon-1 should use per-edge weights"))
      (is (< (Math/abs (- (mean1 f4 pid) (double child-pnb4))) 1.5)
          (str pid " posterior-nb multistep should use per-edge weights"))
      (is (< (Math/abs (- (mean1 slow4 pid) (double child-slow4))) 1.5)
          (str pid " multistep should use per-edge weights"))))
  (testing "link-child! extends per-edge counts preserving existing edges"
    (let [m0 (lat/create {:nodes [{:id "p" :level 1 :children ["c1"]}
                                  {:id "c1" :level 0}
                                  {:id "c2" :level 0}]}
                         (cfg {:channels 1 :cusum-enabled false}))
          m1 (reduce (fn [model t]
                       (lat/observe! model t
                                     {"p" (double-array [2.0])
                                      "c1" (double-array [2.0])}
                                     {:active ["p" "c1"]
                                      :observation-mode :perceptual}))
                     m0 (range 5))
          m2 (lat/link-child! m1 "p" "c2")
          m2-coobs (vec (:child-coobs (lat/node m2 "p")))
          m3 (reduce (fn [model t]
                       (lat/observe! model t
                                     {"p" (double-array [4.0])
                                      "c2" (double-array [4.0])}
                                     {:active ["p" "c2"]
                                      :observation-mode :perceptual}))
                     m2 (range 5 10))]
      (is (= [5.0] (vec (:child-coobs (lat/node m1 "p")))))
      (is (= [5.0 0.0] m2-coobs))
      (is (= [5.0 5.0] (vec (:child-coobs (lat/node m3 "p"))))))))

(deftest perceptual-all-same-child-activity-keeps-all-weights
  (let [children ["c1" "c2"]
        struct {:nodes [{:id "p" :level 1 :children children}
                        {:id "c1" :level 0}
                        {:id "c2" :level 0}]}
        config (cfg {:channels 1
                     :decays [0.5 0.93]
                     :prior-weight 1.0
                     :alpha-l1 0.0
                     :prior-normalize :total
                     :cusum-enabled false
                     :forecast-mode :posterior-nb})
        m (reduce (fn [model t]
                    (lat/observe! model t
                                  {"p" (double-array [5.0])
                                   "c1" (double-array [2.0])
                                   "c2" (double-array [3.0])}
                                  {:active ["p" "c1" "c2"]
                                   :observation-mode :perceptual}))
                  (lat/create struct config) (range 80))
        pnode (lat/node m "p")
        rates (lat/predict-rates m)
        f1 (lat/forecast m {:sims 2000 :seed 1})
        f4 (lat/forecast m {:sims 2000 :seed 1 :horizon 4})
        mean4 (fn [fc id] (aget ^doubles (:mean (get fc id)) 0))
        sum4 (+ (mean4 f4 "c1") (mean4 f4 "c2"))]
    (is (= [80.0 80.0] (vec (:child-coobs pnode))))
    (is (< (Math/abs (- 5.0 (aget ^doubles (get rates "p") 0))) 0.6))
    (is (< (Math/abs (- 5.0 (mean4 f1 "p"))) 0.6))
    (is (> (double (mean4 f4 "p")) 19.0)
        "all-observed children keep weight 1 each and sum bottom-up")
    (is (< (Math/abs (- (mean4 f4 "p") (double sum4))) 1.0)))
  (testing "equal partial shares are retained rather than bypassed"
    (let [struct {:nodes [{:id "p" :level 1 :children ["c1" "c2"]}
                          {:id "c1" :level 0}
                          {:id "c2" :level 0}]}
          config (cfg {:channels 1 :cusum-enabled false})
          m (reduce (fn [model t]
                      (let [ch (if (even? (long t)) "c1" "c2")]
                        (lat/observe! model t
                                      {"p" (double-array [2.0])
                                       ch (double-array [2.0])}
                                      {:active ["p" ch]
                                       :observation-mode :perceptual})))
                    (lat/create struct config) (range 20))]
      (is (= [10.0 10.0] (vec (:child-coobs (lat/node m "p")))))
      (is (< (Math/abs (- 2.0 (aget ^doubles (get (lat/predict-rates m) "p") 0)))
             0.6)))))

(deftest action-conditioned-transition-learns-and-forecasts
  (let [m0 (lat/create {:nodes [{:id "dst" :level 0}]}
                       (cfg {:action-count 2 :action-prior-weight 2.0
                             :action-forget 0.95 :cusum-enabled false}))
        m (reduce (fn [mm t]
                    (let [a (mod t 2)
                          y (if (zero? a) 4.0 1.0)]
                      (lat/observe! mm t {"dst" (double-array [y])} {:action a})))
                  m0 (range 300))
        ma (lat/action-multiplier m "dst" 0 0)
        mb (lat/action-multiplier m "dst" 0 1)
        tr0 (get (lat/action-transition m 0) "dst")
        tr1 (get (lat/action-transition m 1) "dst")
        base (get (lat/predict-rates m) "dst")
        pol (get (lat/policy-transition m {0 0.25 1 0.75}) "dst")
        f0 (get (lat/forecast m {:sims 400 :seed 7 :action 0}) "dst")
        f1 (get (lat/forecast m {:sims 400 :seed 7 :action 1}) "dst")]
    (is (> ma 1.2) (str "action 0 multiplier " ma))
    (is (< mb 0.8) (str "action 1 multiplier " mb))
    (is (> ma mb))
    (is (< (Math/abs (- (aget tr0 0) (* (aget base 0) ma))) 1e-9))
    (is (< (Math/abs (- (aget tr1 0) (* (aget base 0) mb))) 1e-9))
    (is (< (Math/abs (- (aget pol 0)
                         (+ (* 0.25 (aget tr0 0)) (* 0.75 (aget tr1 0))))) 1e-9))
    (is (> (aget ^doubles (:mean f0) 0)
           (aget ^doubles (:mean f1) 0)))
    (is (thrown? Exception (lat/action-transition m 2)))
    (is (thrown? Exception (lat/observe! m 300 {"dst" (double-array [1.0])} {:action 2})))
    (is (thrown? Exception (lat/create {:nodes [{:id "dst" :level 0}]}
                                       {:action-count -1})))
    (is (thrown? Exception (lat/forecast m {:sims 32 :action 1 :horizon 2})))))

(deftest forecast-quantiles-use-interior-draws-at-configured-sims
  (let [m (reduce (fn [mm t]
                    (lat/observe! mm t {"dst" (double-array [(double (nth [4.0 8.0 12.0]
                                                                           (mod t 3)))])}))
                  (lat/create {:nodes [{:id "dst" :level 0}]}
                              (cfg {:cusum-enabled false :coverage? false
                                    :disp-min 1.0 :disp-max 1.0}))
                  (range 40))
        f8 (get (lat/forecast m {:sims 8 :seed 3 :samples? true}) "dst")
        f64 (get (lat/forecast m {:sims 64 :seed 3 :samples? true}) "dst")
        s8 (vec (aget ^objects (:samples f8) 0))
        s64 (vec (aget ^objects (:samples f64) 0))]
    (is (= (apply min s8) (aget ^doubles (:lo f8) 0))
        "8 draws collapse the 10% sample quantile to the sample min")
    (is (= (apply max s8) (aget ^doubles (:hi f8) 0))
        "8 draws collapse the 90% sample quantile to the sample max")
    (is (not= (apply min s64) (aget ^doubles (:lo f64) 0))
        "64-draw lo is an interior 10% quantile, not the sample min")
    (is (not= (apply max s64) (aget ^doubles (:hi f64) 0))
        "64-draw hi is an interior 90% quantile, not the sample max")))
