(ns holon.scope.runtime-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.hierarchy-runtime :as hierarchy-runtime]
            [holon.lattice.model :as lat]
            [holon.rng :as rng]
            [holon.scope.discover :as scope]
            [holon.scope.runtime :as rt]
            [holon.sensorimotor.runtime :as sensorimotor]
            [holon.sensorimotor.runtime-test :as sensorimotor-test]))

(defn- cfg
  ([] (cfg {}))
  ([overrides]
   (merge {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95 :prior-weight 6.0
           :share {:mu 0.8 :self-same 0.6 :self-cross 0.01 :parent-same 0.05 :parent-cross 0.002
                   :neighbor-same 0.08 :neighbor-cross 0.001}
           :scale-split [0.6 0.4] :max-branching 0.95}
          overrides)))

(defn- variant [rng base noise]
  (let [keep (mapv base (rng/sample-indices rng (count base) 12))
        filler (rng/sample-indices rng (count noise) 8)
        bits (into (set keep) (map #(nth noise (long %)) filler))]
    (vec (sort bits))))

(deftest runtime-creates-lattice-nodes-as-scopes-appear
  (let [r (rng/make-rng 96)
        fam-a (vec (range 0 20))
        fam-b (vec (range 40 60))
        noise (vec (range 80 120))
        r0 (rt/make-runtime {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1} (cfg {}))
        steps (concat (for [_ (range 4)] [:a (variant r fam-a noise)])
                      (for [_ (range 4)] [:b (variant r fam-b noise)])
                      (for [_ (range 2)] [:a (variant r fam-a noise)]))
        [r1 infos]
        (reduce (fn [[rt infos] [fam sdr]]
                  (let [obs (double-array [(if (= fam :a) 2.0 0.3)])
                        [rt' info] (rt/observe! rt sdr obs)]
                    [rt' (conj infos (assoc info :fam fam))]))
                [r0 []] steps)
        model (:model r1)
        sc (:scope r1)
        coarse (filter #(= 1 (:level %)) (:nodes model))
        fine (filter #(= 0 (:level %)) (:nodes model))
        rates (lat/predict-rates model)]
    (testing "nodes are created dynamically, one per discovered scope"
      (is (= [true true] (:created (first infos))))
      (is (= (+ (count coarse) (count fine)) (count (:nodes model))))
      (is (= 2 (count coarse)))
      (is (> (count fine) 2)))
    (testing "fine nodes are children of their coarse parent"
      (is (every? #(seq (:children %)) coarse))
      (is (every? #(seq (:parents %)) fine))
      (is (= (count fine) (reduce + (map #(count (:children %)) coarse)))))
    (testing "observations reach the nodes and rates are issued for all of them"
      (is (= (set (map :id (:nodes model))) (set (keys rates))))
      (is (every? #(>= (aget ^doubles (get rates (:id %)) 0) 0.0) (:nodes model)))
      (is (every? #(> (aget ^doubles (:ybar % 0) 0) 0.0) (:nodes model))))))

(deftest runtime-links-existing-fine-scope-under-new-coarse-parent
  (let [r0 (rt/make-runtime {:n 128 :fine-threshold 0.2 :coarse-threshold 0.95 :alpha 0.05}
                            (cfg {}))
        a (long-array (range 20))
        b (long-array (concat (range 18) [100 101])) ;; fine matches, coarse novel
        obs (double-array [0.5])
        step (fn [r sdr] (first (rt/observe! r sdr obs)))
        r1 (step r0 a)   ;; coarse 0, fine 0
        r2 (step r1 b)   ;; coarse 1, same fine 0
        r3 (step r2 a)
        model (:model r3)
        coarse (filter #(= 1 (:level %)) (:nodes model))
        fine (filter #(= 0 (:level %)) (:nodes model))]
    (is (= 2 (count coarse)))
    (is (= 1 (count fine)) "the same fine cluster is reused")
    (is (every? #(seq (:children %)) coarse)
        "both coarse parents link to the existing fine child")
    (is (= 2 (count (:parents (first fine)))) "the fine node gains both coarse parents")
    (is (= 3 (long (:k (first fine)))) "self plus both parent sources")
    (is (every? #(contains? (lat/predict-rates model) (:id %)) (:nodes model)))
    (is (every? #(pos? (aget ^doubles (:obs %) 0)) (:nodes model))
        "active nodes were updated when their scopes appeared")))

(deftest force-new-observation-allocates-fresh-linked-scopes
  (let [r0 (rt/make-runtime {:n 128 :fine-threshold 0.01 :coarse-threshold 0.01 :alpha 0.01}
                            (cfg {}))
        sdr (long-array (range 20))
        obs (double-array [1.0])
        r1 (first (rt/observe! r0 sdr obs))
        r2 (first (rt/observe! r1 sdr obs {:force-new? true}))
        model (:model r2)
        sc (:scope r2)
        coarse (filter #(= 1 (:level %)) (:nodes model))
        fine (filter #(= 0 (:level %)) (:nodes model))]
    (is (= 2 (scope/fine-count sc)))
    (is (= 2 (scope/coarse-count sc)))
    (is (= 2 (count coarse)))
    (is (= 2 (count fine)))
    (is (every? #(seq (:children %)) coarse))
    (is (every? #(seq (:parents %)) fine))
    (is (= (count fine) (reduce + (map #(count (:children %)) coarse))))))


(deftest forced-growth-nodes-are-observed-and-revisited
  (let [r0 (rt/make-runtime {:n 128 :fine-threshold 0.01 :coarse-threshold 0.01 :alpha 0.01}
                            (cfg {}))
        sdr (long-array (range 20))
        obs (double-array [1.0])
        [r1 i1] (rt/observe! r0 sdr obs)
        [r2 i2] (rt/observe! r1 sdr obs {:force-new? true})
        [r3 i3] (rt/observe! r2 sdr obs)
        model (:model r3)
        forced-node (lat/node model (:node i2))
        forced-coarse (lat/node model (:coarse-node i2))]
    (is (not= (:node i1) (:node i2)))
    (is (= (:node i2) (:node i3)))
    (is (= (:coarse-node i2) (:coarse-node i3)))
    (is (> (aget ^doubles (:obs forced-node) 0) 1.0)
        "the forced node is observed at creation and revisited")
    (is (> (aget ^doubles (:obs forced-coarse) 0) 1.0))))

(deftest runtime-perceptual-observation-leaves-inactive-siblings-unobserved
  (let [r0 (rt/make-runtime {:n 128 :fine-threshold 0.8 :coarse-threshold 0.25 :alpha 0.05}
                            (cfg {}))
        a (long-array (range 0 24))
        b (long-array (sort (concat (range 4 20) (range 90 98))))
        obs (double-array [1.0])
        [r1 i1] (rt/observe! r0 a obs)
        [r2 i2] (rt/observe! r1 b obs)
        model0 (:model r2)
        b-id (:node i2)
        b-copy (fn [m]
                 (let [n (lat/node m b-id)]
                   (into {}
                         (for [k [:h :obs :ybar :mu :alpha :lam :calib-pred]]
                           [k (vec (get n k))]))))
        before (b-copy model0)
        bins0 (long (get-in model0 [:stats :bins]))
        r3 (reduce (fn [r _] (first (rt/observe! r a obs))) r2 (range 4))
        model (:model r3)
        fine (filter #(= 0 (:level %)) (:nodes model))
        coarse (filter #(= 1 (:level %)) (:nodes model))]
    (is (= 1 (count coarse)) "the two fine scopes share one coarse parent")
    (is (= 2 (count fine)))
    (is (= before (b-copy model))
        "inactive sibling fine scope is not zero-filled or updated")
    (is (= (+ bins0 4) (long (get-in model [:stats :bins]))))
    (is (> (aget ^doubles (:obs (lat/node model (:node i1))) 0) 1.0))
    (is (> (aget ^doubles (:obs (lat/node model (:coarse-node i1))) 0) 1.0))))

(def ^:private quick-to-alarm
  "A channel is watched after 10 bins, and noise does not make it less strict."
  {:cusum-warmup 10 :cusum-disp-power 0.0})

(deftest alarms-of-the-lattice-are-found-in-the-runtime-that-holds-it
  (let [sdr (long-array (range 20))
        [_ found] (reduce (fn [[r found] v]
                            (let [[r _] (rt/observe! r sdr (double-array [v]))]
                              [r (conj found [(rt/regime-alarms r) (rt/regime-alarms (:model r))])]))
                          [(rt/make-runtime {:n 128} (cfg quick-to-alarm)) []]
                          (concat (repeat 14 1.0) (repeat 2 12.0)))]
    (is (every? empty? (mapcat identity (take 15 found))) "nothing changed yet")
    (is (= #{"scope/c0" "scope/f0"} (set (map :id (first (peek found))))))
    (is (every? (fn [[of-runtime of-model]] (= of-runtime of-model)) found)
        "a model is still taken as such")))

(deftest an-alarm-in-the-scope-is-the-shock-residual-of-that-step
  (let [calm 14
        opts (-> (@#'sensorimotor-test/synthetic-opts)
                 (assoc-in [:config :scope-observation-fn]
                           (fn [ctx] (double-array [(if (< (long (:step ctx)) calm) 1.0 12.0)])))
                 (assoc-in [:initial :scope]
                           (rt/make-runtime
                            {:n 16 :fine-threshold 0.9 :coarse-threshold 0.0 :alpha 0.05}
                            (cfg (assoc quick-to-alarm :action-count 2 :action-forget 0.9
                                        :action-prior-weight 1.0)))))
        residual (atom nil)
        original hierarchy-runtime/attach-inference
        steps (with-redefs [hierarchy-runtime/attach-inference
                            (fn [ctx runtime]
                              (reset! residual (:shock-residual ctx))
                              (original ctx runtime))]
                (loop [runtime (sensorimotor/make-runtime opts) steps []]
                  (if (= (count steps) (+ calm 4))
                    steps
                    (let [runtime (sensorimotor/step runtime)
                          strengths (map :strength (rt/regime-alarms (:model (:scope runtime))))]
                      (recur runtime (conj steps {:strongest (when (seq strengths) (apply max strengths))
                                                  :residual @residual}))))))]
    (is (every? #(= {:strongest nil :residual nil} %) (take calm steps)))
    (is (some :strongest steps) "the change raised an alarm in the lattice")
    (is (= (map :strongest steps) (map :residual steps)))))

(defn- alarms-after
  "The alarms after each of the events, which are [sdr channel-values]."
  [config events]
  (second (reduce (fn [[r seen] [sdr y]]
                    (let [[r _] (rt/observe! r (long-array sdr) (double-array y))]
                      [r (conj seen (into {} (map (juxt :id :strength)) (rt/regime-alarms r)))]))
                  [(rt/make-runtime {:n 128} (cfg config)) []] events)))

(deftest alarms-cover-every-channel-and-tell-how-strong-they-are-now
  (let [here (range 20)
        there (range 40 60)
        config (assoc quick-to-alarm :channels 2)
        calm (repeat 14 [here [1.0 1.0]])
        both (fn [strength] {"scope/c0" strength "scope/f0" strength})]
    (testing "a change in any channel is an alarm"
      (doseq [changed [[12.0 1.0] [1.0 12.0]]]
        (is (= (both 0.85) (peek (alarms-after config (concat calm (repeat 2 [here changed]))))))))
    (testing "the channel that changes most tells how strong"
      (let [alarms (alarms-after config (concat calm (repeat 5 [here [12.0 1.0]]) (repeat 2 [here [12.0 12.0]])))]
        (is (= 0.85 (get (alarms 15) "scope/f0") (get (alarms 20) "scope/f0")))
        (is (> 0.6 (double (get (alarms 18) "scope/f0"))))))
    (testing "it decays with every bin, whether the node is observed or not, and then is no alarm"
      (doseq [now [[here [12.0 1.0]] [there [1.0 1.0]]]
              :let [alarms (drop 15 (alarms-after config (concat calm (repeat 2 [here [12.0 1.0]]) (repeat 60 now))))
                    left (fn [i] (Math/pow 0.85 (double (inc (long i)))))]]
        (is (every? true? (map-indexed (fn [i alarms]
                                         (if (< (double (left i)) 1.0e-3)
                                           (= {} alarms)
                                           (and (= #{"scope/c0" "scope/f0"} (set (keys alarms)))
                                                (every? #(< (Math/abs (- (double (left i)) (double %))) 1.0e-12) (vals alarms)))))
                                       alarms)))
        (is (= {} (last alarms)))))))
