(ns holon.growth-csr5-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.habitual :as habitual]
            [holon.controller :as ctl]
            [holon.growth :as growth]
            [holon.lattice.model :as lat]
            [holon.memory.gla :as gla]
            [holon.model.unified :as unified]
            [holon.readout :as ro]
            [holon.scope.discover :as scope]
            [holon.scope.runtime :as srt]))

(defn- approx= [a b]
  (< (Math/abs (- (double a) (double b))) 1e-10))

(defn- active-clones [u]
  (concat (:shared u) (take (long (:k u)) (:routed u))))

(defn- mix-vectors [u vec-fn n]
  (let [alpha (double (:output-scale u))
        c (double (:mixture-weight u))
        out (double-array n)]
    (doseq [cl (active-clones u)
            :let [^doubles v (double-array (vec-fn cl))]]
      (dotimes [i n]
        (aset out i (+ (aget out i) (* c alpha (aget v i))))))
    out))

(defn- log-loss [^doubles p target]
  (- (Math/log (Math/max 1e-300 (aget p (long target))))))

(defn- brier [^doubles p target]
  (let [n (alength p)]
    (loop [i 0 s 0.0]
      (if (< i n)
        (let [y (if (= i (long target)) 1.0 0.0)
              d (- (aget p i) y)]
          (recur (inc i) (+ s (* d d))))
        (/ s (double n))))))

(defn- runtime-cfg []
  {:channels 1 :decays [0.5 0.93] :forget 0.995 :level-discount 0.95
   :prior-weight 6.0 :max-branching 0.95 :scale-split [0.6 0.4]
   :share {:mu 0.8 :self-same 0.6 :self-cross 0.01 :parent-same 0.05
           :parent-cross 0.002 :neighbor-same 0.08 :neighbor-cross 0.001}})

(deftest split-scale-formula-and-validation
  (let [alpha (growth/split-scale 1 1 16)]
    (is (< (Math/abs (- alpha (Math/pow 1.0625 (/ -1.0 3.0)))) 1e-15))
    (is (< (Math/abs (- alpha 0.98)) 0.001))
    (is (= alpha (growth/split-scale 1 1 16)) "deterministic")
    (is (= 1.0 (growth/split-scale 0 1 1))))
  (is (thrown? Exception (growth/split-scale -1 1 4)))
  (is (thrown? Exception (growth/split-scale 1 0 4)))
  (is (thrown? Exception (growth/split-scale 1 1 0)))
  (is (thrown? Exception (growth/split-scale 1 5 4)))
  (is (thrown? Exception (growth/split-scale Double/NaN 1 4)))
  (is (thrown? Exception (growth/split-scale 1 1.5 4))))

(deftest split-unit-preserves-exact-output-and-validation
  (let [in [0.5 -1.2 0.3]
        out [2.0 -0.7 1.1]
        x [1.0 -2.0 0.5]
        scale 1.5
        req {:in-weights in :out-weights out :n-units 8 :new-units 2
             :scale-base 1.0 :output-scale scale}
        res (growth/split-unit req)
        act (reduce + 0.0 (map * in x))
        expected (mapv #(* scale act (double %)) out)
        mixed (reduce (fn [acc i]
                        (mapv (fn [a b] (+ (double a) (double b)))
                              acc
                              (mapv (fn [o] (* act (double (nth (:scales res) i))
                                               (double o)))
                                    (nth (:out-weights res) i))))
                      (vec (repeat 3 0.0))
                      (range (count (:in-weights res))))]
    (is (= 3 (:copies res)))
    (is (= 3 (count (:in-weights res))))
    (is (= 3 (count (:out-weights res))))
    (is (every? #(= in (vec %)) (:in-weights res))
        "all clones keep identical incoming weights (no random noise)")
    (is (not (identical? (first (:in-weights res)) (second (:in-weights res)))))
    (is (not (identical? (first (:out-weights res)) (second (:out-weights res)))))
    (let [g (double (:alpha res))]
      (is (every? (fn [ow]
                    (every? true?
                            (map #(approx= (* scale (/ 1.0 (* 3 g)) (double %))
                                           (double %2))
                                 out ow)))
                  (:out-weights res))))
    (dotimes [j 3]
      (is (approx= (nth expected j) (nth mixed j))))
    (is (= (growth/split-unit req) res) "deterministic, no RNG state")
    (is (thrown? Exception (growth/split-unit (assoc req :new-units 0))))
    (is (thrown? Exception (growth/split-unit (assoc req :n-units 0))))
    (is (thrown? Exception (growth/split-unit (assoc req :scale-base -1))))
    (is (thrown? Exception (growth/split-unit (assoc req :in-weights []))))
    (is (thrown? Exception (growth/split-unit (assoc req :out-weights []))))
    (is (thrown? Exception (growth/split-unit (assoc req :output-scale Double/NaN))))
    (is (thrown? Exception (growth/split-unit (assoc req :in-weights [1.0 Double/Infinity]))))))

(deftest upcycle-expert-outputs-td-errors-and-calibration
  (testing "readout clones preserve probabilities and calibration metrics"
    (let [r (ro/make-readout 3 4)
          ^doubles ws (:weights r)
          _ (dotimes [i (alength ws)] (aset ws i (* 0.2 (- (double (inc i)) 5.0))))
          x [0 2]
          u (growth/upcycle-expert {:params {:weights (:weights r)} :S 1 :N 4 :k 1})
          p0 (ro/predict r x)
          pm (mix-vectors u (fn [cl] (ro/predict (assoc r :weights (:weights cl)) x)) 3)]
      (is (= :scale-preserving (:growth-mode u)))
      (is (= 1 (:S u)))
      (is (= 4 (:N u)))
      (is (= 1 (:k u)))
      (is (= 2 (:active-count u)))
      (is (= 5 (:total-experts u)))
      (is (= 4 (count (:routed u))))
      (is (not (identical? (get-in (first (:shared u)) [:weights])
                           (get-in (first (:routed u)) [:weights]))))
      (is (not (identical? (:weights r) (get-in (first (:shared u)) [:weights]))))
      (dotimes [i 3]
        (is (approx= (aget p0 i) (aget pm i))))
      (is (approx= (log-loss p0 1) (log-loss pm 1)))
      (is (approx= (brier p0 1) (brier pm 1)))
      (let [u2 (growth/upcycle-expert {:params {:weights (:weights r)} :S 1 :N 4 :k 1})]
        (is (= (select-keys u [:growth-mode :alpha :output-scale :mixture-weight
                               :S :N :k :active-count :total-experts])
               (select-keys u2 [:growth-mode :alpha :output-scale :mixture-weight
                                :S :N :k :active-count :total-experts]))
            "deterministic; no random-noise symmetry breaking"))))
  (testing "habitual head clones preserve action values and TD errors"
    (let [h0 (-> (habitual/make-habitual {:actions 2 :n-inputs 4 :gamma 0.9})
                 (assoc :weights {0 {0 1.0 2 -0.5} 1 {1 0.3 3 0.7}}))
          phi [0 2]
          q0 (habitual/action-values h0 phi)
          u (growth/upcycle-expert {:params {:weights (:weights h0)} :S 1 :N 2 :k 1})
          qm (mix-vectors
              u
              (fn [cl] (habitual/action-values (assoc h0 :weights (:weights cl)) phi))
              2)
          target (+ 0.25 (* 0.9 0.8))
          td0 (mapv #(- target (double %)) q0)
          tdm (mapv #(- target (double %)) qm)]
      (dotimes [a 2]
        (is (approx= (nth q0 a) (aget qm a)))
        (is (approx= (nth td0 a) (nth tdm a))))))
  (testing "GLA expert copies preserve probabilities and scoring"
    (let [m (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 2
                             :swa-window 2 :d-swa 2 :swa-sinks 1})
          tokens [0 1 2 3]
          f0 (gla/forward m tokens)
          p0 ^doubles (:probs (peek (:cache f0)))
          u (growth/upcycle-expert {:params (:params m) :S 1 :N 3 :k 1})
          pm (mix-vectors
              u
              (fn [cl] (:probs (peek (:cache (gla/forward (assoc m :params cl) tokens)))))
              5)
          loss0 (log-loss p0 4)
          lossm (log-loss pm 4)
          brier0 (brier p0 4)
          brierm (brier pm 4)
          ^doubles orig-e (get-in m [:params :E])
          ^doubles clone-e (get-in (first (:routed u)) [:E])]
      (dotimes [i 5]
        (is (approx= (aget p0 i) (aget pm i))))
      (is (approx= loss0 lossm))
      (is (approx= brier0 brierm))
      (is (not (identical? orig-e clone-e)))
      (let [before (aget orig-e 0)]
        (aset clone-e 0 (+ before 10.0))
        (is (= before (aget orig-e 0))
            "mutating a clone does not mutate the source expert"))))
  (testing "upcycle validation rejects bad shapes and non-finite parameters"
    (is (thrown? Exception (growth/upcycle-expert {:params {} :S 1 :N 2 :k 1})))
    (is (thrown? Exception (growth/upcycle-expert {:params [1] :S 1 :N 2 :k 1})))
    (is (thrown? Exception (growth/upcycle-expert {:params {:E (double-array [1.0 Double/NaN])}
                                                   :S 1 :N 2 :k 1})))
    (is (thrown? Exception (growth/upcycle-expert {:params {:E (double-array [1.0])}
                                                   :S -1 :N 2 :k 1})))
    (is (thrown? Exception (growth/upcycle-expert {:params {:E (double-array [1.0])}
                                                   :S 1 :N 0 :k 1})))
    (is (thrown? Exception (growth/upcycle-expert {:params {:E (double-array [1.0])}
                                                   :S 1 :N 2 :k 0})))
    (is (thrown? Exception (growth/upcycle-expert {:params {:E (double-array [1.0])}
                                                   :S 1 :N 2 :k 3})))))

(deftest scale-preserving-growth-wiring-and-defaults
  (let [a (long-array (range 8))
        obs (double-array [1.0])
        r0 (srt/make-runtime {:n 64 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
                             (runtime-cfg))
        [r1 i1] (srt/observe! r0 a obs)
        old-fine (vec ^doubles (first (:centroids (:fine (:scope r1)))))
        old-coarse (vec ^doubles (first (:centroids (:coarse (:scope r1)))))
        old-fine-node (lat/node (:model r1) (:node i1))
        old-obs (vec ^doubles (:obs old-fine-node))]
    (testing "default grow behavior is the existing fresh-bits centroid"
      (let [[r2 i2] (srt/force-grow! r1 a)
            new-fine ^doubles (last (:centroids (:fine (:scope r2))))]
        (is (= (inc (long (:count (:fine (:scope r1)))))
               (long (:count (:fine (:scope r2))))))
        (is (not= (:node i1) (:node i2)))
        (dotimes [b 64]
          (is (= (if (< b 8) 1.0 0.0) (aget new-fine b))))))
    (testing "scale-preserving growth clones without changing old scopes"
      (let [alpha (growth/split-scale 1 1 1)
            [r2 i2] (srt/force-grow! r1 a {:growth-mode :scale-preserving})
            new-fine ^doubles (last (:centroids (:fine (:scope r2))))
            new-coarse ^doubles (last (:centroids (:coarse (:scope r2))))
            node (lat/node (:model r2) (:node i2))
            old-state #(vec ^doubles (:obs (lat/node (:model %) (:node i1))))]
        (is (= :scale-preserving (:growth-mode i2)))
        (is (approx= alpha (:split-alpha i2)))
        (is (= (:path i2) (:path (scope/preview-scope (:scope r2) a)))
            "the pattern goes to the scopes that were grown for it")
        (is (= old-fine (vec ^doubles (first (:centroids (:fine (:scope r2)))))))
        (is (= old-coarse (vec ^doubles (first (:centroids (:coarse (:scope r2)))))))
        (is (= old-fine (vec new-fine)))
        (is (= old-coarse (vec new-coarse)))
        (is (= old-obs (old-state r2))
            "existing lattice node state is untouched")
        (is (= [true true] (:created i2)))
        (is (some? node))
        (let [[r3 i3] (srt/observe! r2 a obs)]
          (is (= (:node i2) (:node i3)))
          (is (= old-obs (old-state r3)) "the next observation goes to the new node"))))
    (testing "invalid growth mode is rejected"
      (is (thrown? Exception (srt/force-grow! r1 a {:growth-mode :bad})))
      (is (thrown? Exception
                   (unified/make-unified
                    {:hybrid-opts {:vocab 6 :seed 61}
                     :scope-opts {:n 128}
                     :lattice-cfg {:channels 1}
                     :growth-mode :bad}))))))

(deftest unified-scale-preserving-growth-smoke
  (doseq [[what token] [["a token that has a scope" 0]
                        ["a token that shares nothing with the only scope" 1]]]
    (testing what
      (let [controller (ctl/make-controller {:surprise-threshold 0.0 :growth-streak 2
                                             :growth-budget 1 :max-sweeps 1
                                             :uncertainty-weight 0.0 :cost-weight 0.0})
            u0 (unified/make-unified
                {:hybrid-opts {:vocab 6 :seed 61 :controller controller}
                 :scope-opts {:n 64 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
                 :lattice-cfg {:channels 1}
                 :growth-mode :scale-preserving})
            _ (is (= :scale-preserving (:growth-mode u0)))
            [u1 i1] (unified/step! u0 0 true)
            old-fine (vec ^doubles (first (:centroids (:fine (get-in u1 [:runtime :scope])))))
            _ (is (false? (:growth? i1)))
            [u2 i2] (unified/step! u1 token true)
            new-fine (vec ^doubles (last (:centroids (:fine (get-in u2 [:runtime :scope])))))
            alpha (growth/split-scale 1 1 1)
            bits (set (nth (get-in u0 [:hybrid :symbols]) token))
            [_ i3] (unified/step! u2 token true)]
        (is (true? (:growth? i2)))
        (is (= 1 (long (:growths (get-in u2 [:controller])))))
        (is (approx= alpha 0.7937005259840998))
        (is (= (when (zero? token) alpha) (get-in i2 [:scope :split-alpha]))
            "only a scope that knows the token is split")
        (is (= old-fine (vec ^doubles (first (:centroids (:fine (get-in u2 [:runtime :scope])))))))
        (is (= (mapv #(if (bits %) 1.0 0.0) (range 64)) new-fine))
        (is (= (get-in i2 [:scope :path]) (get-in i3 [:scope :path]))
            "the token goes to the scopes that were grown for it")
        (is (Double/isFinite (double (:loss i2))))))))
