(ns holon.memory.gla-layout-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.memory.gla :as gla]
            [holon.memory.gla.layout :as layout]))

(def ^:private parameter-keys
  [:E :conv-k :conv-b :Wq :Wk :Wv :Wg :bg :Wz :bz :Wr :br :rms-g :Wo :bo
   :Wup :bup :Wgate :bgate :Wdown :bdown :Wqa :Wka :Wva :b_lag
   :norm-gla-g :norm-swa-g :swa-sink-k :swa-sink-v])

(def ^:private parameter-sizes
  [20 16 4 12 12 8 12 3 8 2 8 2 2 10 5
   10 5 10 5 10 2 12 12 8 3 2 2 6 4])

(defn- sequential-params []
  (loop [ks parameter-keys sizes parameter-sizes start 1 params {}]
    (if-let [k (first ks)]
      (let [n (first sizes)]
        (recur (next ks) (next sizes) (+ start n)
               (assoc params k (double-array (range start (+ start n))))))
      params)))

(deftest layout-matches-native-parameter-and-activation-layouts
  (let [V 5 di 4 dk 3 dv 2 K 4 dff 5 dswa 3 W 3 ns 2
        expected-offsets {:E 0 :conv-k 20 :conv-b 36 :Wq 40 :Wk 52 :Wv 64
                          :Wg 72 :bg 84 :Wz 87 :bz 95 :Wr 97 :br 105
                          :rms-g 107 :Wo 109 :bo 119 :Wup 124 :bup 134
                          :Wgate 139 :bgate 149 :Wdown 154 :bdown 164
                          :Wqa 166 :Wka 178 :Wva 190 :b_lag 198
                          :norm-gla-g 201 :norm-swa-g 203
                          :swa-sink-k 205 :swa-sink-v 211}
        params (sequential-params)
        [poffs ptotal] (layout/param-layout V di dk dv K dff dswa W true ns)]
    (testing "parameter order, sizes, and offsets match the native layout"
      (is (= parameter-keys (layout/param-keys-for dff W true ns)))
      (doseq [[k n] (map vector parameter-keys parameter-sizes)]
        (is (= n (layout/param-size k V di dk dv K dff dswa W ns)) (str k)))
      (is (= expected-offsets poffs))
      (is (= 215 ptotal)))
    (testing "packed parameters preserve every source array in layout order"
      (let [expected (mapv double (range 1 216))
            direct (layout/pack-params poffs ptotal params)
            [model-offsets model-total packed]
            (layout/packed-params {:vocab V :d-in di :d-k dk :d-v dv
                                   :conv-kernel K :d-ff dff :swa-window W
                                   :d-swa dswa :branch-norm true :swa-sinks ns
                                   :params params})]
        (is (= expected (vec direct)))
        (is (= expected-offsets model-offsets))
        (is (= 215 model-total))
        (is (= expected (vec packed)))))
    (testing "activation offsets and total match the native layout"
      (let [[boffs btotal] (layout/buf-layout V di dk dv 3 W dswa)]
        (is (= {:emb 0 :e 12 :q 24 :k 33 :v 42 :z 48 :g 57 :zg 66 :sil 72
                :S 78 :rgate 96 :o-pre 102 :o-gated 108 :o 114 :rms 120
                :logits 123 :probs 138 :q-swa 153 :k-swa 162 :v-swa 171}
               boffs))
        (is (= 177 btotal))))))

(deftest native-layout-callers-are-unchanged
  (let [model (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2
                               :seed 3 :conv-kernel 4})
        tokens [1 2 0 4]
        forward (gla/forward model tokens)
        trained (gla/train-step! model tokens {:lr 0.05})
        close? (fn [expected actual]
                 (< (Math/abs (- (double expected) (double actual))) 1e-12))]
    (is (close? 4.828280831351363 (:loss forward)))
    (is (close? 1.6094269437837878 (:loss trained)))
    (is (= 0.0 (:accuracy trained)))
    (is (close? -0.1819299466822907
                (aget ^doubles (get-in trained [:model :params :E]) 0)))
    (is (= 1 (:step (:model trained))))))
