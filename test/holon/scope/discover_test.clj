(ns holon.scope.discover-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.rng :as rng]
            [holon.scope.discover :as scope]))

(defn- family-variant [rng base-bits noise-pool keep-n]
  (let [base (vec base-bits)
        keep (mapv base (rng/sample-indices rng (count base) keep-n))
        filler (rng/sample-indices rng (count noise-pool) (- (count base) keep-n))
        bits (into (set keep) (map #(nth noise-pool (long %)) filler))]
    (vec (sort bits))))

(deftest online-scope-discovery-builds-a-two-level-hierarchy
  (let [r (rng/make-rng 91)
        fam-a (vec (range 0 20))
        fam-b (vec (range 40 60))
        noise (vec (range 80 120))
        sc0 (scope/make-scope {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1})
        observes (vec (for [i (range 40)]
                        (if (even? i)
                          [:a (family-variant r fam-a noise 10)]
                          [:b (family-variant r fam-b noise 10)])))
        played (reduce (fn [[sc rs] [fam variant]]
                         (let [[sc' res] (scope/observe! sc variant)]
                           [sc' (conj rs (assoc res :fam fam))]))
                       [sc0 []] observes)
        sc (first played)
        results (second played)
        same (second (first observes))]
    (testing "the first observation allocates clusters at both levels"
      (is (= [true true] (:created (first results))))
      (is (= [0 0] (:path (first results)))))
    (testing "fine level separates variants; coarse level groups them into two families"
      (is (> (scope/fine-count sc) (scope/coarse-count sc)))
      (is (= 2 (scope/coarse-count sc)))
      (let [by-fam (group-by :fam results)
            coarse-a (set (map #(first (:path %)) (:a by-fam)))
            coarse-b (set (map #(first (:path %)) (:b by-fam)))]
        (is (= 1 (count coarse-a)) (str "family A coarse clusters " coarse-a))
        (is (= 1 (count coarse-b)) (str "family B coarse clusters " coarse-b))
        (is (not= coarse-a coarse-b))))
    (testing "identical repeats keep one fine cluster and similarity stays high"
      (let [sc1 (first (scope/observe! sc same))
            res2 (second (scope/observe! sc1 same))]
        (is (> (:fine-similarity res2) 0.9))))))

(deftest scope-caps-bound-cluster-counts-by-folding-into-nearest
  (let [sc0 (scope/make-scope {:n 64 :fine-threshold 0.99 :coarse-threshold 0.99
                               :max-fine 4 :max-coarse 2})
        observe (fn [sc i]
                  (let [bits (vec (range (* i 3) (+ (* i 3) 3)))]
                    (scope/observe! sc (long-array bits))))
        [sc results] (reduce (fn [[sc rs] i]
                               (let [[sc' res] (observe sc i)]
                                 [sc' (conj rs res)]))
                             [sc0 []] (range 30))]
    (is (= 4 (scope/fine-count sc)))
    (is (= 2 (scope/coarse-count sc)))
    (is (some #(or (first (:capped %)) (second (:capped %))) results)
        "novel inputs past the cap fold into the nearest centroid")
    (is (every? #(<= 0 (second (:path %)) 3) results))))


(deftest forced-growth-scopes-are-reachable-on-repeats
  (let [sc0 (scope/make-scope {:n 64 :fine-threshold 0.01 :coarse-threshold 0.01 :alpha 0.1})
        bits (long-array (range 20))
        [sc1 res0] (scope/observe! sc0 bits)
        [sc2 forced] (scope/force-observe! sc1 bits)
        [sc3 res2] (scope/observe! sc2 bits)]
    (is (= [0 0] (:path res0)))
    (is (= [1 1] (:path forced)))
    (is (= [true true] (:created forced)))
    (is (= [1 1] (:path res2))
        "the newest identical centroid wins ties so forced scopes stay reachable")
    (is (= 2 (scope/fine-count sc3)))
    (is (= 2 (scope/coarse-count sc3)))))

(defn- paths-of
  "Where the scope puts each of the patterns, one after the other."
  [sc patterns]
  (second (reduce (fn [[sc paths] bits]
                    (let [[sc res] (scope/observe! sc bits)]
                      [sc (conj paths (:path res))]))
                  [sc []] patterns)))

(deftest a-pattern-finds-the-scope-that-was-made-for-it-again
  (testing "of any size, and rather than an older scope of the same pattern"
    (doseq [alpha [0.05 0.1 0.2 0.3]]
      (is (= [] (vec (for [size (range 65)
                           :let [bits (long-array (range size))
                                 [sc _] (scope/observe! (scope/make-scope {:n 64 :alpha alpha}) bits)
                                 [sc made] (scope/force-observe! sc bits)
                                 paths (paths-of sc (repeat 6 bits))]
                           :when (not= (repeat 6 (:path made)) paths)]
                       [size paths])))
          (str "smoothing " alpha))))
  (testing "when nothing is active, which is not the same as anything else"
    (let [nothing (long-array 0)
          something (long-array (range 20))]
      (is (= [[0 0] [0 0] [1 1] [0 0] [1 1]]
             (paths-of (scope/make-scope {:n 64}) [nothing nothing something nothing something])))))
  (testing "when some of its bits lie beyond the width of the scope"
    (is (= [[0 0] [0 0] [0 0]]
           (paths-of (scope/make-scope {:n 64}) (repeat 3 (long-array (range 56 76))))))))

(deftest duplicate-bits-match-deduped-input-and-stay-bounded
  (let [sc0 (scope/make-scope {:n 64 :fine-threshold 0.99 :coarse-threshold 0.99
                               :alpha 0.5})
        dup [1 1 2 2 3 3]
        uniq [1 2 3]]
    (testing "repeated observations with duplicate bits equal the deduped input"
      (let [run (fn [bits]
                  (reduce (fn [sc _]
                            (let [[sc' _] (scope/observe! sc bits)] sc'))
                          sc0 (range 5)))
            sc-dup (run dup)
            sc-uniq (run uniq)]
        (is (= (scope/fine-count sc-dup) (scope/fine-count sc-uniq)))
        (is (= (scope/coarse-count sc-dup) (scope/coarse-count sc-uniq)))
        (is (= (:observations sc-dup) (:observations sc-uniq)))
        (doseq [level [:fine :coarse]]
          (is (= (vec ^doubles (get-in sc-dup [level :flat]))
                 (vec ^doubles (get-in sc-uniq [level :flat])))
              (str "flat mismatch on " level))
          (is (= (mapv #(vec ^doubles %) (get-in sc-dup [level :centroids]))
                 (mapv #(vec ^doubles %) (get-in sc-uniq [level :centroids])))
              (str "centroid mismatch on " level)))))
    (testing "centroid entries and similarities remain bounded in [0, 1]"
      (let [sc (reduce (fn [sc _]
                         (let [[sc' _] (scope/observe! sc [1 1 1 2 2 3])] sc'))
                       (scope/make-scope {:n 64 :fine-threshold 0.99 :coarse-threshold 0.99
                                          :alpha 0.25})
                       (range 20))
            [_ res] (scope/observe! sc [1 1 1 2 2 3])]
        (doseq [level [:fine :coarse]]
          (doseq [c (get-in sc [level :centroids])]
            (is (every? #(and (>= (double %) 0.0) (<= (double %) 1.0))
                        (vec ^doubles c))
                (str "unbounded centroid entry on " level))))
        (is (<= 0.0 (:fine-similarity res) 1.0))
        (is (<= 0.0 (:coarse-similarity res) 1.0))))
    (testing "force-observe! also canonicalizes duplicate bits"
      (let [frun (fn [bits]
                   (let [[sc1 _] (scope/force-observe! sc0 bits)
                         [sc2 _] (scope/force-observe! sc1 bits)]
                     sc2))
            sc-dup (frun [4 4 5 5 6 6])
            sc-uniq (frun [4 5 6])]
        (is (= (scope/fine-count sc-dup) (scope/fine-count sc-uniq)))
        (doseq [level [:fine :coarse]]
          (is (= (vec ^doubles (get-in sc-dup [level :flat]))
                 (vec ^doubles (get-in sc-uniq [level :flat])))))))))

(deftest nan-alpha-growth-grows-sims-buffer
  (let [sc0 (scope/make-scope {:n 16 :fine-threshold 0.99 :coarse-threshold 0.99
                               :alpha Double/NaN :max-fine 1 :max-coarse 1})
        sc (reduce (fn [sc i]
                     (let [bits (long-array [(mod i 16) (mod (+ i 5) 16)])]
                       (first (scope/observe! sc bits))))
                   sc0 (range 24))]
    (is (= 12 (scope/fine-count sc)))
    (is (= 12 (scope/coarse-count sc)))
    (is (>= (alength ^doubles (:sims (:fine sc))) 12))
    (is (>= (alength ^doubles (:sims (:coarse sc))) 12))))

(deftest a-part-is-not-the-whole
  (testing "an input that is only part of a known one gets its own fine scope"
    (let [whole (long-array [0 1 2 3 4 5 6 7])
          part (long-array [0 1])
          s0 (scope/make-scope {:n 16 :fine-threshold 0.7 :coarse-threshold 0.1})]
      (doseq [[a b] [[whole part] [part whole]]]
        (let [[s1 ra] (scope/observe! (scope/restore-scope s0) a)
              [s2 rb] (scope/observe! s1 b)
              [_ ra2] (scope/observe! s2 a)]
          (is (not= (second (:path ra)) (second (:path rb))))
          (is (= (second (:path ra)) (second (:path ra2))))
          (is (= 0.25 (:fine-similarity rb))))))))
