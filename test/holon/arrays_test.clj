(ns holon.arrays-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.arrays :as arrays]))

(deftest clone-value-deep-copies-primitive-arrays
  (let [d (double-array [1.0 2.0])
        l (long-array [3 4])
        i (int-array [5 6])
        nested {:a [d {:b l}] :s #{(double-array [7.0])}}
        copy (arrays/clone-value nested)]
    (is (not (identical? d (get-in copy [:a 0]))))
    (is (not (identical? l (get-in copy [:a 1 :b]))))
    (is (= [1.0 2.0] (vec (get-in copy [:a 0]))))
    (is (= [3 4] (vec (get-in copy [:a 1 :b]))))
    (is (= [7.0] (vec (first (:s copy)))))
    (is (not (identical? (first (:s nested)) (first (:s copy)))))
    (aset d 0 9.0)
    (aset l 0 9)
    (is (= 1.0 (aget ^doubles (get-in copy [:a 0]) 0)) "snapshot isolated from original")
    (is (= 3 (aget ^longs (get-in copy [:a 1 :b]) 0)))
    (is (arrays/primitive-array? (arrays/clone-array i)))
    (is (not (arrays/primitive-array? :kw)))))

(deftest clone-value-deep-copies-object-arrays-with-cycles
  (let [d (double-array [1.0 2.0])
        ^objects oa (object-array [d nil])
        _ (aset oa 1 oa)
        copy (arrays/clone-value oa)
        inner (aget ^objects copy 0)
        ^objects cyc (aget ^objects copy 1)]
    (is (arrays/object-array? copy))
    (is (not (identical? oa copy)))
    (is (not (identical? d inner)))
    (is (identical? copy cyc) "object-array cycles preserve identity")
    (aset d 0 9.0)
    (is (= 1.0 (aget ^doubles inner 0)) "object array snapshot isolated")))

(deftest clone-value-keeps-what-is-sorted-in-its-order
  (let [shorter (fn [a b] (compare [(count a) a] [(count b) b]))
        by-length (into [] (mapcat (fn [n] (nth (iterate #(for [word % letter [:a :b :c]] (conj word letter)) [[]]) n))) [1 2 3])
        d (double-array [1.0 2.0])
        copy (arrays/clone-value
              {:words (with-meta (into (sorted-map-by shorter) (map vector (rseq by-length) (repeat d))) {:cached 1})
               :open (into (sorted-set-by shorter) (rseq by-length))
               :plain (zipmap by-length (range))})]
    (is (= by-length (keys (:words copy))))
    (is (= by-length (seq (:open copy))))
    (testing "and goes on like that"
      (is (= (conj by-length [:a :a :a :a]) (keys (assoc (:words copy) [:a :a :a :a] d))))
      (is (= [:b] (first (disj (:open copy) [:a])))))
    (testing "as a copy like any other"
      (is (not (identical? d (get-in copy [:words [:c]]))))
      (is (nil? (meta (:words copy))))
      (is (not (sorted? (:plain copy)))))))
