(ns holon.sqlite-test
  (:require [clojure.java.io :as io]
            [clojure.test :refer [deftest is testing]]
            [holon.store :as store]
            [holon.store.sqlite :as sqlite]))

(defn- node [id level]
  {:id id
   :level level
   :links (pr-str {:parents []})
   :data (store/encode-arrays {:v (double-array [1.0 2.0 3.0])})})

(deftest sqlite-round-trip
  (let [db (sqlite/open ":memory:")
        s (sqlite/sqlite-store db)]
    (try
      (store/write! s {:header {:format store/format-version :config {:k 7}} :pending {"d" [1 2]}}
                    [(node "a" 0) (node "b" 1)] [])
      (is (= {:format store/format-version :config {:k 7}} (store/read-part s :header)))
      (is (= {"d" [1 2]} (store/read-part s :pending)))
      (is (= #{"a" "b"} (set (store/node-ids s))))
      (let [rows (store/read-nodes s ["b"])
            b (first rows)]
        (is (= 1 (count rows)))
        (is (= "b" (:id b)))
        (is (= 1 (:level b)))
        (is (= {:parents []} (store/<-text (:links b))))
        (is (= [1.0 2.0 3.0] (vec (:v (store/decode-arrays (:data b)))))))
      (testing "update and delete are atomic"
        (store/write! s {:header {:format store/format-version :config {:k 8}}}
                      [(node "a" 0)] ["b"])
        (is (= #{"a"} (set (store/node-ids s))))
        (is (= 8 (get-in (store/read-part s :header) [:config :k])))
        (is (= "d" (first (keys (store/read-part s :pending)))) "untouched parts stay"))
      (testing "a failed write rolls back the whole transaction"
        (is (thrown? Exception
                     (store/write! s {:header {:format store/format-version :config {:k 99}}}
                                   [{:id "bad" :level 0 :links "{}" :data nil}]
                                   ["a"])))
        (is (= #{"a"} (set (store/node-ids s))) "delete rolled back")
        (is (= 8 (get-in (store/read-part s :header) [:config :k])) "part rolled back"))
      (finally (sqlite/close db)))))

(deftest sqlite-preserves-namespaced-part-keys
  (let [db (sqlite/open ":memory:")
        s (sqlite/sqlite-store db)]
    (try
      (store/write! s {:a/x 1 :b/x 2 :x 3 :plain "p"} [(node "n" 0)] [])
      (is (= 1 (store/read-part s :a/x)))
      (is (= 2 (store/read-part s :b/x)))
      (is (= 3 (store/read-part s :x)))
      (is (= "p" (store/read-part s :plain)))
      (is (nil? (store/read-part s :c/x)))
      (testing "replacing one namespaced part leaves the others alone"
        (store/write! s {:a/x 10} [] [])
        (is (= 10 (store/read-part s :a/x)))
        (is (= 2 (store/read-part s :b/x)))
        (is (= 3 (store/read-part s :x))))
      (testing "namespaced keys survive reopening the database"
        (let [path (str (java.io.File/createTempFile "holon-sqlite-ns-test" ".db"))]
          (try
            (let [db2 (sqlite/open path)]
              (try
                (store/write! (sqlite/sqlite-store db2) {:ns/part "v" :part "u"} [] [])
                (finally (sqlite/close db2))))
            (let [db3 (sqlite/open path)
                  s3 (sqlite/sqlite-store db3)]
              (try
                (is (= "v" (store/read-part s3 :ns/part)))
                (is (= "u" (store/read-part s3 :part)))
                (finally (sqlite/close db3))))
            (finally
              (doseq [suffix ["" "-wal" "-shm"]]
                (io/delete-file (str path suffix) true))))))
      (finally (sqlite/close db)))))

(deftest sqlite-persists-across-opens
  (let [path (str (java.io.File/createTempFile "holon-sqlite-test" ".db"))]
    (let [db (sqlite/open path)]
      (store/write! (sqlite/sqlite-store db) {:header {:format store/format-version}} [(node "n1" 2)] [])
      (sqlite/close db))
    (let [db (sqlite/open path)
          s (sqlite/sqlite-store db)]
      (try
        (is (= ["n1"] (store/node-ids s)))
        (is (= {:format store/format-version} (store/read-part s :header)))
        (finally (sqlite/close db))))
    (doseq [suffix ["" "-wal" "-shm"]] (io/delete-file (str path suffix) true))))


(deftest episodic-schema-is-additive-to-model-store
  (is (= 2 (count sqlite/model-schema)))
  (is (= sqlite/model-schema (vec (take 2 sqlite/schema))))
  (is (every? #(not (re-find #"model_(parts|nodes)" %)) sqlite/episodic-schema)))
