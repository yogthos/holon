(ns holon.store-test
  (:require [clojure.java.io :as io]
            [clojure.test :refer [deftest is testing]]
            [holon.store :as store]))

(defn- node
  ([id] (node id 0 {}))
  ([id level links]
   {:id id
    :level level
    :links (pr-str links)
    :data (store/encode-arrays {:w (double-array [0.25 0.5 0.75])
                                :b (double-array [1.0 2.0])})}))

(defn- counting-store
  "A memory store that counts the node rows written to it."
  [written]
  (let [s (store/memory-store)]
    (reify store/ModelStore
      (read-part [_ p] (store/read-part s p))
      (read-nodes [_ ids] (store/read-nodes s ids))
      (node-ids [_] (store/node-ids s))
      (write! [_ parts rows deleted]
        (swap! written + (count rows))
        (store/write! s (update-vals parts (comp store/<-text store/->text)) rows deleted)))))

(deftest arrays-round-trip
  (testing "named double arrays round-trip bit for bit"
    (let [arrays {:synapses (double-array [0.21 0.5 1.0 -0.0 1.0e-9])
                  :state (double-array [3.141592653589793 -2.718281828459045])
                  :empty (double-array 0)}
          back (store/decode-arrays (store/encode-arrays arrays))]
      (is (= (set (keys arrays)) (set (keys back))))
      (doseq [k (keys arrays)]
        (is (= (vec (get arrays k)) (vec (get back k))))
        (is (instance? (Class/forName "[D") (get back k))))))
  (testing "bad bytes are refused"
    (is (thrown? Exception (store/decode-arrays (byte-array [1 2 3 4]))))))

(deftest memory-store-round-trip
  (let [s (store/memory-store)]
    (store/write! s {:header {:format store/format-version :config {:n 2}}}
                  [(node "a" 0 {:parents []}) (node "b" 1 {:parents ["a"]})] [])
    (is (= {:format store/format-version :config {:n 2}} (store/read-part s :header)))
    (is (= #{"a" "b"} (set (store/node-ids s))))
    (is (= ["b"] (mapv :id (store/read-nodes s ["b"]))))
    (let [b (first (store/read-nodes s ["b"]))
          arrays (store/decode-arrays (:data b))]
      (is (= 1 (:level b)))
      (is (= {:parents ["a"]} (store/<-text (:links b))))
      (is (= [0.25 0.5 0.75] (vec (:w arrays)))))
    (testing "write replaces rows, parts and deletes dropped ids"
      (store/write! s {:pending {}} [(node "a" 0 {:parents [] :x 1})] ["b"])
      (is (= #{"a"} (set (store/node-ids s))))
      (is (= {:parents [] :x 1} (store/<-text (:links (first (store/read-nodes s ["a"]))))))
      (is (= {} (store/read-part s :pending)))
      (is (nil? (store/read-part s :track))))))

(deftest file-store-round-trip
  (let [path (str (java.io.File/createTempFile "holon-store-test" ".bin"))
        _ (io/delete-file path true)
        rows [(node "b" 0 {:parents ["a"]}) (node "a" 0 {:parents []})]]
    (store/write-file path {:header {:format store/format-version}
                            :pending {"t" [[1 2 3]]}} rows)
    (let [{:keys [parts rows]} (store/read-file path [:header :pending])
          s (store/file-store path)]
      (is (= {:format store/format-version} (:header parts)))
      (is (= {"t" [[1 2 3]]} (:pending parts)))
      (is (= #{"a" "b"} (set (map :id rows))))
      (let [as-vecs (fn [data] (into {} (map (fn [[k v]] [k (vec v)])) (store/decode-arrays data)))]
        (is (= (as-vecs (:data (node "a")))
               (as-vecs (:data (first (filter #(= "a" (:id %)) rows)))))))
      (testing "incremental writes and deletes through file store"
        (store/write! s {:header {:format store/format-version :n 1}} [(node "c")] ["b"])
        (is (= #{"a" "c"} (set (store/node-ids s))))
        (is (= {:format store/format-version :n 1} (store/read-part s :header)))))
    (testing "a file with bad magic is refused"
      (spit (str path ".bad") "not a model")
      (is (thrown? Exception (store/read-part (store/file-store (str path ".bad")) :header))))
    (io/delete-file path true)
    (io/delete-file (str path ".part") true)
    (io/delete-file (str path ".bad") true)))

(deftest saves-only-what-changed
  (let [written (atom 0)
        st (counting-store written)]
    (store/write! st {:header {:format store/format-version}} [(node "a") (node "b")] [])
    (is (= 2 @written) "the first save writes every node")
    (store/write! st {:pending {1 {"toy" []}}} [] [])
    (is (= 2 @written) "with no rows changed, only the part is written")
    (is (= {1 {"toy" []}} (store/read-part st :pending)))
    (store/write! st {} [(node "a")] [])
    (is (= 3 @written) "a changed row is written again")))

(deftest file-store-is-deterministic
  (let [a (str (java.io.File/createTempFile "holon-store-det-a" ".bin"))
        b (str (java.io.File/createTempFile "holon-store-det-b" ".bin"))
        parts {:header {:z 1 :a 2}}
        rows [(node "x") (node "y") (node "z")]]
    (store/write-file a parts rows)
    (store/write-file b parts (reverse rows))
    (is (= (slurp a) (slurp b)) "rows are written in a stable order")
    (io/delete-file a true)
    (io/delete-file b true)))

(deftest decode-arrays-rejects-malformed-payloads
  (testing "truncated or negative lengths do not allocate or read out of bounds"
    (let [good (store/encode-arrays {:a (double-array [1.0 2.0])})]
      (is (thrown? Exception (store/decode-arrays (java.util.Arrays/copyOf good 10))))
      (is (thrown? Exception (store/decode-arrays (byte-array 0))))
      (is (thrown? Exception (store/decode-arrays nil)))))
  (testing "an array length larger than the remaining bytes is rejected"
    (let [good (store/encode-arrays {:a (double-array [1.0])})
          bad (java.util.Arrays/copyOf good (alength ^bytes good))]
      ;; patch the array length field (last 8 bytes are payload, 4 before it length)
      (let [bb (java.nio.ByteBuffer/wrap bad)]
        (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
        (.putInt bb (- (.capacity bb) 12) 1000000000))
      (is (thrown? Exception (store/decode-arrays bad))))))

(deftest file-store-handles-nil-links
  (let [path (str (java.io.File/createTempFile "holon-store-nil-links" ".bin"))]
    (io/delete-file path true)
    (try
      (let [s (store/file-store path)]
        (store/write! s {} [{:id "n" :level 0 :links nil
                             :data (store/encode-arrays {:a (double-array [1.0])})}] [])
        (let [row (first (store/read-nodes s ["n"]))]
          (is (= "n" (:id row)))
          (is (= "{}" (:links row)))))
      (finally (io/delete-file path true)
               (io/delete-file (str path ".part") true)))))

(deftest mixed-encoding-handles-empty-long-arrays-and-matches-double-encoding
  (testing "empty long arrays do not need scratch space"
    (let [b1 (store/encode-arrays-mixed {:x (long-array 0)})
          b2 (store/encode-arrays-mixed {:x (long-array 0) :y (double-array [5.0])})]
      (is (= [] (vec (:x (store/decode-arrays b1)))))
      (is (= [] (vec (:x (store/decode-arrays b2)))))
      (is (= [5.0] (vec (:y (store/decode-arrays b2)))))))
  (testing "long arrays are type-tagged and decode exactly in typed form"
    (let [mixed (store/encode-arrays-mixed {:a (long-array [1 2 3])
                                            :b (double-array [1.5 -2.0])})
          typed (store/decode-arrays-typed mixed #{:a})
          plain (store/decode-arrays mixed)]
      (is (= [1 2 3] (vec (:a typed))))
      (is (instance? (Class/forName "[J") (:a typed)))
      (is (= [1.5 -2.0] (vec (:b typed))))
      (is (= [1.0 2.0 3.0] (vec (:a plain)))))))

(deftest namespaced-array-keys-round-trip-distinct
  (let [arrays {:a/w (double-array [1.0 2.0])
                :b/w (double-array [3.0 4.0])
                :w (double-array [5.0 6.0])}
        back (store/decode-arrays (store/encode-arrays arrays))
        mixed (store/decode-arrays (store/encode-arrays-mixed arrays))
        typed (store/decode-arrays-typed (store/encode-arrays-mixed arrays) #{})]
    (is (= #{:a/w :b/w :w} (set (keys back))))
    (is (= [1.0 2.0] (vec (:a/w back))))
    (is (= [3.0 4.0] (vec (:b/w back))))
    (is (= [5.0 6.0] (vec (:w back))))
    (is (= #{:a/w :b/w :w} (set (keys mixed))))
    (is (= [1.0 2.0] (vec (:a/w mixed))))
    (is (= [3.0 4.0] (vec (:b/w mixed))))
    (is (= [5.0 6.0] (vec (:w mixed))))
    (is (= (set (keys arrays)) (set (keys typed))))
    (doseq [k (keys arrays)]
      (is (= (vec (get arrays k)) (vec (get typed k))))))
  (testing "slow paths preserve qualified keyword names too"
    (let [data (store/encode-arrays {:ns/x (double-array [7.0])})
          slow-enc (var-get #'holon.store/encode-arrays-slow)
          raw (slow-enc {:ns/x (double-array [7.0])})
          dec (store/decode-arrays raw)]
      (is (= [7.0] (vec (:ns/x dec))))
      (is (= [7.0] (vec (:ns/x (store/decode-arrays data))))))))

(deftest empty-long-array-type-tag-round-trips
  (testing "empty long arrays are tagged even when long-keys is empty"
    (let [data (store/encode-arrays-mixed {:empty (long-array 0)
                                           :d (double-array [1.0])})
          typed (store/decode-arrays-typed data #{})
          typed-slow ((var-get #'holon.store/decode-arrays-typed-slow) data #{})
          plain (store/decode-arrays data)]
      (is (instance? (Class/forName "[J") (:empty typed))
          "typed decoder preserves long-array type without a key hint")
      (is (zero? (alength ^longs (:empty typed))))
      (is (instance? (Class/forName "[J") (:empty typed-slow))
          "slow decoder preserves the type tag too")
      (is (zero? (alength ^longs (:empty typed-slow))))
      (is (instance? (Class/forName "[D") (:empty plain))
          "plain decoder still yields a double array")
      (is (= [1.0] (vec (:d typed))))))
  (testing "non-empty long arrays remain tagged independently of key hints"
    (let [data (store/encode-arrays-mixed {:l (long-array [42])
                                           :empty (long-array 0)})
          typed (store/decode-arrays-typed data #{})]
      (is (= [42] (vec (:l typed))))
      (is (= [] (vec (:empty typed))))
      (is (instance? (Class/forName "[J") (:l typed)))
      (is (instance? (Class/forName "[J") (:empty typed))))))

(defn- raw-model-bytes [blocks]
  (let [total (reduce (fn [^long acc ^bytes b] (+ acc 4 (alength b))) 4 blocks)
        bb (java.nio.ByteBuffer/allocate (int total))]
    (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
    (.putInt bb (unchecked-int 0x484C4E46))
    (doseq [^bytes b blocks]
      (.putInt bb (alength b))
      (.put bb b))
    (.array bb)))

(defn- write-tmp-bytes! [path ^bytes bs]
  (let [p (java.nio.file.Paths/get path (make-array String 0))]
    (java.nio.file.Files/write p bs
                                (into-array java.nio.file.OpenOption
                                            [java.nio.file.StandardOpenOption/CREATE
                                             java.nio.file.StandardOpenOption/TRUNCATE_EXISTING
                                             java.nio.file.StandardOpenOption/WRITE])))
  path)

(deftest file-store-read-bounds-are-validated
  (let [path (str (java.io.File/createTempFile "holon-store-bounds-test" ".bin"))
        cleanup (fn []
                  (io/delete-file path true)
                  (io/delete-file (str path ".part") true))
        utf8 (fn [^String s] (.getBytes s "UTF-8"))
        read-path (fn [] (store/read-file path))]
    (try
      (testing "a file shorter than the magic is a deterministic error"
        (write-tmp-bytes! path (byte-array [1 2 3]))
        (is (thrown-with-msg? Exception #"truncated holon model file"
                              (read-path))))
      (testing "a file with magic but no parts block is truncated"
        (write-tmp-bytes! path (raw-model-bytes []))
        (is (thrown-with-msg? Exception #"truncated"
                              (read-path))))
      (testing "a block length larger than remaining bytes is rejected before allocation"
        (let [bb (java.nio.ByteBuffer/allocate 9)]
          (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
          (.putInt bb (unchecked-int 0x484C4E46))
          (.putInt bb 1000000)
          (.put bb (byte 120))
          (write-tmp-bytes! path (.array bb)))
        (is (thrown-with-msg? Exception #"block length exceeds remaining"
                              (read-path))))
      (testing "negative block lengths are rejected"
        (let [bb (java.nio.ByteBuffer/allocate 8)]
          (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
          (.putInt bb (unchecked-int 0x484C4E46))
          (.putInt bb -5)
          (write-tmp-bytes! path (.array bb)))
        (is (thrown-with-msg? Exception #"negative block length"
                              (read-path))))
      (testing "a valid file truncated mid-block is rejected deterministically"
        (let [good (raw-model-bytes [(utf8 "{}") (utf8 "a") (utf8 "0")
                                     (utf8 "{}") (utf8 "payload")])
              cut (java.util.Arrays/copyOf ^bytes good (- (alength ^bytes good) 2))]
          (write-tmp-bytes! path cut)
          (is (thrown-with-msg? Exception #"block length exceeds remaining"
                                (read-path)))))
      (testing "trailing bytes after a valid record are rejected"
        (let [good (raw-model-bytes [(utf8 "{}")])
              with-tail (java.util.Arrays/copyOf ^bytes good (inc (alength ^bytes good)))]
          (write-tmp-bytes! path with-tail)
          (is (thrown-with-msg? Exception #"truncated block length"
                                (read-path)))))
      (testing "an overlarge node block length is rejected"
        (let [good (store/encode-arrays {:a (double-array [1.0])})
              raw (raw-model-bytes [(utf8 "{}") (utf8 "a") (utf8 "0")
                                    (utf8 "{}") good])
              bb (java.nio.ByteBuffer/wrap raw)]
          (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
          ;; walk to last block's length field: magic, then four blocks before data
          (.position bb 4)
          (dotimes [_ 4]
            (let [n (.getInt bb)] (.position bb (+ (.position bb) n))))
          (let [off (.position bb)]
            (.putInt bb off 2000000000)
            (write-tmp-bytes! path raw)
            (is (thrown-with-msg? Exception #"block length exceeds remaining"
                                  (read-path))))))
      (finally (cleanup))))
  (testing "a valid raw file still reads"
    (let [path (str (java.io.File/createTempFile "holon-store-bounds-valid" ".bin"))
          utf8 (fn [^String s] (.getBytes s "UTF-8"))
          data (store/encode-arrays {:a (double-array [2.0])})]
      (io/delete-file path true)
      (try
        (write-tmp-bytes! path (raw-model-bytes [(utf8 "{}") (utf8 "a") (utf8 "0")
                                                 (utf8 "{}") data]))
        (let [{:keys [parts rows]} (store/read-file path [:header])]
          (is (= {} parts))
          (is (= "a" (:id (first rows))))
          (is (= [2.0] (vec (:a (store/decode-arrays (:data (first rows))))))))
        (finally (io/delete-file path true))))))

(deftest blob-format-is-little-endian-hln1
  (is (= [0x31 0x4E 0x4C 0x48 1 0 0 0 1 0 0 0 97 1 0 0 0 0 0 0 0 0 0 0xF0 0x3F]
         (mapv #(bit-and (long %) 0xff)
               (vec (store/encode-arrays {:a (double-array [1.0])}))))))

(deftest decode-arrays-typed-round-trips-and-rejects-malformed
  (let [arrays {:d (double-array [1.5 -2.25]) :l (long-array [0 7 -3]) :empty (long-array 0)}
        data (store/encode-arrays-mixed arrays)
        typed (store/decode-arrays-typed data #{:l :empty})
        plain (store/decode-arrays data)]
    (is (= [0 7 -3] (vec (:l typed))))
    (is (= [] (vec (:empty typed))))
    (is (= [1.5 -2.25] (vec (:d typed))))
    (is (instance? (Class/forName "[J") (:l typed)))
    (is (instance? (Class/forName "[D") (:d typed)))
    (is (= (vec (:d plain)) (vec (:d typed))))
    (is (= (mapv double (vec (:l typed))) (vec (:l plain))))
    (testing "slow fallback matches the native path"
      (let [slow (var-get #'holon.store/decode-arrays-typed-slow)
            slow-out (slow data #{:l :empty})]
        (is (= [0 7 -3] (vec (:l slow-out))))
        (is (= [] (vec (:empty slow-out))))
        (is (= [1.5 -2.25] (vec (:d slow-out))))))
    (testing "malformed typed blobs are refused"
      (is (thrown? Exception (store/decode-arrays-typed (java.util.Arrays/copyOf ^bytes data 10) #{:l})))
      (is (thrown? Exception (store/decode-arrays-typed (byte-array 0) #{:l})))
      (is (thrown? Exception (store/decode-arrays-typed nil #{:l})))
      (let [bad (java.util.Arrays/copyOf ^bytes data (alength ^bytes data))
            bb (java.nio.ByteBuffer/wrap bad)]
        (.put bb 0 (byte 0))
        (is (thrown? Exception (store/decode-arrays-typed bad #{:l}))))
      (let [good (store/encode-arrays {:a (double-array [1.0])})
            bad (java.util.Arrays/copyOf ^bytes good (alength ^bytes good))
            bb (java.nio.ByteBuffer/wrap bad)]
        (.order bb java.nio.ByteOrder/LITTLE_ENDIAN)
        (.putInt bb (- (.capacity bb) 12) 1000000000)
        (is (thrown? Exception (store/decode-arrays-typed bad #{:a}))))
      (let [good (store/encode-arrays {:a (double-array [1.0])})
            longer (java.util.Arrays/copyOf ^bytes good (inc (alength ^bytes good)))]
        (is (thrown? Exception (store/decode-arrays-typed longer #{:a})))))))

(deftest mixed-encoding-int64-payload-is-bit-exact-and-old-blobs-decode
  (testing "int64 round-trips at the double precision boundary and extremes"
    (let [vals [(dec (bit-shift-left 1 53)) (bit-shift-left 1 53)
                (inc (bit-shift-left 1 53)) Long/MIN_VALUE Long/MAX_VALUE
                -1 0 9007199254740993]
          arrays {:big (long-array vals)
                  :d (double-array [1.5 -2.25])
                  :empty (long-array 0)}
          data (store/encode-arrays-mixed arrays)
          typed (store/decode-arrays-typed data #{:big :empty})]
      (is (= vals (vec (:big typed))))
      (is (instance? (Class/forName "[J") (:big typed)))
      (is (= [1.5 -2.25] (vec (:d typed))))
      (is (instance? (Class/forName "[D") (:d typed)))
      (is (= [] (vec (:empty typed)))))
    (testing "exact values decode through the slow path too"
      (let [big 9007199254740993
            data (store/encode-arrays-mixed {:x (long-array [big Long/MIN_VALUE Long/MAX_VALUE])})
            typed (store/decode-arrays-typed data #{:x})]
        (is (= [big Long/MIN_VALUE Long/MAX_VALUE] (vec (:x typed))))
        (is (= [big Long/MIN_VALUE Long/MAX_VALUE]
               (vec (:x (#'holon.store/decode-arrays-typed-slow data #{:x}))))
            "slow fallback matches"))))
  (testing "old untagged blob with long values encoded as doubles still decodes"
    (let [old (store/encode-arrays {:a (double-array [1.0 2.0 3.0])
                                    :x (double-array [9007199254740992.0])})
          typed (store/decode-arrays-typed old #{:x})]
      (is (= [9007199254740992] (vec (:x typed))))
      (is (instance? (Class/forName "[J") (:x typed)))
      (is (= [1.0 2.0 3.0] (vec (:a typed))))))
  (testing "a mixed node blob round-trips long and double arrays together"
    (let [data (store/encode-arrays-mixed
                {:regime-last (long-array [9007199254740993 Long/MAX_VALUE])
                 :mu (double-array [0.5 1.25])})
          typed (store/decode-arrays-typed data #{:regime-last})]
      (is (= [9007199254740993 Long/MAX_VALUE] (vec (:regime-last typed))))
      (is (= [0.5 1.25] (vec (:mu typed)))))))
