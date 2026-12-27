(ns holon.lattice.parallel-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.lattice.model :as lat]
            [holon.lattice.parallel :as parallel]))

(set! *unchecked-math* true)

(def ^:private dcls (Class/forName "[D"))

(defn- bit-equal ^boolean [a b]
  (cond
    (and (instance? dcls a) (instance? dcls b))
    (and (= (alength ^doubles a) (alength ^doubles b))
         (every? true? (for [i (range (alength ^doubles a))]
                         (= (Double/doubleToLongBits (aget ^doubles a i))
                            (Double/doubleToLongBits (aget ^doubles b i))))))
    (and (sequential? a) (sequential? b))
    (and (= (count a) (count b))
         (every? true? (map bit-equal a b)))
    (and (some? a) (some? b)) (= a b)
    :else (and (nil? a) (nil? b))))

(defn- fc-bit-equal? [a b]
  (and (= (set (keys a)) (set (keys b)))
       (every? (fn [id]
                 (let [x (get a id) y (get b id)]
                   (and (= (set (keys x)) (set (keys y)))
                        (every? (fn [k] (bit-equal (get x k) (get y k)))
                                (keys x)))))
               (keys a))))

(defn- test-structure []
  (let [leaves (mapv #(str "l" %) (range 12))
        mids ["m0" "m1" "m2"]
        leaf-nodes
        (vec (for [i (range 12)
                   :let [id (nth leaves i)
                         mid (nth mids (mod i 3))]]
               {:id id :kind :leaf :level 0 :parents [mid]
                :neighbors [(nth leaves (mod (+ i 1) 12))]
                :children []}))
        mid-nodes
        (vec (for [j (range 3)
                   :let [id (nth mids j)]]
               {:id id :kind :mid :level 1 :parents ["g0"]
                :neighbors (vec (remove #(= % id) mids))
                :children (vec (for [i (range 12)
                                     :when (= j (mod i 3))]
                                 (nth leaves i)))}))
        root-node {:id "g0" :kind :root :level 2 :parents [] :neighbors []
                   :children mids}]
    {:nodes (vec (concat leaf-nodes mid-nodes [root-node]))}))

(defn- training-model []
  (let [st (test-structure)
        cfg {:channels 4
             :decays [0.5 0.9]
             :forget 0.98
             :level-discount 0.95
             :param-uncertainty true
             :shock {:sd 0.35 :volume 20.0}
             :level-noise 0.03
             :bottom-up #{:mid :root}
             :pooling true
             :cusum-enabled false}
        m0 (lat/create st cfg)
        ids (mapv :id (:nodes st))
        obs (fn [t]
              (into {}
                    (for [id ids
                          :let [k (count id)]]
                      [id (double-array
                           (for [c (range 4)]
                             (let [v (+ 0.4 (double (mod (+ (* k 3) (* t 2) c) 5)))]
                               (if (zero? (mod (+ k t c) 7))
                                 (if (even? c) 0.0 0.5)
                                 v))))])))]
    (reduce (fn [m t] (lat/observe! m t (obs t) {:unit (+ 1.0 (* 0.1 t))}))
            m0 (range 10))))

(deftest worker-resolution-env-and-cap
  (is (= 1 (parallel/resolve-workers 1 8)))
  (is (= 2 (parallel/resolve-workers 2 8)))
  (is (= 3 (parallel/resolve-workers 10 3)))
  (is (= 8 (parallel/resolve-workers 99 100)))
  (is (= 4 (parallel/resolve-default-workers "4" 10)))
  (is (= 12 (parallel/resolve-default-workers " 12 " 10)))
  (is (= 10 (parallel/resolve-default-workers nil 10)))
  (is (= 10 (parallel/resolve-default-workers "nope" 10)))
  (is (= 10 (parallel/resolve-default-workers "0" 10)))
  (is (= 10 (parallel/resolve-default-workers "-3" 10)))
  (binding [parallel/*in-worker* true]
    (is (= 1 (parallel/resolve-workers 8 8)))
    (is (parallel/current-worker?))))

(deftest forecast-is-bit-identical-for-any-worker-count
  (let [m (training-model)
        opts {:horizon 13 :sims 512 :seed 17 :samples? true}
        f1 (lat/forecast m (assoc opts :workers 1))
        fdef (lat/forecast m opts)
        f2 (lat/forecast m (assoc opts :workers 2))
        f3 (lat/forecast m (assoc opts :workers 3))
        f8 (lat/forecast m (assoc opts :workers 8))
        f20 (lat/forecast m (assoc opts :workers 20))
        work (* 13 512 (count (:nodes m)))]
    (is (> work 100000) "test forecast exceeds the inline threshold")
    (is (fc-bit-equal? f1 fdef))
    (is (fc-bit-equal? f1 f2))
    (is (fc-bit-equal? f1 f3))
    (is (fc-bit-equal? f1 f8))
    (is (fc-bit-equal? f1 f20))
    (testing "config :workers override and opts precedence"
      (let [m2 (assoc-in m [:config :workers] 2)]
        (is (fc-bit-equal? f2 (lat/forecast m2 opts)))
        (is (fc-bit-equal? f1 (lat/forecast m2 (assoc opts :workers 1))))))
    (testing "paths are bit-identical across worker counts"
      (let [popts {:horizon 4 :sims 2048 :seed 11 :samples? true :paths? true}
            p1 (lat/forecast m (assoc popts :workers 1))
            p8 (lat/forecast m (assoc popts :workers 8))]
        (is (> (* 4 2048 (count (:nodes m))) 100000))
        (is (fc-bit-equal? p1 p8))))
    (testing "invalid workers are rejected"
      (doseq [bad [0 -2 1.5 :two]]
        (is (thrown? Exception (lat/forecast m {:sims 4 :workers bad})))))
    (testing "10k+ sims across node kinds is bit-identical"
      (let [st {:nodes [{:id "a" :kind :leaf :level 0 :parents ["p"]}
                        {:id "b" :kind :leaf :level 0 :parents ["p"]}
                        {:id "p" :kind :root :level 1 :parents []
                         :children ["a" "b"]}]}
            m10 (reduce (fn [mm t]
                          (lat/observe! mm t
                                        {"a" (double-array [(+ 0.5 (mod t 3)) 0.0])
                                         "b" (double-array [0.2 (+ 0.4 (mod t 2))])
                                         "p" (double-array [1.0 0.5])}))
                        (lat/create st {:channels 2
                                        :param-uncertainty true
                                        :shock {:sd 0.3 :volume 20.0}
                                        :level-noise 0.02
                                        :bottom-up #{:root}})
                        (range 6))
            o {:horizon 4 :sims 10000 :seed 31 :samples? true}
            a (lat/forecast m10 (assoc o :workers 1))
            b (lat/forecast m10 (assoc o :workers 8))
            c (lat/forecast m10 o)]
        (is (> (* 4 10000 3) 100000))
        (is (fc-bit-equal? a b))
        (is (fc-bit-equal? a c))))))

(deftest small-forecasts-run-inline-without-pool-threads
  (parallel/shutdown-pool!)
  (let [st {:nodes [{:id "a" :kind :leaf :level 0 :neighbors ["b"]}
                    {:id "b" :kind :leaf :level 0 :neighbors ["a"]}]}
        m (reduce (fn [mm t]
                    (lat/observe! mm t {"a" (double-array [1.0 0.5])
                                        "b" (double-array [0.2 1.0])}))
                  (lat/create st {:channels 2}) (range 4))
        opts {:horizon 2 :sims 16 :seed 5 :samples? true}
        before (parallel/worker-thread-count)
        f1 (lat/forecast m (assoc opts :workers 1))
        f8 (lat/forecast m (assoc opts :workers 8))
        fdef (lat/forecast m opts)]
    (is (= 0 before))
    (is (= 0 (parallel/worker-thread-count)))
    (is (false? (parallel/worker-pool-live?)))
    (is (fc-bit-equal? f1 f8))
    (is (fc-bit-equal? f1 fdef)))
  (parallel/shutdown-pool!))

(deftest bounded-pool-reuse-and-nested-worker-guard
  (let [m (training-model)
        opts {:horizon 13 :sims 512 :seed 23 :samples? false}]
    (parallel/shutdown-pool!)
    (let [_ (lat/forecast m (assoc opts :workers 2))
          threads2 (parallel/worker-thread-count)]
      (is (parallel/worker-pool-live?))
      (is (<= 1 threads2 2) "only requested workers create threads")
      (dotimes [_ 3] (lat/forecast m (assoc opts :workers 2)))
      (is (<= (parallel/worker-thread-count) 2)
          "reused pool does not accumulate threads across calls"))
    (lat/forecast m (assoc opts :workers 8))
    (is (<= (parallel/worker-thread-count) parallel/max-pool-size))
    (testing "default workers reuse the bounded pool"
      ;; A thread is made only while no other waits for work, so a quick forecast
      ;; may leave fewer. With all at work at once there are as many as can be.
      (let [n parallel/max-pool-size
            at-work (java.util.concurrent.CountDownLatch. n)]
        (parallel/run-chunks n n (fn [_]
                                   (.countDown at-work)
                                   (.await at-work 30 java.util.concurrent.TimeUnit/SECONDS)))
        (is (= n (parallel/worker-thread-count)))
        (dotimes [_ 2] (lat/forecast m opts))
        (is (= n (parallel/worker-thread-count)))))
    (testing "nested forecast inside a worker runs inline and finishes"
      (parallel/shutdown-pool!)
      (let [done (atom 0)
            out (atom [])]
        (parallel/run-chunks
         2 2
         (fn [i]
           (swap! out conj (count (lat/forecast m (assoc opts :workers 8))))
           (swap! done inc)))
        (is (= 2 @done))
        (is (= 2 (count @out)))
        (is (<= (parallel/worker-thread-count) 2))))
    (parallel/shutdown-pool!)
    (is (= 0 (parallel/worker-thread-count)))))

(deftest saturated-pool-concurrent-callers-and-exception-propagation
  (parallel/shutdown-pool!)
  (testing "a second caller runs inline on a saturated pool instead of rejecting"
    (let [started (java.util.concurrent.CountDownLatch. 8)
          release (java.util.concurrent.CountDownLatch. 1)
          background (future
                       (parallel/run-chunks
                        8 8
                        (fn [i]
                          (.countDown started)
                          (.await release 5 java.util.concurrent.TimeUnit/SECONDS)
                          i)))
          _ (.await started 5 java.util.concurrent.TimeUnit/SECONDS)
          result (atom [])]
      (try
        (is (= 8 (parallel/worker-thread-count)))
        ;; pool is fully busy; this caller must degrade to caller-runs
        (parallel/run-chunks 4 4 (fn [i] (swap! result conj i) i))
        (is (= [0 1 2 3] (sort @result)))
        (finally
          (.countDown release)
          @background)))
    (is (<= (parallel/worker-thread-count) parallel/max-pool-size)))
  (testing "concurrent large forecasts are bit-identical to serial"
    (let [m (training-model)
          opts {:horizon 13 :sims 512 :seed 29 :samples? true}
          expected (lat/forecast m (assoc opts :workers 1))
          f1 (future (lat/forecast m (assoc opts :workers 8)))
          f2 (future (lat/forecast m (assoc opts :workers 8)))
          a @f1
          b @f2]
      (is (fc-bit-equal? expected a))
      (is (fc-bit-equal? expected b))
      (is (fc-bit-equal? a b))))
  (testing "chunk exceptions propagate unwrapped"
    (let [msg (try
                (parallel/run-chunks 4 2 (fn [i]
                                           (when (= i 2)
                                             (throw (ex-info "chunk boom" {:chunk i})))
                                           i))
                nil
                (catch Exception e (ex-message e)))]
      (is (= "chunk boom" msg))))
  (parallel/shutdown-pool!))
