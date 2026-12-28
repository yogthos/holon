(ns holon.sensorimotor.column-cases-test
  (:require [clojure.test :as test :refer [deftest is testing]]
            [holon.sensorimotor.column-cases :as cases]
            [holon.sensorimotor.frame-runtime :as rt]))

(deftest a-column-is-what-the-runtime-wants
  (doseq [case cases/all] (case rt/a-column)))

(defn- missed "How often `case` finds something wrong with a column." [case functions]
  (let [found (atom 0)]
    (binding [test/report (fn [{:keys [type]}] (when (#{:fail :error} type) (swap! found inc)))]
      (try (case functions) (catch Exception _ (swap! found inc))))
    @found))

(defn- with "A column, but `f` makes another function of the one that is called `k`." [k f] (update rt/a-column k f))
(defn- telling "A column, but `f` of what it tells of a look, the column and all that is sensed." [f]
  (with :encode (fn [encode] (fn [column sensed how] (let [[after codes] (encode column sensed how)] [after (f codes column sensed)])))))

(deftest each-case-finds-who-gets-it-wrong
  (doseq [[what case functions]
          [["one sense changes the code of another" cases/what-is-sensed-has-a-code-of-its-own
            (telling (fn [codes _ {:keys [ear]}] (cond-> codes (seq ear) (update-in [:shows :eye] #(vec (rest %))))))]
           ["what is covered is empty" cases/what-is-sensed-has-a-code-of-its-own (telling (fn [codes _ _] (update codes :shows (partial merge {:eye []}))))]
           ["a single bit is nothing" cases/what-is-sensed-has-a-code-of-its-own
            (telling (fn [codes _ sensed] (update codes :shows (partial into {} (map (fn [[sense code]] [sense (if (next (sensed sense)) code [])]))))))]
           ["its codes move as it learns" cases/it-is-steady-from-the-start
            (let [looks (atom 0)] (telling (fn [codes _ _] (let [by (quot (swap! looks inc) 100)] (update codes :shows update-vals (partial mapv #(+ % by)))))))]
           ["what is nearly the same is new" cases/it-is-steady-from-the-start
            (telling (fn [codes _ _] (update codes :shows update-vals (fn [code] (when (seq code) [(reduce (fn [n bit] (mod (+ (* 31 n) bit) 1009)) 7 code)])))))]
           ["it is surprised where it expected nothing" cases/what-was-expected-is-no-surprise
            (telling (fn [{:keys [shows] :as codes} _ _] (merge {:surprised shows} codes)))]
           ["it is surprised whatever comes" cases/what-was-expected-is-no-surprise
            (telling (fn [{:keys [shows surprised] :as codes} _ _] (cond-> codes surprised (assoc :surprised shows))))]
           ["it sees what it was told from above" cases/what-comes-from-above-is-not-seen
            (telling (fn [codes {:keys [expects]} _] (update-in codes [:shows :eye] into (:above expects))))]
           ["it takes an older one" cases/it-has-one-owner (with :begin (fn [_] (fn [column] (dissoc column :lit? :expects))))]
           ["it learns though it should not" cases/it-has-one-owner (with :encode (fn [encode] (fn [column sensed _] (encode column sensed {:learn? true}))))]
           ["copies have one owner" cases/it-has-one-owner (with :restored memoize)]]]
    (testing what
      (is (pos? (missed case functions))))))
