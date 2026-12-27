(ns holon.sensorimotor.stand-in-column-test
  (:require [clojure.test :as test :refer [deftest is testing]]
            [holon.sensorimotor.column-cases :as cases]
            [holon.sensorimotor.stand-in-column :as stand-in]))

(deftest it-is-what-the-runtime-wants-of-a-column
  (doseq [case cases/all] (case stand-in/functions)))

(defn- missed "How often `case` finds something wrong with a column." [case functions]
  (let [found (atom 0)]
    (binding [test/report (fn [{:keys [type]}] (when (#{:fail :error} type) (swap! found inc)))]
      (try (case functions) (catch Exception _ (swap! found inc))))
    @found))

(defn- telling "The column, but `f` of what it tells of a look, the column and all that is sensed." [f]
  (update stand-in/functions :encode (fn [encode] (fn [column sensed how] (let [[after codes] (encode column sensed how)] [after (f codes column sensed)])))))

(deftest each-case-finds-who-gets-it-wrong
  (doseq [[what case functions]
          [["one sense changes the code of another" cases/what-is-sensed-has-a-code-of-its-own
            (telling (fn [codes _ {:keys [ear]}] (cond-> codes (seq ear) (update-in [:shows :eye] #(vec (rest %))))))]
           ["what is covered is empty" cases/what-is-sensed-has-a-code-of-its-own (telling (fn [codes _ _] (update codes :shows (partial merge {:eye []}))))]
           ["a single bit is nothing" cases/what-is-sensed-has-a-code-of-its-own
            (telling (fn [codes _ _] (update codes :shows update-vals #(if (next %) % []))))]
           ["its codes move as it learns" cases/it-is-steady-from-the-start
            (telling (fn [codes {:keys [learned]} _] (update codes :shows update-vals (partial mapv #(+ % (quot learned 100))))))]
           ["what is nearly the same is new" cases/it-is-steady-from-the-start
            (telling (fn [codes _ _] (update codes :shows update-vals (fn [code] (when (seq code) [(reduce (fn [n bit] (mod (+ (* 31 n) bit) 1009)) 7 code)])))))]
           ["it is surprised where it expected nothing" cases/what-was-expected-is-no-surprise
            (telling (fn [{:keys [shows] :as codes} _ _] (merge {:surprised shows} codes)))]
           ["it is surprised whatever comes" cases/what-was-expected-is-no-surprise
            (telling (fn [{:keys [shows surprised] :as codes} _ _] (cond-> codes surprised (assoc :surprised shows))))]
           ["it sees what it was told from above" cases/what-comes-from-above-is-not-seen
            (telling (fn [codes {:keys [given]} _] (update-in codes [:shows :eye] into (:place (second given)))))]
           ["it takes an older one" cases/it-has-one-owner
            (update stand-in/functions :snapshot (fn [snapshot] (fn [{:keys [newest] :as column}] (snapshot (assoc column :learned @newest)))))]
           ["it learns though it should not" cases/it-has-one-owner
            (update stand-in/functions :encode (fn [encode] (fn [column sensed _] (encode column sensed {:learn? true}))))]
           ["copies have one owner" cases/it-has-one-owner (let [newest (atom nil)] (assoc stand-in/functions :restored (fn [{:keys [learned] :as data}] (reset! newest learned) (assoc data :newest newest))))]]]
    (testing what
      (is (pos? (missed case functions))))))
