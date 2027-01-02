(ns holon.columns.walks
  "Walks through worlds, for tests. A world is {:from place :signals [..] :leads (fn
  [place signal] place)}, and each of its places has a look of its own."
  (:require [holon.columns.frame-api :as frames] [holon.columns.frame-generative :as generative]
            [holon.columns.senses :as senses]
            [holon.rng :as rng]))

(def pattern "What is sensed of something." (memoize (fn [seen] (vec (sort (rng/sample-indices (rng/make-rng (hash seen)) 150 10))))))

(defn wandered "So many random signals, [[signal place] ..]." [{:keys [from signals leads]} seed steps]
  (let [r (rng/make-rng seed)]
    (loop [at from walk [[nil at]]] (if (< steps (count walk)) walk (let [signal (nth signals (rng/next-int! r (count signals))) to (leads at signal)] (recur to (conj walk [signal to])))))))

(defn lived "The state after a walk." [state walk] (reduce (fn [state [signal at]] (frames/observe state signal (pattern at))) state walk))

(defn never-tried
  "What the agent expects of each signal it never tried at a place, if that leads to
  another place it knows: [[place signal answer] ..]. That is `:right`, `:wrong` if it
  names another place than that, `:stays` if it says that nothing changes, or `:unsure`.
  To be asked it is taken there by ways that it went before."
  [{:keys [signals leads]} walk state]
  (let [ways (reduce (fn [m [[_ at] [signal to]]] (if signal (assoc-in m [at signal] to) m)) {} (partition 2 1 walk)) known (set (map second walk)) here (second (peek walk))
        route (fn [to] (loop [[[at path] & more] [[here []]] seen #{here}]
                         (cond (nil? at) nil (= at to) path
                               :else (let [on (for [[signal y] (sort-by (comp str key) (ways at)) :when (not (seen y))] [y (conj path [signal y])])] (recur (into (vec more) on) (into seen (map first on)))))))]
    (for [at (sort-by str known) signal signals :let [to (leads at signal)] :when (and (not (get-in ways [at signal])) (not= at to) (known to) (route at))]
      (let [said (frames/expected (lived (assoc state :next-fit 1000000) (route at)) signal)] [at signal (cond (= said (pattern to)) :right (nil? said) :unsure (= said (pattern at)) :stays :else :wrong)]))))

(defn likely
  "How likely a look is by some hypotheses, and how much is left open: [named open].
  Looks that a hypothesis does not name share what it has for `:other`."
  [hypotheses all look]
  (reduce (fn [[named open] {:keys [place weight features]}]
            (let [shown (:look features {}) by-it (or (get shown look) (/ (get shown :other 0.0) (inc (count (remove shown all)))))]
              (if place [(+ named (* weight by-it)) open] [named (+ open weight)])))
          [0.0 0.0] hypotheses))

(defn as-told
  "How likely the senses tell these looks, {sense look}, by some hypotheses, and how much more it may be, and how much of the first is
  that some of it is not so: [named open wrong]. A hypothesis is of what there is, and any sense of the place may tell what is
  not so. `likely` tells it of what is so."
  [state hypotheses looks likely]
  (let [states (@#'generative/as-asked state)
        by-them (fn [wrong {:keys [weight] [_ k by :as reading] :reading}]
                  (if-not reading (if (empty? wrong) weight 0.0)
                          (let [{:keys [guesses its-own]} (states by) {:keys [usual]} (nth guesses k)]
                            (reduce-kv (fn [weight sense look] (let [p (@#'senses/wrong usual sense)] (* weight (cond (contains? its-own sense) (if (wrong sense) 0.0 1.0) (wrong sense) (* p (@#'senses/instead state usual sense look)) :else (- 1.0 p))))) weight looks))))]
    (reduce (fn [[named open not-so] wrong] (let [[p more] (likely (map #(assoc % :weight (by-them wrong %)) hypotheses) (reduce dissoc looks wrong))] [(+ named p) (+ open more) (if (seq wrong) (+ not-so p) not-so)]))
            [0.0 0.0 0.0] (reduce (fn [sets sense] (into sets (map #(conj % sense)) sets)) [#{}] (keys looks)))))

(defn look-told
  "`as-told`, of the one sense `:look` that knows `all` these."
  [state hypotheses all look]
  (as-told state hypotheses {:look look} (fn [hypotheses {:keys [look]}] (if look (likely hypotheses all look) [(reduce + 0.0 (map :weight (filter :place hypotheses))) 0.0]))))

(defn never-wrong
  "What `f` finds out if it is known that senses tell what is so, as good as always. What a place shows is known then once it was seen."
  [f]
  (with-redefs [senses/at-times [1.0e-12]] (f)))
