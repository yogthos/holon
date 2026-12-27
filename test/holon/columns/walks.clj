(ns holon.columns.walks
  "Walks through worlds, for tests. A world is {:from place :signals [..] :leads (fn
  [place signal] place)}, and each of its places has a look of its own."
  (:require [holon.columns.frames :as frames]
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
