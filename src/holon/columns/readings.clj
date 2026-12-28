(ns holon.columns.readings
  "Which moments of a visit were at one place, by what followed (#166).

  Two places may look the same. What tells them apart comes later, as the same
  signal leads elsewhere from them, and on the way there are more readings than
  can be kept. When it is known what followed, the visit can be read again: what
  behaves the same is the same place. So each moment is a place of its own at
  first. Two are made one if the same signals led from both to what looks the
  same, for as far as that is known, those with the most in common first. Then
  the places they led to are one as well, and so on, which tells more about the
  others. Where nothing was seen nothing is told, neither of that moment nor of
  the signals that led there and on.

  That something is the same only counts by how surprising it would be else. What
  the look and the signal foretell by themselves is no sign.")

(defn- news
  "How surprising it is which look came of a signal if only the look before it is
  known: {[look signal look] nats}."
  [signals looks]
  (let [ways (filter (fn [[from _ to]] (and from to)) (map vector looks (rest signals) (rest looks))) came (frequencies ways) tried (frequencies (map #(subvec % 0 2) ways)) kinds (double (count (distinct (remove nil? looks))))]
    (into {} (map (fn [[[look signal _ :as way] n]] [way (Math/log (/ (+ (double (tried [look signal])) 1.0) (+ (double n) (/ 1.0 kinds))))])) came)))

(defn- top "The moment a place is named by." [up at] (loop [at (long at)] (let [to (long (nth up at))] (if (= at to) at (recur to)))))

(defn- one
  "What is known if two places are one, with the `:nats` it would take else that
  so much is the same. nil if something is not."
  [{:keys [looks news]} {:keys [up out]} a b]
  (loop [todo (list [a b 0.0]) sum 0.0 up up out out]
    (if-let [[a b nats] (first todo)]
      (let [a (top up a) b (top up b) look (nth looks a)]
        (cond (= a b) (recur (rest todo) sum up out)
              (or (nil? look) (not= look (nth looks b))) nil
              :else (let [from-a (nth out a) from-b (nth out b)]
                      (recur (reduce-kv (fn [todo signal to] (if-let [also (get from-a signal)] (conj todo [also to (news [look signal (nth looks to)])]) todo)) (rest todo) from-b)
                             (+ sum (double nats)) (assoc up b a) (assoc out a (merge from-b from-a))))))
      {:nats sum :up up :out out})))

(def ^:private sure "Nats from which on two moments are taken for one place at once." 12.0)
(def ^:private least "Nats that have to speak for it at all." 1.0)

(defn- plain-ones
  "Each moment is laid on an earlier one that it surely is, in one go."
  [{:keys [looks] :as of} known]
  (first (reduce (fn [[{:keys [up] :as known} there :as all] at]
                   (if (not= at (top up at)) all
                       (let [look (nth looks at) others (distinct (map #(top up %) (there look))) best (reduce (fn [best other] (let [now (one of known other at)] (if (and now (< (double (:nats best sure)) (double (:nats now)))) now best))) nil others)]
                         (if best [best there] [known (update there look conj at)]))))
                 [known {}] (range (count looks)))))

(defn- in-common
  "Pairs of places from where the same signal led to what looks the same."
  [{:keys [looks]} {:keys [up out]}]
  (let [places (filter #(= % (top up %)) (range (count looks)))]
    (distinct (for [some (vals (group-by first (for [at places [signal to] (nth out at)] [[(nth looks at) signal (nth looks to)] at]))) :let [ats (mapv second some)] i (range (count ats)) j (range (inc i) (count ats))] [(ats i) (ats j)]))))

(defn- by-evidence
  "Makes one what has the most in common, as long as something speaks for it."
  [{:keys [looks] :as of} known]
  (let [found (sort-by (fn [[nats a b]] [(- (double nats)) a b]) (for [[a b] (in-common of known) :let [now (one of known a b)] :when (and now (<= least (double (:nats now))))] [(:nats now) a b]))
        enough (* 0.7 (double (ffirst (concat found [[0.0]]))))]
    (if (empty? found) known
        (recur of (reduce (fn [{:keys [up] :as known} [_ a b]]
                            (let [a (top up a) b (top up b) now (when (not= a b) (one of known (min a b) (max a b)))] (if (and now (<= enough (double (:nats now)))) now known)))
                          known (take-while #(<= enough (double (first %))) found))))))

(defn- the-only-ones
  "Makes one what may be only one other place that is known, though nothing speaks
  for it. If it may be several it is left open."
  [{:keys [looks] :as of} known]
  (let [moments (frequencies (map #(top (:up known) %) (range (count looks)))) in-order (sort-by (fn [at] [(- (long (moments at))) at]) (keys moments))] ; those with most moments are what the others may be
    (first (reduce (fn [[{:keys [up] :as known} there :as all] at]
                     (if (not= at (top up at)) all
                         (let [look (nth looks at) may-be (keep #(one of known % at) (distinct (map #(top up %) (there look))))]
                           (case (count (take 2 may-be)) 0 [known (update there look conj at)] 1 [(first may-be) there] all))))
                   [known {}] in-order))))

(defn places
  "What is told of a visit, `trail` being what each signal led to, [[signal look]
  ..]. `:same` is the first moment at the same place for each moment, nil if it is
  not told of any other. `:apart` are the first moments of those that are not at
  one place, though they look the same, [earlier later]."
  [trail]
  (let [signals (mapv first trail) looks (mapv peek trail) n (count looks) of {:looks looks :news (news signals looks)}
        {:keys [up] :as known} (->> {:up (vec (range n)) :out (mapv (fn [at] (let [to (inc at)] (if (and (< to n) (nth looks at) (nth looks to)) {(nth signals to) to} {}))) (range n))} (plain-ones of) (by-evidence of) (the-only-ones of))
        tops (mapv #(top up %) (range n)) many (frequencies tops) firsts (reduce (fn [m [at place]] (if (m place) m (assoc m place at))) {} (map-indexed vector tops))
        same (mapv #(when (< 1 (long (many %))) (firsts %)) tops)]
    {:same same
     :apart (into #{} (for [some (vals (group-by looks (distinct (remove nil? same)))) a some b some :when (and (< (long a) (long b)) (nil? (one of known (tops a) (tops b))))] [a b]))}))
