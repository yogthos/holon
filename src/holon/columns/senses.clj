(ns holon.columns.senses
  "Several senses at once. What comes by each is known again by looks of its own (`looks`).

  Some of it tells of the place where the agent is, and some of the agent itself, which takes
  it along wherever it goes: what it holds, or the mode it is in. Nobody says which. So each
  way to take it is a hypothesis for all there is to know, a view: which senses are the
  agent's, `:its-own`. What a place shows is told by all others. If they are several, their looks
  together are numbered, and are a look like any other to those who ask."
  (:require [holon.columns.looks :as looks]
            [holon.free-energy :as fe]))

(defn- in-order [senses] (sort-by str senses))

(defn learn
  "Learns what comes by each of the `senses` as the look it is, [senses {sense look}]. One of
  which nothing is `sensed` tells that there is nothing."
  [senses sensed]
  (reduce (fn [[senses seen] sense] (let [[known look] (looks/learn (get senses sense looks/nothing) (get sensed sense []))] [(assoc senses sense known) (assoc seen sense look)]))
          [senses {}] (in-order (distinct (concat (keys senses) (keys sensed))))))

(defn reconsider
  "Goes through all that was `sensed` again, [{sense sensation} ..], which was `seen` as those
  looks, [{sense look} ..]: [senses seen], as `looks/reconsider` has it for each of them."
  [senses sensed seen]
  (reduce (fn [[senses seen] sense]
            (let [[known names] (looks/reconsider (senses sense) (mapv #(get % sense []) sensed) (mapv #(get % sense) seen))] [(assoc senses sense known) (mapv #(assoc %1 sense %2) seen names)]))
          [senses seen] (in-order (keys senses))))

;; --------------------------------------------------------- whose what is sensed is

(defn views
  "The ways to take what the senses tell for the agent's own, and what it takes to say each:
  [[nats own] ..], the likeliest first. `hints` has how likely each sense tells of the agent, to
  who has sensed nothing yet. One has to tell the places apart. So many are asked at `most`,
  and none that differs from what is held now by more than two senses."
  [hints held most]
  (let [senses (in-order (keys hints)) turned (fn [own sense] (if (own sense) (disj own sense) (conj own sense)))
        all (distinct (cons held (concat (map #(turned held %) senses) (for [a senses b senses :when (not= a b)] (turned (turned held a) b)))))
        some (for [own all :when (< (count own) (count senses))] [(- (double (reduce + 0.0 (map (fn [sense] (let [p (double (hints sense))] (Math/log (if (own sense) p (- 1.0 p))))) senses)))) own])
        all (double (fe/log-sum-exp (map (comp - first) some)))]
    (vec (take most (sort-by (juxt first (comp str vec in-order second)) (map (fn [[nats own]] [(+ (double nats) all) own]) some))))))

;; ----------------------------------------------------------- what places show then

(def ^:private news "How often something new may come, against one that came once." [0.1 1.0 10.0 100.0])

(defn- new-together
  "What it takes to say which looks it is that never came together, of all that never did: they
  are new to a sense, as often as something new came there, or came with others."
  ^double [met together]
  (let [n (double (count met))
        by-sense (into {} (map (fn [[sense look]]
                                 (let [came (frequencies (map #(get % sense) met)) odds (fe/belief (mapv (fn [new] (- (* (double (count came)) (Math/log (double new))) (fe/rising new n))) news))
                                       part (fn [c] (reduce + 0.0 (map (fn [p new] (* (double p) (/ (double (or c new)) (+ n (double new))))) odds news)))]
                                   [sense (fn [look] (part (came look)))])) together))
        likely (fn [looks] (reduce-kv (fn [p sense look] (* (double p) (double ((by-sense sense) look)))) 1.0 looks))
        it (double (likely together)) left (- 1.0 (double (reduce + 0.0 (map likely met))))]
    (- (Math/log (/ it (max it left))))))

(defn as-view
  "What came at a moment to who takes the senses of the state that are `:its-own` for the agent's:
  [state look had], the look that the place shows and {sense look} of the agent. The `:looks` of
  the state are those that places are known to show. If it takes several senses to tell, their
  `:cost` is what it took to say which of them come together."
  [{:keys [senses its-own] :as state} seen]
  (let [of-place (reduce dissoc seen its-own) had (not-empty (select-keys seen its-own))]
    (if (nil? (next of-place))
      (let [[sense look] (first of-place)] [(assoc state :looks (senses sense)) look had])
      (let [{:keys [ids] :or {ids {}} :as met} (if (get-in state [:looks :ids]) (:looks state) {:looks {} :ids {} :cost 0.0})]
        (if-let [look (ids of-place)] [state look had]
                (let [look (count ids)] [(assoc state :looks (-> met (assoc-in [:looks look] of-place) (assoc-in [:ids of-place] look) (update :cost + (new-together (keys ids) of-place)))) look had]))))))

(defn just-learned
  "The state whose `senses` have learned what came just now (`learn`). Nobody knew that when it
  came, so as long as it is asked how likely it was only those looks count that were known until
  then, `:known-looks`: how many of each sense, and of places by nil."
  [{was :senses :keys [looks] :as state} senses]
  (assoc state :senses senses :known-looks (assoc (update-vals was (comp count :looks)) nil (count (:looks looks)))))

(defn how-many
  "How many looks there are of places, or of what the agent shows by a `sense`. What comes next may
  be any of these, or one that is not known yet."
  [{:keys [senses looks known-looks]} & [sense]] (if known-looks (get known-looks sense 0) (count (:looks (if sense (get senses sense) looks)))))

(defn pattern
  "What is usually sensed of a place that shows the look: by its sense, or {sense sensation} if
  it takes several to tell."
  [{:keys [senses looks]} look]
  (if (:ids looks) (when-let [together (get-in looks [:looks look])] (into {} (map (fn [[sense look]] [sense (looks/pattern (senses sense) look)])) together)) (looks/pattern looks look)))

;; What a place shows, by sense and back. What was never met is `:other`.

(defn shown "What a place shows as this look, {sense look}." [{:keys [senses its-own looks]} look]
  (or (when (:ids looks) (get-in looks [:looks look])) (into {} (comp (remove its-own) (map (fn [sense] [sense look]))) (keys senses))))

(defn look-of "The look of a place that shows this, {sense look}." [{:keys [looks]} shown] (if (:ids looks) (get-in looks [:ids shown] :other) (val (first shown))))

(defn features "How likely each sense tells what of a place, {sense {look p}}, by how likely the place has each look, {look p}." [{:keys [looks] :as state} likely]
  (reduce-kv (fn [all look p] (reduce-kv (fn [all sense look] (update-in all [sense look] (fnil + 0.0) p)) all (shown state look))) {} likely))

(defn looks-of
  "How likely a place has each look, {look p}, by what is told of it, {sense {look p}}. If it
  takes several senses to tell a look, what each tells has to be certain."
  [{:keys [its-own looks] :as state} features]
  (let [of-place (reduce dissoc features its-own)] (if (:ids looks) {(look-of state (update-vals of-place (comp key first))) 1.0} (val (first of-place)))))
