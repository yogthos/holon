(ns holon.columns.missing-own-test
  "What the agent has goes on while the sense that tells of it tells nothing: what signals did to it
  since is known as well as anything that nobody saw. Nothing of that is learned from."
  (:require [clojure.edn :as edn]
            [clojure.test :refer [deftest is testing]]
            [holon.columns.agent-frame-test :as own]
            [holon.columns.frame-api :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.place-rules :as place]
            [holon.columns.walks :as walks]))

(def ^:private worlds @#'own/worlds)
(def ^:private of {:p :place :q :has})
(def ^:private route @#'own/route)
(def ^:private patterns (memoize (fn [world w] (@#'own/sensed world of w))))

(defn- known "One that knows all of this world, and which sense is its own." [name] (peek (second (@#'own/walked name))))
(defn- told "What it is told of a state of the world, by all senses but those that are `missing`." [world w missing] (reduce dissoc (patterns world w) missing))
(defn- step [state signal shows] (frames/observe-transition state {:signal signal :shows shows} {}))
(defn- lived "The state after a walk, [[signal w missing] ..]." [world state walk] (reduce (fn [state [signal w missing]] (:state (step state signal (told world w missing)))) state walk))
(defn- along "The walk by some signals from a state of the world, `missing` telling which senses tell nothing at which moment." [{:keys [leads]} from signals missing]
  (vec (map-indexed (fn [i [signal w]] [signal w (missing i)]) (reductions (fn [[_ w] signal] [signal (leads w signal)]) [nil from] signals))))
(defn- look "The look that a sense takes something for." [state world w sense] (looks/recognize (get-in state [:senses sense]) (get (patterns world w) sense)))
(defn- had "How likely the agent has what it has in a state of the world, by some hypotheses." [state world w hypotheses]
  (let [is (look state world w :q)] (reduce + 0.0 (map (fn [{:keys [weight features]}] (* weight (get-in features [:q is] 0.0))) (filter :place hypotheses)))))
(defn- likelihood [state signal shows] (Math/exp (double (:log-likelihood (step state signal shows)))))
(defn- near? [a b by] (< (abs (- (double a) (double b))) (double by)))

(defn- to-take "The walk to where it takes something, and that signal." [{:keys [takes from] :as world}] (conj (route world from #(= (first takes) (:at %))) (second takes)))
(defn- to-open "The walk from there to where that opens a way." [{:keys [opens leads from] :as world}]
  (let [has (reduce leads from (to-take world))] (route world has #(= (first opens) (:at %)))))

(deftest what-a-signal-did-to-it-is-known-while-nothing-tells-it
  (doseq [[name {:keys [from opens leads] :as world}] worlds]
    (testing name
      (let [signals (to-take world) n (count signals) before (lived world (known name) (along world from signals {n #{:q}})) w (reduce leads from signals)]
        (is (< 0.8 (had before world w (frames/place-belief before))) "it took it")
        (let [after (lived world (known name) (along world from (into signals (to-open world)) #(when (<= n %) #{:q}))) seen (lived world (known name) (along world from (into signals (to-open world)) {}))
              there (reduce leads w (to-open world)) opened (fn [state] (let [is (look state world (leads there (second opens)) :p)] (reduce + 0.0 (map (fn [{:keys [weight features]}] (* weight (get-in features [:p is] 0.0))) (filter :place (:hypotheses (frames/generative-step state (frames/place-belief state) (second opens) {})))))))]
          (is (< 0.8 (had after world w (frames/place-belief after))) "it has it still")
          (is (near? (opened after) (opened seen) 0.1) "so the way is open"))))))

(deftest what-is-told-is-as-likely-as-with-all-that-may-be-missing
  ;; with one sense missing it is as if all that it might have told came, each as likely as it is
  (doseq [[name {:keys [from signals leads has] :as world}] worlds so-long [0 1 3]]
    (let [way (into (to-take world) (take so-long (cycle (to-open world)))) n (count way) state (lived world (known name) (along world from way #(when (< (- n so-long) (inc %)) (when (pos? so-long) #{:q})))) w (reduce leads from way)]
      (doseq [signal signals :let [to (leads w signal) p (dissoc (patterns world to) :q)]]
        (testing (str name ", " so-long " without, then " signal)
          (let [without (likelihood state signal p) each (map (fn [what] (likelihood state signal (assoc p :q what))) (conj (mapv #(walks/pattern [:has %]) has) (walks/pattern [:has ::else])))]
            (is (near? 1.0 (/ (reduce + each) without) 2.0e-3) (pr-str without each))))))))

(deftest it-learns-of-places-without-it
  ;; and nothing of what the agent had, as nobody saw that
  (doseq [[name {:keys [from] :as world}] worlds]
    (testing name
      (let [state (known name) walk (walks/wandered (assoc world :from from) 7 30) after (lived world state (map-indexed (fn [i [signal w]] [signal w (when (pos? i) #{:q})]) walk)) full (lived world state walk)
            rows (fn [state] (apply merge-with + {} (for [[_ rows] (:rows (:best state)) [[look signal] outs] rows :when (not (or (vector? look) (nil? look)))] {signal (reduce + (vals outs))})))
            own (fn [state] (count (for [[_ rows] (:rows (:best state)) [[look]] rows :when (and (vector? look) (= 3 (count look)))] look)))]
        (is (= (rows full) (rows after)) "what came of signals at places counts all the same")
        (is (zero? (own after)))
        (is (pos? (own full)))
        (is (= (frames/outline full) (frames/outline after)))))))

(deftest once-it-is-told-again-nothing-is-supposed
  (doseq [[name {:keys [from leads] :as world}] worlds]
    (testing name
      (let [way (into (to-take world) (to-open world)) n (count way) at #(when (< 1 % n) #{:q}) state (lived world (known name) (along world from way at)) full (lived world (known name) (along world from way {})) w (reduce leads from way)]
        (is (every? (comp nil? :mine) (:guesses state)))
        (is (near? (had full world w (frames/place-belief full)) (had state world w (frames/place-belief state)) 1.0e-6))
        (is (= (map :place (take 1 (sort-by (comp - :weight) (frames/place-belief full)))) (map :place (take 1 (sort-by (comp - :weight) (frames/place-belief state))))))))))

(deftest written-down-it-goes-on-the-same
  (doseq [[name {:keys [from leads] :as world}] worlds]
    (testing name
      (let [way (to-take world) state (lived world (known name) (along world from way {(count way) #{:q}})) read (edn/read-string (pr-str state)) w (leads (reduce leads from way) (first (to-open world)))]
        (is (= (:log-likelihood (step state (first (to-open world)) (patterns world w))) (:log-likelihood (step read (first (to-open world)) (patterns world w)))))))))
