(ns holon.sensorimotor.frame-runtime-cases-test
  "What has to hold of any agent in the worlds of the cutover, asked of the runtime on places.
  What the engine can not do yet is `waiting`: that has to fail until it can."
  (:require [clojure.test :as test :refer [deftest is testing]]
            [holon.columns.frames :as frames]
            [holon.columns.looks :as looks]
            [holon.columns.walks :as walks]
            [holon.sensorimotor.cutover-places :as cases]
            [holon.sensorimotor.frame-runtime :as rt]
            [holon.sensorimotor.stand-in-column :as stand-in]))

;; --- the worlds of `cutover-places` as those of a runtime ---------------------

(defn- by-sense "What a look is to each sense. If there is only one that is all of it." [look] (if (map? look) look {:look look}))
(defn- senses-of [{:keys [looks]}] (keys (by-sense (or (first (filter map? (vals looks))) :any))))
(defn- bits [what] (if (nil? what) [] (walks/pattern what)))

(defn- signals-of "What is done, as signals. An action that is a number has only one part." [{:keys [actions] :or {actions [0 1]}}]
  (mapv #(if (sequential? %) % [%]) actions))

(defn- env
  "Such a world as the environment of a runtime. It keeps what it was given as :did."
  [{:keys [actions by] :or {actions [0 1]} :as world}]
  (let [see (fn [{:keys [step] :as now}]
              (let [look (@#'cases/look world now) shown (by-sense (if (= :spoiled look) [:spoiled step] look))]
                {:inputs {:eye (into {} (for [sense (senses-of world)] [sense (if (contains? shown sense) (bits (shown sense)) :hidden)]))}}))]
    {:initial (@#'cases/begun world 0 0)
     :observe see
     :step (fn [now {:keys [action action-vector]}]
             (let [did (if (= :parts by) action-vector (nth actions action))
                   {:keys [to ends then]} (@#'cases/led world now did)]
               (cond-> {:env (assoc then :did did)}
                 ends (assoc ends true :final-observation (see {:at to :step (inc (:step now))})))))}))

(defn- agent-in [world {:keys [hurried?]}]
  (let [widths (zipmap (senses-of world) (repeat 150))
        options {:env (env world) :sensors [(stand-in/sensor :eye widths)] :htm stand-in/functions
                 :columns {:only {:senses (update-keys widths #(keyword "eye" (name %)))}}
                 :signals (signals-of world) :policy {:selection-mode :argmax} :plan {:budget {:nodes 32}}}
        ;; what it does if nothing is said is to hurry
        runtime (rt/make-runtime (cond-> options (false? hurried?) (assoc :budget {:guesses 16 :ways 1 :asked {:rules 3 :ties 1 :readings 1}})))]
    {:world world :runtime runtime :state (rt/start runtime)}))

(defn- told-to "The runtime for one step in which the agent is told what to do. That is a proposal which outweighs all others." [{:keys [signals] :as runtime} act]
  (assoc runtime
         :plan {:budget {:nodes 2 :least 2 :beam 1 :steps 1}}
         :policy {:selection-mode :argmax :extra-proposals {:told {(.indexOf signals (if (sequential? act) act [act])) 1000.0}} :log-extra-weights {:told 1.0}}))

(defn- foretold
  "How likely each look is after an action, by what an agent `knew` when it decided."
  [{:keys [knew world]} action]
  (let [{known :map} (get-in knew [:columns :only]) signal (if (sequential? action) action [action])
        all (distinct (map #(get (:looks world) % %) (concat (:starts world) (keep :to (concat (vals (:leads world)) (vals (:instead world)))))))
        number (memoize (fn [sense what] (looks/recognize (get-in known [:senses (keyword "eye" (name sense))]) (bits what))))]
    (reduce (fn [likely {:keys [weight features]}]
              (reduce (fn [likely look]
                        (let [p (reduce * weight (for [[sense what] (by-sense look)] (get-in features [(keyword "eye" (name sense)) (number sense what)] 0.0)))]
                          (cond-> likely (pos? p) (update look (fnil + 0.0) p))))
                      likely all))
            {} (filter :place (:hypotheses (frames/generative-step known (frames/place-belief known) signal {}))))))

(def ^:private on-places
  {:start agent-in
   :step (fn [{:keys [world runtime state] :as agent}]
           (let [act (nth (:acts world) (:steps state)) knew (rt/begin runtime state)]
             (assoc agent :knew knew :state (rt/step (cond-> runtime (some? act) (told-to act)) knew))))
   :restored (fn [{:keys [runtime] :as agent}] (update agent :state #(rt/restored runtime (rt/snapshot runtime %))))
   :frozen (fn [agent] (assoc-in agent [:runtime :learn?] false))
   :did (comp :did :env :state)
   :planned (fn [{:keys [world runtime state]}] (nth (:actions world [0 1]) (.indexOf (:signals runtime) (get-in state [:decision :chosen]))))
   :foretells foretold})

;; --- the cases -------------------------------------------------------------

(defn- missed "What `case` finds wrong with the agent of `path`, [{:where [..] :expected form} ..]. What ends it is :thrown." [case path]
  (let [found (atom []) note (fn [what] (swap! found conj (assoc what :where (vec (reverse test/*testing-contexts*)))))]
    (binding [test/report (fn [{:keys [type] :as told}] (when (#{:fail :error} type) (note (select-keys told [:expected]))))]
      (try (case path) (catch Exception e (note {:thrown (ex-message e)}))))
    @found))

(deftest restored-it-goes-on-as-it-was (cases/restored-it-goes-on-as-it-was on-places))

(def ^:private waiting
  "What does not hold yet, and what the engine throws there, if it does. The runtime does not work
  around it: it tells the maps what was sensed, and leaves out what was covered."
  {"a look that was never seen before leaves the engine nothing to go by" [cases/a-bad-look-is-not-learned-as-seen]
   "to the engine a sense that is missing is one that found nothing" [cases/what-is-missing-is-not-what-is-there]
   "the engine takes no step without a look"
   [cases/what-is-covered-is-only-gone-past "Only {:signal s :shows {sense sensed} :agent {sense sensed}} can be learned from so far"]})

(deftest what-waits-for-the-engine
  (doseq [[what [case thrown]] waiting :let [wrong (missed case on-places)]]
    (testing what
      (is (seq wrong) "This holds by now, so it is to be asked like all that holds")
      (is (= (if thrown [thrown] []) (keep :thrown wrong)) "It is something else that is wrong"))))
