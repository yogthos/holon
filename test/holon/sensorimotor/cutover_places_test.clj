(ns holon.sensorimotor.cutover-places-test
  "The cases of `cutover-places` can be met, and each finds what it is there for: an
  agent that only counts passes them all, and none that gets one thing wrong does."
  (:require [clojure.edn :as edn]
            [clojure.test :as test :refer [deftest is testing]]
            [holon.columns.frame-api :as frames]
            [holon.columns.walks :as walks]
            [holon.sensorimotor.cutover-places :as cases]))

;; --- an agent that counts --------------------------------------------------

;; It holds its world and all that it :did. What it knows is found anew from what
;; it saw, each time it is asked. What it does not see, as the names that the world
;; has for its places, it does not use.

(defn- unclear? "Whether it saw this badly, or only a :part of it." [look] (or (= :spoiled look) (some? (:part look))))
(defn- times-each [looks] (frequencies (remove unclear? looks)))
(defn- likeliest [times] (when (seq times) (key (apply max-key val times))))

(defn- came
  "How often each look came after `action` at a place, as far as it was seen."
  [steps at action]
  (times-each (map :shows (filter #(and (:known? %) (= [at action] [(:at %) (:action %)])) steps))))

(defn- filled-in "What it saw, and where it did not see what was there `before`." [sees before]
  (cond (= :spoiled sees) before (:part sees) (merge before (:part sees)) :else sees))

(defn- placed
  "The steps, each with the place :at which it was. A look is a place, but one of those
  that look `alike` is told by the way there. What was seen badly is taken for what
  came there before, and so is the part of it that was not seen."
  [steps alike]
  (reduce (fn [done {:keys [sees] :as step}]
            (let [{:keys [at action ends]} (peek done)
                  look (filled-in sees (likeliest (came done at action)))]
              (conj done (assoc step :look look
                                :at (if (and at (not ends) (alike look)) [at action look] look)))))
          [] steps))

(defn- told-apart
  "The same with as few places as will do: those look alike where one action brought
  now this and now that."
  [steps]
  (let [what-came (fn [{:keys [shows brings]}] (if (unclear? shows) shows [shows brings]))]
    (loop [alike #{}]
      (let [steps (placed steps alike)
            torn (for [[_ there] (group-by (juxt :at :action) (filter :known? steps))
                       :when (< 1 (count (times-each (map what-came there))))]
                   (:look (first there)))]
        (if (every? alike torn) steps (recur (into alike torn)))))))

(defn- knew
  "All its steps with their places. The last one is what it did last, and of that and of
  what came after it was frozen it knows nothing. `wrong` is what it gets wrong, if
  it does: it goes by the :look alone, takes the places of each :visit for others,
  takes what it :filled in for seen, takes it that there is :nothing to a sense that is
  missing, takes :half a look for a whole one, or :stays where it was while it sees
  nothing."
  [{:keys [world did frozen wrong]}]
  (let [last-one (dec (count did)) lived (cases/lived world did)
        senses (:sees (first lived))
        seen (fn [look]
               (cond (or (= :half wrong) (not (map? look)) (= (count senses) (count look))) look
                     (= :nothing wrong) (merge (update-vals senses (constantly nil)) look)
                     :else {:part look}))
        steps (mapv #(-> (dissoc % :from :to) (update :sees seen) (update :shows seen)
                         (assoc :known? (< (:n %) (min last-one (or frozen last-one)))))
                    lived)]
    (case wrong
      :look (placed steps #{})
      :visit (mapv (fn [step visit] (update step :at (partial vector visit))) (told-apart steps)
                   (reductions + 0 (map #(if (:ends %) 1 0) steps)))
      :stays (told-apart (reductions (fn [{:keys [sees]} step] (cond-> step (= {:part {}} (:sees step)) (assoc :sees sees)))
                                     steps))
      :filled (let [steps (told-apart steps)]
                (mapv (fn [step then] (cond-> step (and then (= :spoiled (:shows step))) (assoc :shows (:look then))))
                      steps (concat (rest steps) [nil])))
      (told-apart steps))))

(defn- there
  "What it knows of the place where it was last, step by step."
  [agent]
  (let [steps (knew agent)]
    (filter #(and (:known? %) (= (:at (peek steps)) (:at %))) steps)))

(defn- worth
  "What each action that it knows brought there on average."
  [agent]
  (update-vals (group-by :action (there agent))
               (fn [steps] (/ (reduce + (map #(get {:goal 1 :hazard -1} (:brings %) 0) steps)) (count steps)))))

(defn- foretells [agent action]
  (let [steps (knew agent) times (came steps (:at (peek steps)) action)]
    (update-vals times #(/ % (inc (reduce + (vals times)))))))

(defn- reminded [{:keys [how] :as agent}]
  (when (:remembers? how) (set (map :n (filter :brings (there agent))))))

(defn- trust
  "How much likelier what it recalled made what came, over all its steps. Nothing is
  trusted more than all the way."
  [{:keys [world did] :as agent}]
  (let [chance (fn [times look] (/ (inc (get times look 0)) (+ 2 (reduce + (vals times)))))
        [with without] (reduce (fn [[with without] n]
                                 (let [then (assoc agent :did (subvec did 0 n))
                                       {:keys [action shows]} (peek (cases/lived world (:did then)))
                                       known (filter #(= action (:action %)) (there then))
                                       alone (times-each (map :shows known))
                                       recalled (times-each (map :shows (filter :brings known)))]
                                   [(* with (chance (merge-with + alone recalled) shows))
                                    (* without (chance alone shows))]))
                               [1 1] (range 1 (inc (count did))))]
    (min 1 (/ (* 2 with) (+ with without)))))

(defn- gone-through
  "Each step of an episode that is over, once."
  [{:keys [world how did]}]
  (let [steps (cases/lived world did)]
    (if (:replays? how)
      (frequencies (map :n (reverse (drop-while (complement :ends) (reverse steps)))))
      {})))

(def ^:private counting
  {:start (fn [world how] {:world world :how how :did []})
   :step (fn [{:keys [world did] :as agent}]
           (let [all (:actions world [0 1]) act (nth (:acts world) (count did))]
             (update agent :did conj (if (some? act)
                                       act
                                       (or (likeliest (worth (update agent :did conj nil))) (first all))))))
   :restored (comp edn/read-string pr-str)
   :frozen (fn [agent] (update agent :frozen #(or % (count (:did agent)))))
   :did (comp peek :did)
   :planned (comp likeliest worth)
   :habit (comp likeliest worth)
   :foretells foretells
   :reminded reminded
   :trust trust
   :replayed gone-through
   :taken-in gone-through})

(defn- getting
  "The agent, but it gets this wrong."
  [wrong]
  (update counting :start #(comp (fn [agent] (assoc agent :wrong wrong)) %)))

(deftest an-agent-that-counts-is-right-everywhere
  (cases/what-is-right-is-done-at-each-place counting)
  (cases/what-is-planned-learned-and-done-is-one-action counting)
  (cases/a-habit-holds-when-its-place-is-called-otherwise counting)
  (cases/what-was-kept-at-a-place-is-recalled-there counting)
  (cases/what-misleads-is-trusted-less counting)
  (cases/each-step-is-gone-through-once counting)
  (cases/a-bad-look-is-not-learned-as-seen counting)
  (cases/what-is-missing-is-not-what-is-there counting)
  (cases/what-is-covered-is-only-gone-past counting)
  (cases/restored-it-goes-on-as-it-was counting))

(defn- missed
  "How often `case` finds something wrong with the agent of `path`."
  [case path]
  (let [found (atom 0)]
    (binding [test/report (fn [{:keys [type]}] (when (#{:fail :error} type) (swap! found inc)))]
      (case path))
    @found))

(deftest each-case-finds-who-gets-it-wrong
  (let [twice #(update-vals % inc)
        crossed (fn [[one other :as action]]
                  (let [n (+ (* 3 one) other)] (when action [(rem n 2) (quot n 2)])))]
    (doseq [[what case path]
            [["goes by the look alone" cases/what-is-right-is-done-at-each-place (getting :look)]
             ["is reminded by the look alone" cases/what-was-kept-at-a-place-is-recalled-there (getting :look)]
             ["does not know a place again" cases/a-habit-holds-when-its-place-is-called-otherwise (getting :visit)]
             ["is not reminded of what it lived there in another visit"
              cases/what-was-kept-at-a-place-is-recalled-there (getting :visit)]
             ["takes what it filled in for seen" cases/a-bad-look-is-not-learned-as-seen (getting :filled)]
             ["takes what is missing for nothing" cases/what-is-missing-is-not-what-is-there (getting :nothing)]
             ["takes half a look for a new one" cases/what-is-missing-is-not-what-is-there (getting :half)]
             ["takes what is covered for nothing" cases/what-is-covered-is-only-gone-past (getting :nothing)]
             ["takes no look for a new one" cases/what-is-covered-is-only-gone-past (getting :half)]
             ["takes it that it stays where it sees nothing" cases/what-is-covered-is-only-gone-past (getting :stays)]
             ["plans an action and does another" cases/what-is-planned-learned-and-done-is-one-action
              (update counting :planned #(comp crossed %))]
             ["does an action and learns another" cases/what-is-planned-learned-and-done-is-one-action
              (update counting :habit #(comp crossed %))]
             ["trusts what it recalls whatever comes" cases/what-misleads-is-trusted-less
              (assoc counting :trust (constantly 1))]
             ["goes through all twice" cases/each-step-is-gone-through-once
              (update counting :replayed #(comp twice %))]
             ["leaves out what it did first" cases/each-step-is-gone-through-once
              (update counting :taken-in #(comp (fn [times] (dissoc times 0)) %))]
             ["knows nothing any more once restored" cases/restored-it-goes-on-as-it-was
              (assoc counting :restored #(assoc % :frozen 0))]]]
      (testing what (is (pos? (missed case path)))))))

(defn- as-moments
  "These steps as `frames` is told of them, and what it knew after each moment. Where a
  visit begins there is a look without a signal. {:states [..], :at {step moment}},
  with the moment when the step began."
  [steps]
  (let [learn (fn [state [signal look]]
                (:state (frames/observe-transition state {:signal signal :shows {:look (walks/pattern look)}}
                                                   {:guesses 16 :ways 1 :asked {:rules 3 :ties 1 :readings 1}})))]
    (loop [[{:keys [n sees action shows ends]} & more] steps, begins? true, states [frames/nothing], at {}]
      (let [there (cond-> states begins? (conj (learn (peek states) [nil sees])))
            states (conj there (learn (peek there) [action shows]))
            at (assoc at n (- (count there) 2))]
        (if more
          (recur more (some? ends) states at)
          {:states (vec (rest states)) :at at})))))

(deftest what-was-met-from-both-ends-is-called-otherwise-in-the-end
  ;; that is what these two ways are there for. If a place keeps its name in one of
  ;; them, as `frames` learns in another way by then, another way has to be found
  (doseq [[domain {:keys [acts] :as world}] cases/from-both-ends]
    (testing domain
      (let [steps (cases/lived world acts)
            {:keys [states at]} (as-moments steps)
            there (map at (keep (fn [{:keys [n brings]}] (when brings n)) steps))
            now (map #(frames/place-ref (peek states) %) there)]
        (is (= 1 (count (set now))) "what is good is at one place in the end")
        (is (some #(not= (frames/place-ref % (first there)) (first now)) (subvec states (first there)))
            "which was called otherwise for a while since that was found")))))
