(ns holon.agent.unknown-act-test
  "What the agent did in an episode may not be known for certain, as signals are called
  otherwise in another frame or by another run. Then it is `:unknown`, and for whoever reads
  it that is no action: it is not taken for one that is known, nor for another one that is
  not. What else the episode tells still counts."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.agent.episodic :as episodic]
            [holon.agent.episodic-retrieval :as retrieval]
            [holon.agent.hierarchical-inference-control :as control]
            [holon.agent.hydrate-generative-test :as recalled]
            [holon.agent.working-context :as wc]
            [holon.region.belief :as belief]
            [holon.store :as store]
            [holon.store.sqlite :as sqlite]))

(def ^:private worlds @#'recalled/worlds)

(defn- signals [{:keys [moves use]}] (conj (vec (keys moves)) use))

(defn- told
  "The last steps in a world as they are kept, with a number for each signal as the count
  models have it. Or nobody knows what was done, `:unknown`."
  [world & [act]]
  (let [number (zipmap (signals world) (range))]
    (for [row (take-last 32 (@#'recalled/rows world any?))]
      (-> (update row :action-or-option #(or act (number %)))
          (assoc :outcome 1 :duration 3.0 :failure? true)))))

(defn- places "All that the rows call a place." [rows]
  (vec (distinct (mapcat (juxt :state-id (comp :to-micro :payload)) rows))))

(defn- both
  "What a reader makes of the steps in each world: [name if-known if-unknown]."
  [read]
  (for [[name world] worlds]
    [name (read world (told world)) (read world (told world :unknown))]))

(deftest it-makes-no-link
  (doseq [[name world] worlds]
    (testing name
      (let [state (@#'recalled/begun world (:lift world))
            rows (take-last 14 (@#'recalled/rows world any?))
            [with without] (for [rows [rows (map #(assoc % :action-or-option :unknown) rows)]]
                             (@#'recalled/recalled state rows))]
        (is (seq (:link-priors with)))
        (is (= {} (:link-priors without)))
        (is (= (into #{} (map :ep-id) rows) (:unknown-signals (:provenance without))))))))

(deftest it-tells-no-action-of-a-count-model-what-to-expect
  (doseq [[name known unknown]
          (both (fn [world rows]
                  (let [places (places rows)
                        model (belief/make-action-model {:actions (count (signals world))
                                                         :states (count places) :outcomes 2})]
                    (select-keys (wc/contextual-action-model model places
                                                             (wc/rebuild-overlay rows))
                                 wc/context-view-keys))))]
    (testing name
      (is (= #{:context-transition-probs :context-outcome-probs} (set (keys known))))
      (is (= {} unknown)))))

(deftest where-it-led-is-still-known
  ;; that asks where the agent gets to from a place, whatever it does
  (doseq [[name known unknown]
          (both (fn [world rows]
                  (let [places (places rows)
                        model (belief/make-action-model {:actions (count (signals world))
                                                         :states (count places) :outcomes 2})]
                    (control/transition-rows-with-context
                     model places {:working-context (wc/rebuild-overlay rows)}))))]
    (testing name
      (is (some #(< 1 (count %)) (vals known)))
      (is (= known unknown)))))

(deftest it-is-no-action-to-choose-from
  (doseq [[name known unknown]
          (both (fn [_ rows]
                  (let [decision (control/build-decision
                                  {:ctx {:working-context (wc/rebuild-overlay rows)
                                         :env-observation {:state-id (:state-id (last rows))}}
                                   :inf {:config {}}})]
                    (map (comp set keys decision) [:costs :action-durations]))))]
    (testing name
      (is (every? #(and (seq %) (every? integer? %)) known) "it took time and failed")
      (is (= [#{} #{}] unknown)))))

(deftest two-of-them-are-not-taken-for-the-same
  ;; what was known of an act before things changed holds until it is done again
  (doseq [[name world] worlds kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [{:keys [state-id] :as row} (first (@#'recalled/rows world any?))
            found (fn [act]
                    (into #{} (map :ep-id)
                          (@#'recalled/stored
                           kind (for [[id tick regime] [["before" 100 1] ["since" 200 0]]]
                                  (-> (dissoc row :end-tick)
                                      (assoc :ep-id id :tick tick :regime-epoch regime
                                             :action-or-option act)))
                           state-id)))]
        (is (= #{"since"} (found (:action-or-option row))))
        (is (= #{"before" "since"} (found :unknown)))))))

(deftest nor-are-those-of-another-run
  ;; what this run found of an act itself counts instead, and of what the other one found only
  ;; what holds since things changed there
  (doseq [[name world] worlds kind [:memory :sqlite]]
    (testing (str name " " kind)
      (let [{:keys [state-id] :as row} (first (@#'recalled/rows world any?))
            found (fn [act]
                    (into #{} (map :ep-id)
                          (@#'recalled/stored
                           kind (for [[id began tick regime]
                                      [["before" 0 100 1] ["since" 0 200 2] ["own" 300 400 0]]]
                                  (-> (dissoc row :end-tick)
                                      (assoc :ep-id id :tick tick :regime-epoch regime :cue-sdr [1]
                                             :action-or-option act :payload {:named-by began})))
                           {:state-id state-id :named-by 300 :cue-bits [1] :features [1]})))]
        (is (= #{"own"} (found (:action-or-option row))))
        (is (= #{"before" "since" "own"} (found :unknown)))))))

(defn- with-store "What `ask` makes of a store in memory, and of one in a file." [ask]
  (let [db (sqlite/open ":memory:")]
    (try
      (mapv ask [(episodic/memory-episodic-store) (episodic/sqlite-episodic-store db)])
      (finally (sqlite/close db)))))

(deftest nothing-is-looked-for-by-it
  ;; what was done anywhere is only asked for if nothing is known of the place
  (doseq [[name found lost]
          (both (fn [_ rows]
                  (with-store
                    (fn [store]
                      (store/append-episodes! store rows)
                      (let [act (:action-or-option (last rows))]
                        (map :action-or-option
                             (:entries (retrieval/retrieve-context
                                        store nil {:tick 2000 :active-option act}))))))))]
    (testing name
      (is (every? seq found))
      (is (every? #(apply = %) found) "it is all of what was done")
      (is (= [[] []] lost)))))

(deftest it-is-kept-as-it-is
  ;; also if a step is counted with others like it, or is rolled up when there are too many
  (doseq [[name world] worlds]
    (testing name
      (let [{:keys [payload] :as row} (first (told world))
            {act :action-or-option :as row} (assoc row :payload (select-keys payload [:to-micro])
                                                   :episode-number 0 :time-bucket 0)
            rows (for [[i act] (map-indexed vector [act :unknown act :unknown :unknown])]
                   (assoc row :ep-id (str i) :end-tick i :action-or-option act))
            often (fn [rows] (into {} (map (juxt :action-or-option :repeat-count)) rows))]
        (doseq [[kept rolled-up]
                (with-store (fn [store]
                              (store/append-episodes! store rows)
                              [(store/query-episodes store {})
                               (do (store/prune-episodes! store {:caps {0 0}})
                                   (store/query-episodes store {}))]))]
          (is (= {act 2 :unknown 3} (often kept) (often rolled-up)))
          (is (= [[0 0] [1 1]] (map #(map :level %) [kept rolled-up]))))))))
