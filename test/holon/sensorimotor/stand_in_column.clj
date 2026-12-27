(ns holon.sensorimotor.stand-in-column
  "Takes the place of the pooler and the sequence memory of a column until those are there.
  Its codes are what is sensed. It expects what came after the same signal before, where the
  same was shown. Like them it has one owner: once it learned more, what was there before
  is an error to every function. And a `sensor` that gives what it is told.")

(defn- owned
  "The column, if nothing was learned since."
  [{:keys [learned newest] :as column}]
  (when (not= learned @newest)
    (throw (ex-info "More was learned since by this column" {:error :stale-state :learned learned :newest @newest})))
  column)

(defn- learning [column learn?]
  (cond-> column learn? (assoc :learned (swap! (:newest column) inc))))

(defn make "A column that has learned nothing." [options]
  (assoc options :came {} :learned 0 :newest (atom 0)))

(defn begin "The column as an episode begins." [column] (dissoc (owned column) :shown :given :expected))

(defn encode
  "The codes of what is `sensed`, and which part of them it did not expect."
  [column sensed {:keys [learn?]}]
  (let [{:keys [shown given expected] :as column} (owned column) codes (update-vals sensed (comp vec sort distinct))]
    (if (empty? sensed)
      [(begin column) {:shows {}}]
      [(-> (learning column learn?)
           (cond-> (and learn? given) (update-in [:came [shown given]] (partial merge-with into) (update-vals codes set)))
           (assoc :shown codes)
           (dissoc :given :expected))
       (cond-> {:shows codes :context [(count shown) (count codes)]}
         given (assoc :surprised (into {} (for [[sense code] codes] [sense (vec (remove (get expected sense #{}) code))]))))])))

(defn expect "The column once it was told of a `signal`, and what comes from above." [column signal above {:keys [learn?]}]
  (let [{:keys [shown came] :as column} (owned column)]
    (cond-> (learning column learn?)
      shown (assoc :given [signal above] :expected (get came [shown [signal above]])))))

(defn snapshot "All that there is to it, as data." [column] (dissoc (owned column) :newest))
(defn restored "A column from a `snapshot`, with an owner of its own." [data] (assoc data :newest (atom (:learned data))))

(def functions
  "What a runtime asks of its columns. The code of a place is what its name is made of."
  {:make make :begin begin :encode encode :expect expect :snapshot snapshot :restored restored
   :cell->sdr (fn [_ place] (vec (sort (distinct (filter integer? (flatten place))))))})

(defn sensor
  "Gives the blocks that it is told, {block bits}, and one that only tells of a change. A block that is
  told to be :hidden is covered."
  [id widths]
  {:id id :adapter {:id id :observe (fn [_ told]
                                      {:blocks (into {:moved {:modality :change :width 2 :sdr [1] :change? true}}
                                                     (for [[block bits] told :let [hidden? (= :hidden bits)]]
                                                       [block {:modality id :width (widths block) :sdr (if hidden? [] bits) :visible? (not hidden?)}]))})}})
