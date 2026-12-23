(ns holon.columns.sensory-regions
  "One region of columns for each sense, each with a spatial pooler of its own.

  In a shared pooler all inputs compete for the same columns, so a sense with
  many bits, like sight, drowns one with few, like pain. After learning, the
  small one no longer changed the code at all. Here columns only compete
  within their sense. The code is the active columns of all regions together,
  and `step!` can be used in place of `spatial-pooler/step!`.

  A sense is the modality its adapter declares. That is all the regions know
  about it. What it means is left to learning."
  (:require [holon.columns.spatial-pooler :as sp]))

(def defaults
  {:columns 1024      ; of all regions together
   :active 40         ; of those, active at a time
   :min-active 4})    ; in the smallest region

(defn- shares
  "Divide `total` among the senses, by the square root of their sizes, so that
  a big one gets more but does not take over. None gets less than `smallest`,
  at the expense of the biggest."
  [widths total smallest]
  (let [roots (mapv #(Math/sqrt (double %)) widths) sum (double (reduce + roots))
        fair (mapv #(max (long smallest) (long (Math/round (/ (* (double total) (double %)) sum)))) roots)
        biggest (first (apply max-key second (map-indexed vector widths)))]
    (update fair biggest + (- (long total) (long (reduce + fair))))))

(defn make-regions
  "`space` is a feature space whose blocks have a `:modality`. Blocks without
  one form a sense together. `:pooler` options go to `spatial-pooler/make-sp`."
  ([space] (make-regions space {}))
  ([space opts]
   (let [{:keys [columns active min-active pooler]} (merge defaults opts)
         senses (sort-by (comp str key) (group-by :modality (vals (:blocks space))))
         widths (mapv (fn [[_ blocks]] (reduce + (map :width blocks))) senses)
         on (shares widths active min-active)
         sizes (shares (mapv #(* (long %) (long %)) on) columns 1)
         seed (long (:random-seed pooler 42))]
     (loop [i 0 offset 0 out []]
       (if (= i (count senses))
         {:senses out :n-columns offset :n-inputs (:n space) :timestep 0}
         (let [[modality blocks] (nth senses i)
               n (long (nth sizes i))
               lanes (loop [bs (sort-by :offset blocks) to 0 lanes []]
                       (if-let [{:keys [offset width]} (first bs)]
                         (recur (rest bs) (+ to (long width)) (conj lanes [offset width to]))
                         lanes))]
           (recur (inc i) (+ offset n)
                  (conj out {:modality modality :offset offset :lanes lanes
                             :pooler (sp/make-sp
                                      (merge pooler
                                             {:column-dimensions [n] :input-size (nth widths i)
                                              :activation-level (/ (double (nth on i)) n)
                                              :random-seed (+ seed i)}))}))))))))

(defn- part
  "The bits of one sense, numbered from zero."
  [lanes bits]
  (long-array (for [[from width to] lanes b bits
                    :let [k (- (long b) (long from))]
                    :when (< -1 k (long width))]
                (+ (long to) k))))

(defn column-sense
  "The sense that a column belongs to."
  [{:keys [senses]} column]
  (:modality (last (take-while #(<= (long (:offset %)) (long column)) senses))))

(defn step!
  "Like `spatial-pooler/step!`. The info also has the active columns
  `:by-sense`."
  ([regions active-bits] (step! regions active-bits true))
  ([{:keys [senses] :as regions} active-bits learn?]
   (let [bits (vec active-bits)
         stepped (mapv (fn [{:keys [lanes pooler offset modality] :as sense}]
                         (let [[pooler info] (sp/step! pooler (part lanes bits) learn?)]
                           [(assoc sense :pooler pooler)
                            [modality (mapv #(+ (long offset) (long %)) (:active-columns info))]]))
                       senses)]
     [(-> regions
          (assoc :senses (mapv first stepped))
          (cond-> learn? (update :timestep inc)))
      {:active-columns (long-array (mapcat (comp second second) stepped))
       :by-sense (into {} (map second) stepped)}])))
