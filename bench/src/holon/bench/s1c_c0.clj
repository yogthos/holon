(ns holon.bench.s1c-c0
  "S1c C0 runner: writes bench/results/s1c-c0/{summary,rows,calibration,perf}.edn."
  (:require [clojure.edn :as edn]
            [clojure.java.io :as io]
            [clojure.string :as str]
            [holon.region.schema :as schema]
            [holon.region.ids :as ids]
            [holon.region.state :as st]
            [holon.region.affinity :as aff]
            [holon.region.codespace :as cs]
            [holon.region.belief :as belief]
            [holon.region.decision :as decision]
            [holon.region.checkpoint :as cp]
            [holon.region.bridge :as bridge]
            [holon.region.calibration :as rcal]
            [holon.bench.s1c-c0-fixtures :as fx]
            [holon.bench.s1c-c0-calibration :as cal]
            [holon.bench.s1c-c0-bench :as bench]
            [holon.bench.spatial-eval :as spatial-eval]))

(def out-dir "bench/results/s1c-c0")

(def check-keys
  [:row-5b :row-8b-affinity :row-8b-lifecycle :row-8b-codespace
   :row-8b-checkpoint :row-8b-cross-domain :row-11b-predicted
   :row-11b-burst :row-11b-anomaly :row-11b-readout :row-11b-interval
   :row-11b-cusum :row-11b-cold-start :row-21b-singleton :row-21b-epoch
   :row-21b-checkpoint :row-21b-scaling :engine-token-scan
   :default-off-identity :deterministic-replay])

(def calibration-conditions
  [:predicted :burst :anomaly :readout :interval :cusum])

(defn canonical [x] (schema/canonical-edn x))

(defn- attempt-val [f]
  (try (f) (catch Throwable _ nil)))

(defn- chk [f]
  (try (boolean (f)) (catch Throwable _ false)))

(defn- error-code [f]
  (try
    (f)
    :no-error
    (catch Throwable e
      (or (:error (ex-data e)) (ex-message e)))))

(defn- utf8-bytes [s]
  (count (.getBytes (str s) "UTF-8")))

;; --- Reader-based engine token/import scan (prereg §6.1) -------------------

(def banned-segments
  #{"doom" "vizdoom" "ammo" "enemy" "threat" "pickup" "bnm" "cities" "city"
    "country" "countries" "market" "stock" "supply" "hostname" "protocol"
    "repo" "treesitter"})

(def banned-compounds
  ["healthgathering" "defendthecenter" "supplychain" "repotoken"
   "treesitter" "vizdoom"])

(def allowed-exact-ns
  #{"holon.rng" "holon.spatial" "holon.lattice.calibrate"
    "holon.lattice.ledger" "holon.lattice.model" "holon.agent.arbiter"
    "holon.canonical" "holon.free-energy"})

(defn allowed-ns? [sym]
  (let [s (str sym)]
    (or (str/starts-with? s "clojure.")
        (contains? allowed-exact-ns s)
        (str/starts-with? s "holon.region.")
        (str/starts-with? s "augur."))))

(defn- read-forms [rdr]
  (let [eof (Object.)]
    (loop [acc []]
      (let [form (read {:eof eof :read-cond :allow} rdr)]
        (if (identical? form eof) acc (recur (conj acc form)))))))

(defn- form-tokens [x]
  (let [base (cond
               (symbol? x) [(str x)]
               (keyword? x) [(str x)]
               (map? x) (mapcat (fn [[k v]] (concat (form-tokens k) (form-tokens v))) x)
               (coll? x) (mapcat form-tokens x)
               :else [])
        m (try (meta x) (catch Throwable _ nil))]
    (if (seq m) (concat (form-tokens m) base) base)))

(defn- forbidden-token [tok]
  (let [raw (str/replace (str tok) #"^:+" "")
        lower (str/lower-case raw)
        segments (->> (str/split lower #"[^a-z0-9]+") (remove str/blank?))
        normalized (str/replace lower #"[^a-z0-9]" "")]
    (cond
      (some banned-segments segments) :forbidden-segment
      (some #(str/includes? normalized %) banned-compounds) :forbidden-compound
      :else nil)))

(defn- ns-spec-syms [spec]
  (cond
    (symbol? spec) [spec]
    (and (sequential? spec) (= 'quote (first spec)) (symbol? (second spec)))
    [(second spec)]
    (and (sequential? spec) (symbol? (first spec)))
    (let [head (first spec)
          nested (filter #(or (vector? %) (seq? %)) (rest spec))]
      (if (seq nested)
        (mapv (fn [x] (symbol (str head "." (first x)))) nested)
        [head]))
    :else []))

(defn- ns-clause-syms [forms]
  (when-let [ns-form (first (filter #(and (sequential? %) (= 'ns (first %))) forms))]
    (for [clause (drop 2 ns-form)
          :when (and (sequential? clause) (keyword? (first clause)))
          :let [kind (first clause)]
          :when (contains? #{:require :require-macros :use :import} kind)
          spec (rest clause)
          sym (ns-spec-syms spec)]
      {:kind kind :sym sym})))

(defn scan-text
  "Scan one source text with the Clojure reader (comments/strings ignored)."
  [rel text]
  (let [parsed (try
                 {:ok? true
                  :forms (with-open [rdr (java.io.PushbackReader.
                                           (java.io.StringReader. text))]
                           (read-forms rdr))}
                 (catch Throwable e {:ok? false :error (or (ex-message e) (str e))}))
        forms (:forms parsed)
        token-violations
        (if (:ok? parsed)
          (vec (distinct
                (for [tok (mapcat form-tokens forms)
                      :let [kind (forbidden-token tok)]
                      :when kind]
                  {:file rel :kind kind :token (str tok)})))
          [{:file rel :kind :read-error :error (:error parsed)}])
        reqs (when (:ok? parsed) (ns-clause-syms forms))
        import-violations
        (vec (for [{:keys [kind sym]} reqs
                   :when (not (allowed-ns? sym))]
               {:file rel :kind kind :require sym}))]
    {:files 1
     :token-violations token-violations
     :import-violations import-violations
     :violations (vec (concat token-violations import-violations))
     :clean (and (:ok? parsed) (empty? token-violations)
                 (empty? import-violations))}))

(defn token-scan []
  (let [files (->> (file-seq (io/file "src/holon/region"))
                   (filter #(.isFile ^java.io.File %))
                   (filter #(str/ends-with? (.getName ^java.io.File %) ".clj"))
                   (map #(.getPath ^java.io.File %))
                   (sort))
        scans (mapv (fn [f] (scan-text f (slurp f))) files)
        tv (vec (mapcat :token-violations scans))
        iv (vec (mapcat :import-violations scans))]
    {:files (count files)
     :token-violations tv
     :import-violations iv
     :violations (vec (concat tv iv))
     :clean (and (pos? (count files)) (empty? tv) (empty? iv))}))

;; --- Row 5b ----------------------------------------------------------------

(defn- col-keys [s] (set (keys (:columns s))))

(defn- window-obs [history atom t]
  (filterv #(and (>= (long %) (max 1 (- (long t) 19)))
                 (<= (long %) (long t)))
           (get history atom [])))

(defn col-property-probe
  "Replay all 500 events of a seed-102/103 property fixture, checking every
  event's pending window, birth readiness/order/IDs, deaths and tombstones."
  [seed]
  (try
    (let [s0 (st/make-state {:seed seed})
          events (vec (fx/col-property-events seed))]
      (if (not= 500 (count events))
        {:ok? false :error :event-count :state nil}
        (loop [t 1 prev s0 history {} ok? true first-error nil]
          (if (> t 500)
            {:ok? ok? :first-error first-error :state prev}
            (let [ev (nth events (dec t))
                  obs (vec (:observations ev))
                  history' (reduce (fn [h o]
                                     (update h (:entity-id o) (fnil conj []) t))
                                   history obs)
                  st' (st/commit prev ev)
                  atoms [:b0 :b1 :b2 :b3 :b4 :b5 :b6 :b7]
                  owned' (:atom->col st')
                  owned-prev (:atom->col prev)
                  expected-pending
                  (into {}
                        (for [atom atoms
                              :when (not (contains? owned' atom))
                              :let [ts (window-obs history' atom t)]
                              :when (seq ts)]
                          [atom ts]))
                  prev-col-ids (set (keys (:columns prev)))
                  cols' (:columns st')
                  new-ids (set (remove prev-col-ids (keys cols')))
                  removed-ids (set (remove (set (keys cols')) prev-col-ids))
                  win-counts (into {} (for [atom atoms]
                                        [atom (count (window-obs history' atom t))]))
                  expected-born-atoms
                  (->> atoms
                       (filter #(and (not (contains? owned-prev %))
                                     (>= (long (get win-counts % 0)) 2)))
                       (sort-by pr-str)
                       vec)
                  actual-born-cols (->> new-ids
                                        (map #(get cols' %))
                                        (sort-by (comp pr-str :id))
                                        vec)
                  actual-born-atoms (mapv :atom actual-born-cols)
                  prev-next (long (get-in prev [:ids :next-col] 0))
                  expected-new-ids
                  (mapv (fn [i] (keyword (str "col:" i)))
                        (range prev-next (+ prev-next (count expected-born-atoms))))
                  actual-new-ids (mapv :id actual-born-cols)
                  expected-dead
                  (->> (vals (:columns prev))
                       (filter #(= t (+ (long (or (:last-active-event %) 0)) 200)))
                       (map :id)
                       set)
                  tombstones (get-in st' [:ids :tombstones :columns] #{})
                  pending-ok (= expected-pending (:pending st'))
                  births-ok (and (= expected-born-atoms actual-born-atoms)
                                 (= expected-new-ids actual-new-ids))
                  ids-ok (and (= (long (get-in st' [:ids :next-col] 0))
                                 (+ prev-next (count expected-born-atoms)))
                              (every? #(contains? cols' %) actual-new-ids))
                  deaths-ok (and (= expected-dead removed-ids)
                                 (every? #(contains? tombstones %) removed-ids))
                  epochs-ok (and (= t (:observation-epoch st'))
                                 (= t (:stream-event-index st')))
                  valid (and pending-ok births-ok ids-ok deaths-ok epochs-ok)]
              (if valid
                (recur (inc t) st' history' ok? first-error)
                (recur (inc t) st' history' false
                       (or first-error
                           {:t t :pending pending-ok :births births-ok
                            :ids ids-ok :deaths deaths-ok :epochs epochs-ok}))))))))
    (catch Throwable e
      {:ok? false :error (ex-message e) :state nil})))

(defn row5b []
  (let [cb (attempt-val #(fx/col-window-boundary))
        at (:at cb)
        state-at (fn [t] (when at (attempt-val (fn [] (at t)))))
        s20 (state-at 20) s21 (state-at 21) s22 (state-at 22) s41 (state-at 41)
        s220 (state-at 220) s221 (state-at 221) s222 (state-at 222)
        p102 (col-property-probe 102)
        p103 (col-property-probe 103)
        checks
        {:birth20 (chk #(and (some? s20)
                             (= #{:col:0 :col:1 :col:2} (col-keys s20))
                             (= {:col:0 :a0 :col:1 :a1 :col:2 :a3}
                                (into {} (for [[k c] (:columns s20)]
                                           [k (:atom c)])))))
         :pending20 (chk #(and (some? s20)
                               (= {:a2 [1] :a4 [1]} (:pending s20))))
         :birth21 (chk #(and (some? s21)
                             (= #{:col:0 :col:1 :col:2} (col-keys s21))
                             (= {:a2 [21] :a4 [21]} (:pending s21))))
         :birth22 (chk #(and (some? s22)
                             (= #{:col:0 :col:1 :col:2 :col:3} (col-keys s22))
                             (= :a2 (get-in s22 [:columns :col:3 :atom]))
                             (= {:a4 [21]} (:pending s22))))
         :pending41 (chk #(and (some? s41) (empty? (:pending s41))))
         :death220 (chk #(and (some? s220) (= #{:col:3} (col-keys s220))))
         :death221 (chk #(and (some? s221) (= #{:col:3} (col-keys s221))))
         :death222 (chk #(and (some? s222) (empty? (col-keys s222))))
         :tombstones222 (chk #(and (= #{:col:0 :col:1 :col:2 :col:3}
                                      (get-in s222 [:ids :tombstones :columns]))
                                   (= 4 (get-in s222 [:ids :next-col]))))
         :property102 (chk #(:ok? p102))
         :property103 (chk #(:ok? p103))
         :property102-match (chk #(= (canonical (:state p102))
                                     (canonical (fx/run-col-property 102))))
         :property103-match (chk #(= (canonical (:state p103))
                                     (canonical (fx/run-col-property 103))))
         :deterministic (chk #(and (= (canonical (fx/run-col-property 102))
                                      (canonical (fx/run-col-property 102)))
                                   (= (canonical (fx/run-col-property 103))
                                      (canonical (fx/run-col-property 103)))))}]
    {:checks checks :pass? (every? true? (vals checks))}))

;; --- Row 8b shared helpers -------------------------------------------------

(defn- reg-members-set [s]
  (into {} (for [[rid r] (:regions s)] [rid (set (:members r))])))

(defn- epochs [s]
  [(long (get s :observation-epoch 0))
   (long (get s :region-map-epoch 0))
   (long (get s :output-epoch 0))])

(defn- edge-of [s a b]
  (aff/edge (:affinity s) a b))

(defn- cols-block [n]
  (set (map ids/col-id (range n))))

(defn- no-cross-active-edges? [s]
  (every? (fn [[[a b] e]]
            (or (not (:active? e))
                (= (get-in s [:columns a :region-id])
                   (get-in s [:columns b :region-id]))))
          (:edges (:affinity s))))

;; --- Row 8b affinity -------------------------------------------------------

(defn row8b-affinity []
  (let [ev (attempt-val #(fx/aff-evict))
        pr (attempt-val #(fx/aff-promote))
        prr (attempt-val #(fx/aff-promote-reset))
        ar (attempt-val #(fx/aff-reschedule))
        lg (attempt-val #(fx/aff-lifecycle-graph))
        e68 (edge-of (:s68 ev) :col:0 :col:1)
        e69 (edge-of (:s69 ev) :col:0 :col:1)
        e19 (edge-of (:s19 pr) :col:0 :col:1)
        e20 (edge-of (:s20 pr) :col:0 :col:1)
        e7 (edge-of (:s7 prr) :col:0 :col:1)
        e8 (edge-of (:s8 prr) :col:0 :col:1)
        e50 (edge-of (:s50 prr) :col:0 :col:1)
        ar55 (edge-of (:s55 ar) :col:0 :col:1)
        ar100 (edge-of (:s100 ar) :col:0 :col:1)
        checks
        {:evict68 (chk #(:active? e68))
         :evict69 (chk #(not (:active? e69)))
         :evict-event (chk #(= 69 (:event (first (:evictions (:affinity (:s100 ev)))))))
         :evict-alive (chk #(= #{:col:0 :col:1} (set (keys (:columns (:s100 ev))))))
         :promote19 (chk #(not (:active? e19)))
         :promote20 (chk #(:active? e20))
         :promote-counter20 (chk #(= 20 (:last-promote-counter e20)))
         :reset7 (chk #(= 7 (:promote-counter (aff/effective-counters e7 7))))
         :reset8 (chk #(and (= 0 (:promote-counter (aff/effective-counters e8 8)))
                            (not (:active? e8))))
         :reset50 (chk #(and (not (:active? e50))
                             (empty? (:regions (:s50 prr)))))
         :reschedule55 (chk #(and (:active? ar55)
                                  (< (Math/abs (- (double (:a ar55)) 0.11950379928413557))
                                     1e-9)))
         :reschedule100 (chk #(:active? ar100))
         :reschedule-crossing (chk #(= 234 (+ 55 (aff/first-k (fn [x] (<= x 0.10)) (:a ar55)))))
         :lifecycle19 (chk #(not (contains? (:regions (:s19 lg)) (fx/reg 0))))
         :lifecycle69 (chk #(and (contains? (:regions (:s69 lg)) (fx/reg 0))
                                 (= #{:col:0 :col:1 :col:2 :col:3}
                                    (set (get-in (:s69 lg) [:regions (fx/reg 0) :members])))))
         :lifecycle-birth69 (chk #(= 69 (get-in (:s69 lg) [:regions (fx/reg 0) :birth-event])))
         :lifecycle-alive80 (chk #(= 4 (count (:columns (:s80 lg)))))}]
    {:checks checks :pass? (every? true? (vals checks))}))

;; --- Row 8b lifecycle/codespace/checkpoint/cross-domain --------------------

(defn row8b-lifecycle []
  (let [birth (attempt-val #(fx/life-birth-basic))
        bint (attempt-val #(fx/life-birth-interrupt))
        split (attempt-val #(fx/life-split-basic))
        k3 (attempt-val #(fx/life-split-k3))
        small (attempt-val #(fx/life-split-ineligible-small))
        merge (attempt-val #(fx/life-merge-basic))
        trans (attempt-val #(fx/life-merge-transitive))
        minel (attempt-val #(fx/life-merge-ineligible))
        death (attempt-val #(fx/life-death))
        prec (attempt-val #(fx/life-precedence-conflict))
        defer (attempt-val #(fx/life-precedence-defer))
        pcent (attempt-val #(fx/life-placement-centroid))
        pdisp (attempt-val #(fx/life-placement-dispersed))
        pcoll (attempt-val #(fx/life-placement-collision))
        pinv (attempt-val #(fx/life-placement-invalid))
        hier (attempt-val #(fx/hier-chain-cycle))
        ident (attempt-val #(fx/identity-churn))
        sincompat (attempt-val #(fx/schema-incompat))
        sb (:state birth)
        si (:state bint)
        s120 (:s120 split)
        s120m (:s120 merge)
        sdefer1 (:s1 defer)
        sdefer2 (:s2 defer)
        checks
        {:birth301-regions (chk #(= #{:region:0} (set (keys (:regions sb)))))
         :birth301-members (chk #(= #{:col:0 :col:1 :col:2 :col:3}
                                     (set (get-in sb [:regions :region:0 :members]))))
         :birth301-event (chk #(= 50 (get-in sb [:regions :region:0 :birth-event])))
         :birth301-cols (chk #(and (= 8 (count (:columns sb)))
                                   (nil? (get-in sb [:columns :col:4 :region-id]))))
         :birth302-no-regions (chk #(and (some? si) (empty? (:regions si))))
         :birth302-cols (chk #(= 8 (count (:columns si))))
         :birth302-epochs (chk #(= [100 0 0] (epochs si)))
         :split303-pre (chk #(and (= #{:region:0} (set (keys (:regions (:s99 split)))))
                                  (= (cols-block 8)
                                     (set (get-in (:s99 split) [:regions :region:0 :members])))))
         :split303-members (chk #(= {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                                     :region:1 #{:col:4 :col:5 :col:6 :col:7}}
                                    (reg-members-set s120)))
         :split303-epochs (chk #(= [120 1 1] (epochs s120)))
         :split303-slots (chk #(and (= [1] (get-in s120 [:regions :region:0 :channel-slots :ch-a]))
                                    (= [3] (get-in s120 [:regions :region:0 :channel-slots :ch-c]))
                                    (= 4 (get-in s120 [:regions :region:1 :meta-slot]))
                                    (= [5] (get-in s120 [:regions :region:1 :channel-slots :ch-b]))
                                    (= [6] (get-in s120 [:regions :region:1 :channel-slots :ch-c]))
                                    (contains? (get-in s120 [:codespace :tombstones]) 2)))
         :split303-head (chk #(and (= [1.0 0.0]
                                      (vec (get-in s120 [:regions :region:0 :decision-head :option-values])))
                                   (= 10 (get-in s120 [:regions :region:0 :decision-head :visits]))))
         :split303-ledger (chk #(some #(= :split (:kind %)) (:ledger s120)))
         :split304-members (chk #(= {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                                     :region:1 #{:col:8 :col:9 :col:10 :col:11}
                                     :region:2 #{:col:4 :col:5 :col:6 :col:7}}
                                    (reg-members-set (:state k3))))
         :split304-epochs (chk #(= [100 1 1] (epochs (:state k3))))
         :split305-no-split (chk #(and (= #{:region:0} (set (keys (:regions (:state small)))))
                                       (= (cols-block 8)
                                          (set (get-in (:state small) [:regions :region:0 :members])))))
         :merge306-members (chk #(= {:region:0 (cols-block 8)} (reg-members-set s120m)))
         :merge306-epochs (chk #(= [120 1 1] (epochs s120m)))
         :merge306-shared (chk #(let [ch (get-in s120m [:regions :region:0 :channels :ch-shared])]
                                 (and (= 8.0 (double (:sum-counts ch)))
                                      (= 6.0 (double (:exposure ch))))))
         :merge306-head (chk #(let [h (get-in s120m [:regions :region:0 :decision-head])]
                               (and (< (Math/abs (- (double (first (:option-values h))) 0.25)) 1e-9)
                                    (< (Math/abs (- (double (second (:option-values h))) 0.75)) 1e-9)
                                    (= 40 (:visits h)))))
         :merge306-tombstones (chk #(let [tomb (get-in s120m [:codespace :tombstones])]
                                     (and (contains? tomb 3) (contains? tomb 4)
                                          (contains? tomb 5)
                                          (not-any? #(contains? (get-in s120m [:codespace :owners]) %)
                                                    [[:meta :region:1 nil 0]
                                                     [:channel :region:1 :ch-shared 0]
                                                     [:channel :region:1 :ch-incompat 0]]))))
         :merge306-remap (chk #(and (some #(= :merge (:kind %)) (:ledger s120m))
                                    (some #(= :slot-retire (:kind %)) (:ledger s120m))
                                    (some #(and (= :merge (:kind %))
                                                (= :archive (get-in % [:state-transfer :mode]))
                                                (true? (get-in % [:state-transfer :summary :incompatible_state_retained])))
                                          (:remap-ledger s120m))))
         :merge306-retired-archived (chk #(contains? (:archived-regions s120m) :region:1))
         :merge307-members (chk #(= {:region:0 (cols-block 12)}
                                    (reg-members-set (:state trans))))
         :merge307-epochs (chk #(= [100 1 1] (epochs (:state trans))))
         :merge307-tombstones (chk #(and (contains? (get-in (:state trans) [:ids :tombstones :regions]) :region:1)
                                         (contains? (get-in (:state trans) [:ids :tombstones :regions]) :region:2)))
         :merge307-ledger (chk #(and (some #(and (= :merge (:kind %))
                                                  (= :region:2 (get-in % [:from :region-id])))
                                           (:ledger (:state trans)))
                                     (some #(and (= :merge (:kind %))
                                                 (= :region:1 (get-in % [:from :region-id])))
                                           (:ledger (:state trans)))))
         :merge308-ineligible (chk #(= {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                                         :region:1 #{:col:4 :col:5 :col:6 :col:7}}
                                        (reg-members-set (:state minel))))
         :merge308-epochs (chk #(= [150 0 0] (epochs (:state minel))))
         :death309-state (chk #(let [d (:state death)]
                                 (and (empty? (:columns d)) (empty? (:regions d))
                                      (= #{:col:0 :col:1 :col:2 :col:3}
                                         (get-in d [:ids :tombstones :columns]))
                                      (contains? (get-in d [:ids :tombstones :regions]) :region:0)
                                      (contains? (get-in d [:codespace :tombstones]) 0)
                                      (contains? (get-in d [:codespace :tombstones]) 1)
                                      (= [210 1 1] (epochs d)))))
         :death309-empty (chk #(let [d (:empty-state death)]
                                 (and (empty? (:regions d)) (empty? (:columns d))
                                      (= [1 1 1] (epochs d)))))
         :precedence310-members (chk #(= {:region:0 (cols-block 8)
                                          :region:2 #{:col:8 :col:9 :col:10 :col:11}
                                          :region:4 #{:col:16 :col:17 :col:18 :col:19}
                                          :region:5 #{:col:12 :col:13 :col:14 :col:15}}
                                         (reg-members-set (:state prec))))
         :precedence310-columns (chk #(= (cols-block 20) (col-keys (:state prec))))
         :precedence310-tombstones (chk #(let [d (:state prec)
                                               slots (get-in d [:codespace :tombstones])]
                                          (and (contains? (get-in d [:ids :tombstones :regions]) :region:1)
                                               (contains? (get-in d [:ids :tombstones :regions]) :region:3)
                                               (= #{:col:20 :col:21 :col:22 :col:23}
                                                  (set (filter #{:col:20 :col:21 :col:22 :col:23}
                                                               (get-in d [:ids :tombstones :columns]))))
                                               (every? #(contains? slots %) [2 3 6 7]))))
         :precedence310-epochs (chk #(= [1 1 1] (epochs (:state prec))))
         :precedence310-placement (chk #(let [d (:state prec)]
                                          (and (= 5593470737194156032
                                                  (get-in d [:regions :region:0 :placement :placement-cell]))
                                               (= 5593470737194156032
                                                  (get-in d [:regions :region:0 :placement :placement-raw-cell]))
                                               (= 5575456338684674048
                                                  (get-in d [:regions :region:2 :placement :placement-cell]))
                                               (= 5593470737194156032
                                                  (get-in d [:regions :region:2 :placement :placement-raw-cell]))
                                               (= 279223176896970752
                                                  (get-in d [:regions :region:4 :placement :placement-cell]))
                                               (= -6368089873101881344
                                                  (get-in d [:regions :region:5 :placement :placement-cell])))))
         :precedence310-slots (chk #(let [d (:state prec)]
                                      (and (= 8 (get-in d [:regions :region:4 :meta-slot]))
                                           (= 9 (get-in d [:regions :region:5 :meta-slot]))
                                           (= [10] (get-in d [:regions :region:5 :channel-slots :ch2])))))
         :defer310b-s1 (chk #(and (= {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                                      :region:1 #{:col:5 :col:6 :col:7 :col:8}}
                                     (reg-members-set sdefer1))
                                   (= [1 1 0] (epochs sdefer1))
                                   (contains? (get-in sdefer1 [:ids :tombstones :columns]) :col:4)
                                   (= 99 (get-in sdefer1 [:merge-counters
                                                          (sort-by pr-str [(fx/reg 0) (fx/reg 1)])]))
                                   (= 1 (count (:ledger sdefer1)))))
         :defer310b-s2 (chk #(and (= {:region:0 (set (concat (map ids/col-id (range 4))
                                                            (map ids/col-id (range 5 9))))}
                                      (reg-members-set sdefer2))
                                   (= [2 2 1] (epochs sdefer2))
                                   (some #(= :merge (:kind %)) (:ledger sdefer2))
                                   (some #(= :slot-retire (:kind %)) (:ledger sdefer2))
                                   (let [ch (get-in sdefer2 [:regions :region:0 :channels :ch-shared])]
                                     (and (= 3 (:successes ch))
                                          (= 4 (:failures ch))))))
         :placement311-centroid (chk #(let [states (:states pcent)
                                             p19 (get-in (nth states 19) [:regions :region:0 :placement])
                                             p20 (get-in (nth states 20) [:regions :region:0 :placement])
                                             p25 (get-in (nth states 25) [:regions :region:0 :placement])]
                                         (and (= 279223176896970752 (:placement-cell p19))
                                              (= 5701557128251047936 (:placement-cell p20))
                                              (= 5701557128251047936 (:placement-cell p25))
                                              (= 5701557128251047936 (:placement-raw-cell p20)))))
         :placement311-dispersed (chk #(let [states (:states pdisp)
                                              p19 (get-in (nth states 19) [:regions :region:0 :placement])
                                              p20 (get-in (nth states 20) [:regions :region:0 :placement])
                                              p25 (get-in (nth states 25) [:regions :region:0 :placement])]
                                          (and (= -5179139571476070400 (:placement-cell p19))
                                               (= 5593470737194156032 (:placement-cell p20))
                                               (= 5593470737194156032 (:placement-cell p25)))))
         :placement311-collision (chk #(let [states (:states pcoll)
                                             s19 (nth states 19)
                                             s20 (nth states 20)
                                             s25 (nth states 25)]
                                         (and (= 279223176896970752
                                                 (get-in s19 [:regions :region:2 :placement :placement-cell]))
                                              (= -5179139571476070400
                                                 (get-in s19 [:regions :region:3 :placement :placement-cell]))
                                              (= 5593470737194156032
                                                 (get-in s20 [:regions :region:2 :placement :placement-cell]))
                                              (= 5575456338684674048
                                                 (get-in s20 [:regions :region:3 :placement :placement-cell]))
                                              (= 5593470737194156032
                                                 (get-in s20 [:regions :region:3 :placement :placement-raw-cell]))
                                              (= 5575456338684674048
                                                 (get-in s25 [:regions :region:3 :placement :placement-cell])))))
         :placement311-invalid (chk #(let [states (:states pinv)
                                            s1 (nth states 1)
                                            s2 (nth states 2)]
                                        (and (= 5701557128251047936
                                                (get-in s1 [:regions :region:0 :placement :placement-cell]))
                                             (= 5701557128251047936
                                                (get-in s2 [:regions :region:0 :placement :placement-cell]))
                                             (true? (get-in s1 [:regions :region:0 :placement :placement-valid?])))))
         :hier312-levels (chk #(= {:region:0 0 :region:1 1 :region:2 2
                                   :region:3 3 :region:4 3 :region:5 3 :region:6 4}
                                  (:levels hier)))
         :hier312-recurrent (chk #(= #{[:region:3 :region:4]
                                       [:region:4 :region:5]
                                       [:region:5 :region:3]}
                                      (:recurrent hier)))
         :hier312-acyclic-not-recurrent (chk #(not (contains? (:recurrent hier) [:region:0 :region:1])))
         :identity313-ids (chk #(let [d (:state ident)]
                                   (and (= 8 (count (:columns d)))
                                        (= 2 (count (:regions d)))
                                        (= #{:region:0 :region:1} (set (keys (:regions d))))
                                        (= {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                                            :region:1 #{:col:4 :col:5 :col:6 :col:7}}
                                           (reg-members-set d))
                                        (= 8 (get-in d [:ids :next-col]))
                                        (= 2 (get-in d [:ids :next-region]))
                                        (empty? (get-in d [:ids :tombstones :columns]))
                                        (empty? (get-in d [:ids :tombstones :regions])))))
         :identity313-placements (chk #(let [d (:state ident)
                                              ps (filter #(= :placement (:kind %)) (:ledger d))]
                                          (and (= #{70 120 170 220 270} (set (map :tx-id ps)))
                                               (= 10 (count ps))
                                               (= [300 5 0] (epochs d)))))
         :schema322-incompat (chk #(and (false? (belief/compatible? (:a sincompat) (:b sincompat)))
                                        (= [nil :incompatible] (:combine sincompat))))
         :schema322-heads (chk #(let [h1 (decision/make-head {:option-values [1.0 0.0] :visits 10})
                                       h2 (decision/make-head {:option-values [0.0 1.0] :visits 30})
                                       bad (decision/make-head
                                            {:option-values [0.0 1.0] :visits 7
                                             :schema {:schema-version 1
                                                      :type :inert-decision-head
                                                      :options [:o0 :o1] :option-dim 2
                                                      :feature-width 41}})]
                                   (and (decision/compatible? h1 h2)
                                        (not (decision/compatible? h1 bad)))))}]
    {:checks checks :pass? (every? true? (vals checks))}))

(defn row8b-codespace []
  (let [codes (attempt-val #(fx/code-slots))
        exh (attempt-val #(fx/code-exhaustion))
        codespace (:codespace codes)
        state (:state exh)
        support1 (when codespace
                   (cs/update-support codespace (fx/reg 0) :ch1-k31 31
                                      (assoc (vec (repeat 31 0.0)) 0 0.14)))
        support2 (when support1
                   (cs/update-support support1 (fx/reg 0) :ch1-k31 31
                                      (assoc (vec (repeat 31 0.0)) 0 0.16)))
        support3 (when support2
                   (cs/update-support support2 (fx/reg 0) :ch1-k31 31
                                      (assoc (vec (repeat 31 0.0)) 0 0.06)))
        support4 (when support3
                   (cs/update-support support3 (fx/reg 0) :ch1-k31 31
                                      (assoc (vec (repeat 31 0.0)) 0 0.04)))
        expanded (when state
                   (attempt-val
                    (fn []
                      (cs/expand-codespace
                       (:codespace state)
                       {:version 2 :capacity 8 :from-version 1
                        :requests [{:kind :channel :region-id (fx/reg 0)
                                    :channel-id :ch3 :block-index 0}]}))))
        exp-cs (first expanded)
        exp-alloc (second expanded)
        state-expanded (when state
                         (attempt-val
                          (fn []
                            (st/expand-codespace
                             state
                             {:version 2 :capacity 8 :from-version 1 :tx-id 1
                              :requests [{:kind :channel :region-id (fx/reg 0)
                                          :channel-id :ch3 :block-index 0}]}))))
        rollback
        (when state
          (try
            (let [before (canonical state)
                  schema {:channel-id :ch3 :type :binary :K 2
                          :prior {:alpha 1.0 :beta 1.0}
                          :support-bins [{:outcome 0} {:outcome 1}]}
                  ev {:channel-events [{:region-id (fx/reg 0) :channel-id :ch3
                                        :outcome 1 :schema schema}]}
                  err (try (st/commit state ev) :no-error
                           (catch Throwable e (or (:error (ex-data e)) :error)))]
              {:error err
               :unchanged (= before (canonical state))
               :epochs (epochs state)
               :owners (count (get-in state [:codespace :owners]))
               :ledger (count (:ledger state))})
            (catch Throwable _ nil)))
        checks
        {:slots (chk #(and (= 0 (:meta codes))
                            (= [1 2] (get (:slots codes) :ch0-k16))
                            (= [3 4 5] (get (:slots codes) :ch1-k31))
                            (= [6] (get (:slots codes) :ch2-k1))))
         :outcome-k14 (chk #(= {:slot 3 :block 0 :bit 31}
                               (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 14)))
         :outcome-k15 (chk #(= {:slot 4 :block 1 :bit 17}
                               (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 15)))
         :outcome-k30 (chk #(= {:slot 5 :block 2 :bit 17}
                               (cs/outcome-slot codespace (fx/reg 0) :ch1-k31 31 30)))
         :hysteresis (chk #(and (not (contains? (get-in support1 [:slots 3 :support-bits]) 17))
                                (contains? (get-in support2 [:slots 3 :support-bits]) 17)
                                (contains? (get-in support3 [:slots 3 :support-bits]) 17)
                                (not (contains? (get-in support4 [:slots 3 :support-bits]) 17))))
         :metadata-bits (chk #(= #{0 3 7 9 15}
                                 (cs/metadata-bits {:active? true :confidence 0.8
                                                    :surprise 0.1 :regime :stable
                                                    :family :categorical})))
         :exhaustion (chk #(and (false? (:ok? (:exhaustion exh)))
                                (= :region-code-space-exhausted (:error (:exhaustion exh)))
                                (empty? (get-in state [:codespace :ledger]))
                                (= 4 (count (get-in state [:codespace :owners])))))
         :expansion (chk #(and (= 2 (:version exp-cs))
                               (= 1 (count exp-alloc))
                               (some #(= :code-space-expand (:kind %)) (:ledger exp-cs))
                               (= 4 (count (:tombstones exp-cs)))
                               (= 1 (count (filter #(not (:tombstoned? %))
                                                   (vals (:slots exp-cs)))))))
         :state-expansion
         (chk #(and (some? state-expanded)
                    (= 2 (get-in state-expanded [:codespace :version]))
                    (= 1 (:output-epoch state-expanded))
                    (= 1 (count (filter #(not (:tombstoned? %))
                                        (vals (get-in state-expanded [:codespace :slots])))))
                    (some #(= :code-space-expand (:kind %)) (:ledger state-expanded))
                    (some #(= :code-space-expand (:kind %)) (:remap-ledger state-expanded))
                    (every? #(true? (get-in state-expanded
                                            [:codespace :slots % :tombstoned?]))
                            [0 1 2 3])))
         :state-rollback
         (chk #(and (some? rollback)
                    (= :region-code-space-exhausted (:error rollback))
                    (:unchanged rollback)
                    (= [0 0 0] (:epochs rollback))
                    (= 4 (:owners rollback))
                    (= 0 (:ledger rollback))))
         :repair-error (chk #(= :explicit-version-required
                                (error-code #(cs/repair-without-version exp-cs {}))))}]
    {:checks checks :pass? (every? true? (vals checks))}))

(defn- roundtrip-ok? [state]
  (try
    (let [cpv (cp/checkpoint state)
          text (cp/encode cpv)
          restored (cp/restore text)
          cont1 (st/commit state {})
          cont2 (st/commit restored {})]
      (and (= text (cp/encode (cp/checkpoint restored)))
           (cp/exact-restore? state restored)
           (= (:epochs cpv) (:epochs (cp/checkpoint restored)))
           (= (canonical cont1) (canonical cont2))))
    (catch Throwable _ false)))

(defn row8b-checkpoint []
  (let [scope (attempt-val #(fx/scope-mapping))
        sscope (:state scope)
        split (attempt-val #(fx/life-split-basic))
        merge (attempt-val #(fx/life-merge-basic))
        death (attempt-val #(fx/life-death))
        s120s (:s120 split)
        s120m (:s120 merge)
        sd (:state death)
        cpv (attempt-val #(cp/checkpoint sscope))
        text (when cpv (cp/encode cpv))
        migrated (when text
                   (attempt-val
                    #(cp/restore text
                                 {:expected-checkpoint-version 2
                                  :explicit-remap {:from-version 1 :to-version 2
                                                   :entries [{:kind :schema-migrate}]}})))
        rollback (when s120s
                   (let [before (canonical s120s)
                         err (try (st/commit s120s {:observations [{:features [0]}]})
                                  :no-error
                                  (catch Throwable e
                                    (or (:error (ex-data e)) :error)))]
                     {:error err
                      :unchanged (= before (canonical s120s))
                      :epochs (epochs s120s)}))
        checks
        {:scope-f1 (chk #(and (= #{:col:0} (:columns (ids/lookup-scope sscope :scope/f1)))
                               (= #{:region:0} (:regions (ids/lookup-scope sscope :scope/f1)))))
         :scope-c1 (chk #(and (= #{:col:1} (:columns (ids/lookup-scope sscope :scope/c1)))
                               (= #{:region:0} (:regions (ids/lookup-scope sscope :scope/c1)))))
         :scope-stale-error (chk #(= :stale-scope-epoch
                                    (error-code #(ids/lookup-scope sscope :scope/f1 99))))
         :scope-missing-error (chk #(= :unknown-scope
                                      (error-code #(ids/lookup-scope sscope :scope/missing))))
         :scope-not-id (chk #(and (not (ids/scope-id? :region:0))
                                  (not (ids/scope-id? :col:0))))
         :scope-checkpoint (chk #(let [restored (cp/roundtrip sscope)]
                                   (and (= (:entries (:scope-mappings sscope))
                                           (:entries (:scope-mappings restored)))
                                        (= (:epoch (:scope-mappings sscope))
                                           (:epoch (:scope-mappings restored)))
                                        (= #{:col:0} (:columns (ids/lookup-scope restored :scope/f1)))
                                        (= #{:col:1} (:columns (ids/lookup-scope restored :scope/c1))))))
         :roundtrip-split (chk #(roundtrip-ok? s120s))
         :roundtrip-merge (chk #(roundtrip-ok? s120m))
         :roundtrip-death (chk #(roundtrip-ok? sd))
         :version-mismatch (chk #(= :checkpoint-version-mismatch
                                    (error-code #(cp/restore text {:expected-checkpoint-version 2}))))
         :schema-mismatch (chk #(= :checkpoint-schema-mismatch
                                   (error-code #(cp/restore
                                                 text
                                                 {:expected-schema-hashes
                                                  (assoc (:schema-hashes cpv) :lattice "bad")}))))
         :epoch-mismatch (chk #(= :checkpoint-epoch-mismatch
                                  (error-code #(cp/restore
                                                text
                                                {:expected-epochs
                                                 (assoc (:epochs cpv) :observation 99)}))))
         :rng-mismatch (chk #(= :checkpoint-rng-mismatch
                                (error-code #(cp/restore
                                              text
                                              {:expected-rng-registry
                                               {:sampling {:seed 9 :state 9}}}))))
         :explicit-remap (chk #(some #(= :schema-migrate (:kind %)) (:ledger migrated)))
         :mid-remap-roundtrip (chk #(and (some? migrated) (roundtrip-ok? migrated)))
         :rollback-validation (chk #(and (some? rollback)
                                         (= :invalid-input (:error rollback))
                                         (:unchanged rollback)
                                         (= [120 1 1] (:epochs rollback))))}]
    {:checks checks :pass? (every? true? (vals checks))}))

(defn- event-channel-val [ev k]
  (or (get-in ev [:channels k])
      (get-in ev [:actions k])))

(defn- channel-freq [events k]
  (frequencies (keep #(event-channel-val % k) events)))

(defn- e3-first-last-match? [e3]
  (let [sources (edn/read-string (slurp "bench/fixtures/holon_567f563_src_holon.edn"))
        ds (spatial-eval/e3-dataset sources)
        ids-list (:ids ds)
        idx (into {} (map-indexed (fn [i id] [id i]) ids-list))
        expected-first (get idx (first (:walk ds)))
        expected-last (get idx (last (:walk ds)))
        events (get-in e3 [:input :events])
        tok-index (fn [kw] (when (and (keyword? kw) (str/starts-with? (name kw) "e3-t"))
                             (parse-long (subs (name kw) 4))))
        actual-first (tok-index (get-in events [0 :observations 0 :entity-id]))
        actual-last (tok-index (get-in events [(dec (count events)) :observations 0 :entity-id]))]
    (and (some? expected-first) (some? expected-last)
         (= expected-first actual-first)
         (= expected-last actual-last))))

(defn row8b-cross-domain []
  (let [doom-variants [:full :withheld-channel-ids :withheld-modality-anchors
                       :withheld-self-label :swapped-self-label
                       :swapped-action-efference :withheld-all-hints :shuffled-anchors]
        doom (into {} (for [v doom-variants]
                        [v (attempt-val #(fx/doom-like v))]))
        full-doom (:state (:full doom))
        swap-doom (:state (:swapped-action-efference doom))
        blocks4 [#{:col:0 :col:1 :col:2 :col:3}
                 #{:col:4 :col:5 :col:6 :col:7}
                 #{:col:8 :col:9 :col:10 :col:11}
                 #{:col:12 :col:13 :col:14 :col:15}]
        bnm-variants [:full :withheld-channel-ids :withheld-modality-anchors
                      :withheld-all-hints :shuffled-anchors]
        bnm (into {} (for [v bnm-variants]
                       [v (attempt-val #(fx/bnm-like v))]))
        blocks3 [#{:col:0 :col:1 :col:2 :col:3}
                 #{:col:4 :col:5 :col:6 :col:7}
                 #{:col:8 :col:9 :col:10 :col:11}]
        net-variants [:full :withheld-protocol-labels :withheld-channel-ids
                      :withheld-all-hints :withheld-modality-anchors
                      :shuffled-anchors]
        net (into {} (for [v net-variants]
                       [v (attempt-val #(fx/network-like v))]))
        blocks2 [#{:col:0 :col:1 :col:2 :col:3}
                 #{:col:4 :col:5 :col:6 :col:7}]
        e3 (attempt-val #(fx/tokenized-adapter))
        parity (attempt-val #(fx/direct-parity))
        parity-all (attempt-val #(fx/direct-parity))
        stationary (attempt-val #(fx/stationary-input))
        stationary2 (attempt-val #(fx/stationary-input))
        parity-blocks [(vec (map ids/col-id (range 0 4)))
                       (vec (map ids/col-id (range 4 8)))
                       (vec (map ids/col-id (range 8 12)))]
        parity-ref (into {}
                         (map-indexed
                          (fn [i comp]
                            [(keyword (str "region:" i)) (set comp)])
                          (ids/sort-id-vectors parity-blocks)))
        dooms-part-ok?
        (fn [v]
          (let [s (:state (get doom v))]
            (and (some? s)
                 (= 16 (count (:columns s)))
                 (= 4 (count (:regions s)))
                 (= (set blocks4) (set (vals (reg-members-set s))))
                 (= (set (keys (:regions s))) #{:region:0 :region:1 :region:2 :region:3})
                 (no-cross-active-edges? s))))
        checks
        {:doom-variants (chk #(every? dooms-part-ok? doom-variants))
         :doom-self-labels (chk #(and (some? full-doom)
                                      (= (canonical full-doom)
                                         (canonical (:state (:withheld-self-label doom))))
                                      (= (canonical full-doom)
                                         (canonical (:state (:swapped-self-label doom))))))
         :doom-channel-stats (chk #(let [fe (:events (:full doom))
                                         sw (:events (:swapped-action-efference doom))]
                                     (and (= {:a1 66 :a0 134} (channel-freq fe :action))
                                          (= {:e1 40 :e0 160} (channel-freq fe :efference))
                                          (= {:e1 40 :e0 160} (channel-freq sw :action))
                                          (= {:a1 66 :a0 134} (channel-freq sw :efference)))))
         :doom-swapped-partition (chk #(and (some? swap-doom)
                                            (= (reg-members-set full-doom)
                                               (reg-members-set swap-doom))
                                            (= (col-keys full-doom) (col-keys swap-doom))))
         :doom-deterministic (chk #(= (canonical (:state (:full doom)))
                                      (canonical (:state (fx/doom-like :full)))))
         :bnm-variants (chk #(every? (fn [v]
                                       (let [s (:state (get bnm v))]
                                         (and (some? s)
                                              (= 12 (count (:columns s)))
                                              (= 3 (count (:regions s)))
                                              (= (set blocks3) (set (vals (reg-members-set s))))
                                              (= #{:region:0 :region:1 :region:2}
                                                 (set (keys (:regions s))))
                                              (= 300 (count (:events (get bnm v))))
                                              (no-cross-active-edges? s))))
                                     bnm-variants))
         :bnm-observations (chk #(let [events (:events (:full bnm))
                                       counts (frequencies
                                               (for [ev events
                                                     o (:observations ev)]
                                                 (:entity-id o)))]
                                   (and (= 300 (count events))
                                        (= 12 (count counts))
                                        (every? #(= 100 (long %)) (vals counts)))))
         :network-variants (chk #(every? (fn [v]
                                           (let [s (:state (get net v))]
                                             (and (some? s)
                                                  (= 8 (count (:columns s)))
                                                  (= 2 (count (:regions s)))
                                                  (= (set blocks2) (set (vals (reg-members-set s))))
                                                  (= #{:region:0 :region:1}
                                                     (set (keys (:regions s))))
                                                  (= 300 (count (:events (get net v))))
                                                  (no-cross-active-edges? s))))
                                         net-variants))
         :network-deterministic (chk #(= (canonical (:state (:full net)))
                                         (canonical (:state (fx/network-like :full)))))
         :e3-counts (chk #(= {:paths 43 :entities 681 :calls 1695 :held 313
                              :non-held 1382 :groups 42 :hierarchy 42
                              :relations 1382 :events 1313 :walk 1313}
                             (:counts e3)))
         :e3-input (chk #(and (= 681 (count (get-in e3 [:input :entities])))
                              (= 1313 (count (get-in e3 [:input :events])))
                              (= {:action :act-0 :efference :act-0}
                                 (get-in e3 [:input :events 0 :actions]))))
         :e3-first-last (chk #(e3-first-last-match? e3))
         :direct-parity-s50 (chk #(= parity-ref (reg-members-set (:s50 parity))))
         :direct-parity-stable (chk #(= (reg-members-set (:s50 parity))
                                        (reg-members-set (:s100 parity))))
         :direct-parity-rerun (chk #(= (canonical (:s50 parity))
                                       (canonical (:s50 parity-all))))
         :stationary-partition (chk #(let [s (:state stationary)]
                                      (and (some? s)
                                           (= 8 (count (:columns s)))
                                           (= 2 (count (:regions s)))
                                           (= {:region:0 #{:col:0 :col:1 :col:2 :col:3}
                                               :region:1 #{:col:4 :col:5 :col:6 :col:7}}
                                              (reg-members-set s))
                                           (= 1000 (:observation-epoch s)))))
         :stationary-identity (chk #(let [s (:state stationary)]
                                      (and (some? s)
                                           (= {:a4 :col:0 :a5 :col:1 :a6 :col:2 :a7 :col:3
                                               :a0 :col:4 :a1 :col:5 :a2 :col:6 :a3 :col:7}
                                              (:atom->col s))
                                           (empty? (get-in s [:ids :tombstones :columns]))
                                           (empty? (get-in s [:ids :tombstones :regions]))
                                           (empty? (:archived-regions s)))))
         :stationary-no-transitions (chk #(let [s (:state stationary)
                                                ledger (:ledger s)]
                                            (and (every? #(<= (long (:tx-id % 0)) 200) ledger)
                                                 (every? #(<= (long (:birth-event % 0)) 140)
                                                         (vals (:regions s)))
                                                 (some? (:state stationary2))
                                                 (= (canonical s) (canonical (:state stationary2))))))}]
    {:checks checks :pass? (every? true? (vals checks))}))

(defn row8b-sections []
  {:affinity (row8b-affinity)
   :lifecycle (row8b-lifecycle)
   :codespace (row8b-codespace)
   :checkpoint (row8b-checkpoint)
   :cross-domain (row8b-cross-domain)})

(defn row8b []
  (let [sections (row8b-sections)
        checks (apply merge (map :checks (vals sections)))]
    {:checks checks
     :pass? (every? true? (map :pass? (vals sections)))}))

;; --- Row 11b calibration checks --------------------------------------------

(def expected-precision-norm
  (rcal/precision-norm (rcal/count-support-probabilities 50.0) 16))

(defn- numbers? [m ks]
  (every? #(number? (get m %)) ks))

(defn predicted-row-pass? [r]
  (and (numbers? r [:ece :raw-ece :dlog-raw :dlog-context :dlog-marginal
                    :dbrier-raw :dbrier-context :dbrier-marginal :n])
       (<= (double (:ece r)) 0.05)
       (< (double (:ece r)) (double (:raw-ece r)))
       (every? #(pos? (double (get r %)))
               [:dlog-raw :dlog-context :dlog-marginal
                :dbrier-raw :dbrier-context :dbrier-marginal])
       (= 600 (:availability-misses r))
       (= 500 (:cold-start-abstentions r))
       (= 11400 (:n r))))

(defn burst-row-pass? [r]
  (and (numbers? r [:ece :dlog :dbrier :n])
       (<= (double (:ece r)) 0.05)
       (pos? (double (:dlog r)))
       (pos? (double (:dbrier r)))
       (= 11500 (:n r))
       (= 0 (:abstentions r))))

(defn anomaly-row-pass? [r]
  (let [fpr (:fpr r)
        ff (:first-fields r)
        p (get ff :p-tail)
        ll (get ff :anomaly-log-likelihood)
        sc (get ff :anomaly-score)]
    (and (map? fpr)
         (every? #(contains? fpr %) [0.01 0.05 0.10])
         (every? (fn [[a f]] (and (number? f)
                                  (<= (Math/abs (- (double f) (double a))) 0.02)))
                 fpr)
         (number? (:detection r))
         (>= (double (:detection r)) 0.80)
         (= 99900 (:n-null r))
         (= 100 (:abstentions r))
         (number? p) (< 0.0 (double p)) (<= (double p) 1.0)
         (number? ll) (number? sc)
         (< (Math/abs (- (double ll) (Math/log (double p)))) 1e-9)
         (< (Math/abs (- (double sc) (- (double ll)))) 1e-9))))

(defn readout-row-pass? [r]
  (let [cov (:coverage r)]
    (and (numbers? r [:ece-flat :ece-top :n :dlog-uniform :dlog-raw])
         (<= (double (:ece-flat r)) 0.05)
         (<= (double (:ece-top r)) 0.05)
         (= 11500 (:n r))
         (= 100 (:abstentions r))
         (pos? (double (:dlog-uniform r)))
         (pos? (double (:dlog-raw r)))
         (map? cov)
         (every? #(contains? cov %) [0.5 0.8 0.9 0.95])
         (every? (fn [[c v]] (and (number? v)
                                  (<= (Math/abs (- (double v) (double c))) 0.05)))
                 cov))))

(defn interval-row-pass? [r]
  (let [cov (:coverage r)
        bins (:pit-bins r)]
    (and (= 12000 (:n r))
         (map? cov)
         (every? #(contains? cov %) [0.5 0.8 0.9 0.95])
         (every? (fn [[c v]] (and (number? v)
                                  (<= (Math/abs (- (double v) (double c))) 0.05)))
                 cov)
         (sequential? bins)
         (= 10 (count bins))
         (every? #(and (number? %) (<= 0.05 (double %) 0.15)) bins)
         (< (Math/abs (- (reduce + 0.0 bins) 1.0)) 1e-9)
         (number? (:precision-norm r))
         (< (Math/abs (- (double (:precision-norm r))
                         (double expected-precision-norm))) 1e-9))))

(defn cusum-row-pass? [r]
  (and (= 2504 (:first-alarm r))
       (= 4 (:delay r))
       (= 0 (:false-alarms r))))

(defn- bootstrap-ok? [m keys]
  (and (map? m)
       (every? (fn [k]
                 (let [b (get m k)
                       lo (:lower b) mean (:mean b) hi (:upper b)]
                   (and (number? lo) (number? mean) (number? hi)
                        (> (double lo) 0.0)
                        (<= (double lo) (double mean) (double hi))
                        (or (nil? (:reps b)) (= 10000 (:reps b))))))
               keys)))

(defn- condition-pass [all cond]
  (let [d (get all cond)
        rows (:rows d)]
    (case cond
      :predicted
      (and (= 3 (count rows))
           (every? predicted-row-pass? rows)
           (bootstrap-ok? (:bootstrap d)
                          [:log-raw :log-context :log-marginal
                           :brier-raw :brier-context :brier-marginal]))
      :burst
      (and (= 3 (count rows))
           (every? burst-row-pass? rows)
           (bootstrap-ok? {:log (:log-bootstrap d) :brier (:brier-bootstrap d)}
                          [:log :brier]))
      :anomaly
      (and (= 3 (count rows)) (every? anomaly-row-pass? rows))
      :readout
      (and (= 3 (count rows))
           (every? readout-row-pass? rows)
           (bootstrap-ok? {:uniform (:uniform-bootstrap d)
                           :raw (:raw-bootstrap d)}
                          [:uniform :raw]))
      :interval
      (and (= 3 (count rows)) (every? interval-row-pass? rows))
      :cusum
      (and (= 3 (count rows)) (every? cusum-row-pass? rows))
      false)))

(defn- condition-row-pass? [cond row]
  (try
    (boolean
     (case cond
       :predicted (predicted-row-pass? row)
       :burst (burst-row-pass? row)
       :anomaly (anomaly-row-pass? row)
       :readout (readout-row-pass? row)
       :interval (interval-row-pass? row)
       :cusum (cusum-row-pass? row)
       false))
    (catch Throwable _ false)))

(defn cold-start-probes []
  {:predicted
   (chk #(let [c (rcal/make-predicted-calibrator)
               p0 (rcal/predicted-predict c {:context 0 :p-raw 0.2})
               c1 (reduce (fn [c _]
                            (rcal/predicted-update c {:context 0 :p-raw 0.2} 1))
                          c (range 50))
               p1 (rcal/predicted-predict c1 {:context 0 :p-raw 0.2})]
           (and (:abstain? p0) (not (:calibrated? p0)) (= 0.5 (:p p0))
                (:calibrated? p1) (not (:abstain? p1)) (> (double (:p p1)) 0.5))))
   :anomaly
   (chk #(let [c (rcal/make-anomaly-calibrator)
               p0 (rcal/anomaly-predict c 0.0)
               c1 (reduce (fn [c _] (rcal/anomaly-observe c 0.0)) c (range 100))
               p1 (rcal/anomaly-predict c1 0.0)]
           (and (:abstain? p0) (not (:calibrated? p0)) (nil? (:p-tail p0))
                (:calibrated? p1) (= 100 (:n-history p1))
                (< (Math/abs (- (double (:p-tail p1)) (/ 101.0 102.0))) 1e-12))))
   :readout
   (chk #(let [c (rcal/make-readout-calibrator {:K 3})
               p0 (rcal/readout-predict c {:context 0 :raw [0.6 0.2 0.2]})
               c1 (reduce (fn [c t]
                            (first (rcal/readout-step
                                    c {:t t :context 0 :raw [0.6 0.2 0.2] :outcome 0})))
                          c (range 1 101))
               p1 (rcal/readout-predict c1 {:context 0 :raw [0.6 0.2 0.2]})]
           (and (:abstain? p0) (not (:calibrated? p0))
                (:calibrated? p1) (not (:abstain? p1)))))
   :burst
   (chk #(let [c0 (rcal/make-burst-calibrator)
               res (reduce (fn [{:keys [cal ok]} t]
                             (let [[c' pred] (rcal/burst-step cal 0.0 0)]
                               {:cal c'
                                :ok (and ok
                                         (if (<= t 49)
                                           (and (not (:calibrated? pred))
                                                (:abstain? pred))
                                           true))}))
                           {:cal c0 :ok true} (range 1 501))
               [c501 pred501] (rcal/burst-step (:cal res) 0.0 0)]
           (and (:ok res) (:calibrated? pred501)
                (= :active (:phase pred501))))) })

(defn cold-start-check [all]
  (let [rows (fn [k] (let [rs (get-in all [k :rows])]
                       (if (sequential? rs) (vec rs) [])))
        pred-rows (rows :predicted)
        burst-rows (rows :burst)
        anom-rows (rows :anomaly)
        read-rows (rows :readout)
        pred (and (= 3 (count pred-rows))
                  (every? #(and (= 600 (:availability-misses %))
                                (= 500 (:cold-start-abstentions %))
                                (= 11400 (:n %))) pred-rows))
        burst (and (= 3 (count burst-rows))
                   (every? #(and (= 0 (:abstentions %)) (= 11500 (:n %))) burst-rows))
        anom (and (= 3 (count anom-rows))
                  (every? #(and (= 100 (:abstentions %)) (= 99900 (:n-null %))) anom-rows))
        read (and (= 3 (count read-rows))
                  (every? #(and (= 100 (:abstentions %)) (= 11500 (:n %))) read-rows))
        probes (cold-start-probes)
        checks {:predicted-rows (boolean pred)
                :burst-rows (boolean burst)
                :anomaly-rows (boolean anom)
                :readout-rows (boolean read)
                :predicted-probe (:predicted probes)
                :anomaly-probe (:anomaly probes)
                :readout-probe (:readout probes)
                :burst-probe (:burst probes)}]
    {:checks checks :pass? (every? true? (vals checks))}))

(defn row11b []
  (let [all (attempt-val #(cal/all-calibration))
        checks {:predicted (condition-pass all :predicted)
                :burst (condition-pass all :burst)
                :anomaly (condition-pass all :anomaly)
                :readout (condition-pass all :readout)
                :interval (condition-pass all :interval)
                :cusum (condition-pass all :cusum)}
        cold (cold-start-check (or all {}))
        checks (assoc checks :cold-start (:pass? cold))]
    {:pass? (every? true? (vals checks))
     :checks checks
     :cold-start-checks (:checks cold)
     :data (or all {})}))

;; --- Default-off identity probe -------------------------------------------

(defn default-off-probe []
  (try
    (let [sig {:signal-version 1 :id :s1 :source-kind :region :source-id :region:0
               :epoch {:observation 1 :region-map 0 :output 0} :event-index 1
               :channel-id :ch :kind :binary
               :distribution {:type :beta :params {} :support []}
               :mean 0.5 :variance 0.25 :precision 4.0 :confidence 0.6
               :calibrated? true :n-samples 10
               :calibration {:ece 0.01 :log-score -0.7 :coverage 0.9
                             :reliability []}
               :regime {:flag :stable :probability 1.0}
               :provenance {:parents [] :columns [] :events [] :channels []}
               :safety {:floor? false :safe? true}}
          b (bridge/make-bridge)
          b1 (bridge/subscribe b :topic :h)
          b2 (bridge/publish-signal b1 sig)
          b3 (bridge/publish-event b2 {:observations []})
          b4 (bridge/publish-actions b3 {:action :a :efference :e :outcome 1})
          r (bridge/relay b4 {:from :unified :signals [sig]
                              :actions {:action :a} :results [1]})
          s0 (st/make-state {:seed 777})
          s1 (st/commit s0 {:observations []})
          s0b (st/make-state {:seed 777})
          checks
          {:disabled (bridge/disabled? b)
           :noop-identity (and (= b b1 b2 b3 b4)
                               (= b (:bridge r))
                               (empty? (:agent-in r))
                               (empty? (:env-in r)))
           :default-bridge-off (= b (:bridge s0))
           :state-commit-bridge-unchanged (= (:bridge s0) (:bridge s1))
           :state-deterministic (= (canonical s0) (canonical s0b))}]
      {:checks checks :pass? (every? true? (vals checks))})
    (catch Throwable e
      {:checks {:error (str (ex-message e))} :pass? false})))

;; --- Reference fixture probe ----------------------------------------------

(defn reference-probe []
  (try
    (let [r (bench/reference-fixture 601)
          st (:state r)
          events (:events r)
          ev-count (cond
                     (number? events) (long events)
                     (sequential? events) (count events)
                     :else 3000)
          c {:columns (count (:columns st))
             :regions (count (:regions st))
             :edges (count (:edges (:affinity st)))
             :channels (reduce + 0 (for [[_ reg] (:regions st)]
                                     (count (:channels reg))))
             :candidates (count (:candidates st))
             :events ev-count}]
      {:counts c
       :ok? (and (= 64 (:columns c)) (= 8 (:regions c)) (= 256 (:edges c))
                 (= 16 (:channels c)) (= 8 (:candidates c))
                 (= 3000 (:events c)))})
    (catch Throwable _
      {:counts {:columns 0 :regions 0 :edges 0 :channels 0 :candidates 0 :events 0}
       :ok? false})))

;; --- Perf normalization (exact §5.4 schemas) -------------------------------

(def expected-scaling-tuples
  #{[8 16 8 800] [64 16 8 801] [256 16 8 802]
    [8 64 8 803] [8 16 32 804] [256 64 32 805]})

(defn- normalize-timed [raw expected-n tmed tp99]
  (let [raw (or raw {})
        n (long (or (:n raw) 0))
        med (:median-ms raw)
        mean (:mean-ms raw)
        p99 (:p99-ms raw)
        numeric-ok (and (number? med) (number? mean) (number? p99)
                        (>= (double med) 0.0) (>= (double mean) 0.0)
                        (>= (double p99) 0.0))
        pass? (boolean (and numeric-ok (= expected-n n)
                            (<= (double med) (double tmed))
                            (<= (double p99) (double tp99))
                            (not (false? (:pass? raw)))))]
    {:n n
     :median-ms (if (number? med) (double med) 0.0)
     :mean-ms (if (number? mean) (double mean) 0.0)
     :p99-ms (if (number? p99) (double p99) 0.0)
     :target-median-ms tmed
     :target-p99-ms tp99
     :pass? pass?}))

(defn- scaling-info [row]
  (let [R (long (or (:regions row) 0))
        C (long (or (:channels row) 0))
        M (long (or (:candidates row) 0))
        seed (long (or (:seed row) 0))
        fxr (attempt-val #(bench/scaling-fixture R C M seed))
        st (:state fxr)
        fixture-deg (if st
                      (reduce max 0 (for [v (vals (:adj (:affinity st)))] (count v)))
                      999)
        raw-bytes (:state-bytes row)
        raw-deg (:max-degree row)]
    {:state-bytes (cond
                    (number? raw-bytes) (long raw-bytes)
                    st (utf8-bytes (schema/canonical-edn st))
                    :else 0)
     :max-degree (long (if (number? raw-deg) (long raw-deg) fixture-deg))
     :edges (if st (count (:edges (:affinity st))) 0)
     :slots (if st (count (:slots (:codespace st))) 0)
     :columns (if st (count (:columns st)) 0)
     :region-count (if st (count (:regions st)) 0)
     :candidate-count (if st (count (:candidates st)) 0)}))

(defn- normalize-scaling-row [row]
  (let [R (long (or (:regions row) 0))
        C (long (or (:channels row) 0))
        M (long (or (:candidates row) 0))
        seed (long (or (:seed row) 0))
        info (scaling-info row)
        med (:median-ms row)
        mean (:mean-ms row)
        p99 (:p99-ms row)
        timing-ok (and (number? med) (number? mean) (number? p99)
                       (>= (double med) 0.0) (>= (double mean) 0.0)
                       (>= (double p99) 0.0))
        expected-tuple (contains? expected-scaling-tuples [R C M seed])
        expected-edges (* 32 R)
        expected-slots (+ R C)
        counts-ok (and (= (:columns info) (* 8 R))
                       (= (:region-count info) R)
                       (= (:candidate-count info) M)
                       (<= (long (:max-degree info)) 16))
        edges (long (:edges info))
        slots (long (:slots info))
        counts-match (and (= edges expected-edges)
                          (= (:edge-count row) expected-edges)
                          (= slots expected-slots)
                          (= (:slot-count row) expected-slots))
        pass? (boolean (and expected-tuple counts-ok counts-match timing-ok
                            (not (false? (:pass? row)))))]
    {:case (if (string? (:case row))
             (:case row)
             (str "r" R "-c" C "-m" M))
     :seed seed
     :regions R
     :channels C
     :candidates M
     :median-ms (if (number? med) (double med) 0.0)
     :mean-ms (if (number? mean) (double mean) 0.0)
     :p99-ms (if (number? p99) (double p99) 0.0)
     :state-bytes (long (:state-bytes info))
     :edge-count edges
     :slot-count slots
     :pass? pass?}))

(defn- linear-memory-ok? [rows]
  (let [by-tuple (into {} (for [r rows]
                            [[(:regions r) (:channels r) (:candidates r) (:seed r)] r]))
        bytes-of (fn [t] (long (get-in by-tuple [t :state-bytes] 0)))
        base (bytes-of [8 16 8 800])
        r64 (bytes-of [64 16 8 801])
        r256 (bytes-of [256 16 8 802])
        c64 (bytes-of [8 64 8 803])
        m32 (bytes-of [8 16 32 804])
        maxc (bytes-of [256 64 32 805])]
    (and (pos? base)
         (< base r64) (<= r64 (* 10 base))
         (< r64 r256) (<= r256 (* 40 base))
         (< base c64) (<= c64 (* 8 base))
         (< base m32) (<= m32 (* 8 base))
         (< base maxc) (<= maxc (* 128 base)))))

(defn- normalize-checkpoint [raw]
  (let [raw (or raw {})
        bytes (:bytes raw)
        med (:median-ms raw)
        p99 (:p99-ms raw)
        numeric-ok (and (number? bytes) (number? med) (number? p99)
                        (>= (long bytes) 0) (>= (double med) 0.0)
                        (>= (double p99) 0.0))
        pass? (boolean (and numeric-ok
                            (<= (long bytes) 5000000)
                            (<= (double med) 50.0)
                            (not (false? (:pass? raw)))))]
    {:bytes (if (number? bytes) (long bytes) 0)
     :median-ms (if (number? med) (double med) 0.0)
     :p99-ms (if (number? p99) (double p99) 0.0)
     :target-median-ms 50
     :target-max-bytes 5000000
     :pass? pass?}))

(defn normalize-perf [raw]
  (let [raw (or raw {})
        singleton (normalize-timed (:singleton raw) 2000 0.1 0.5)
        epoch (normalize-timed (:epoch raw) 1000 0.5 2.0)
        scaling0 (mapv normalize-scaling-row (vec (or (:scaling raw) [])))
        linear? (and (= 6 (count scaling0)) (linear-memory-ok? scaling0))
        scaling (mapv #(assoc % :pass? (boolean (and (:pass? %) linear?)))
                      scaling0)
        checkpoint (normalize-checkpoint (:checkpoint raw))]
    {:schema-version 1
     :singleton singleton
     :epoch epoch
     :scaling scaling
     :checkpoint checkpoint}))

;; --- Artifact builders -----------------------------------------------------

(defn summary-artifact [{:keys [checks counts]}]
  (let [_ (when-not (every? #(contains? checks %) check-keys)
            (throw (ex-info "missing summary check key" {:missing
                                                         (remove #(contains? checks %)
                                                                 check-keys)})))
        cks (select-keys checks check-keys)
        ok? (and (= (set check-keys) (set (keys cks)))
                 (every? true? (vals cks)))]
    {:schema-version 1
     :c0-prereg-revision 3
     :contract-revision 4
     :contract-commit "99afc52"
     :contract-errata-commit "04bc0a0"
     :status (if ok? :pass :fail)
     :checks cks
     :counts counts}))

(defn rows-artifact [{:keys [r5 r8 r11 ref]}]
  {:schema-version 1
   :row-5b r5
   :row-8b r8
   :row-11b-summary (:checks r11)
   :row-21b-reference (:counts ref)})

(defn calibration-artifact [all]
  (let [base {:schema-version 1}]
    (reduce (fn [m cond-k]
              (let [rows (get-in all [cond-k :rows] [])
                    per-seed (mapv (fn [row]
                                     (assoc row :pass?
                                            (condition-row-pass? cond-k row)))
                                   rows)]
                (assoc m cond-k per-seed)))
            base calibration-conditions)))

;; --- Deterministic bundle and main ----------------------------------------

(defn compute-deterministic []
  (let [r5 (row5b)
        r8s (row8b-sections)
        r8 {:checks (apply merge (map :checks (vals r8s)))
            :pass? (every? true? (map :pass? (vals r8s)))}
        r11 (row11b)
        ref (reference-probe)
        scan (token-scan)
        off (default-off-probe)]
    {:r5 r5 :r8 r8 :r8-sections r8s :r11 r11
     :ref ref :scan scan :off off}))

(defn perf-checks [perf ref]
  {:row-21b-singleton (boolean (and (:ok? ref)
                                    (get-in perf [:singleton :pass?])))
   :row-21b-epoch (boolean (and (:ok? ref)
                                (get-in perf [:epoch :pass?])))
   :row-21b-checkpoint (boolean (and (:ok? ref)
                                     (get-in perf [:checkpoint :pass?])))
   :row-21b-scaling (boolean (and (= 6 (count (:scaling perf)))
                                  (every? :pass? (:scaling perf))))})

(defn base-checks [d pchecks]
  (let [r8s (:r8-sections d)
        r11 (:r11 d)]
    (merge
     {:row-5b (boolean (:pass? (:r5 d)))
      :row-8b-affinity (boolean (get-in r8s [:affinity :pass?]))
      :row-8b-lifecycle (boolean (get-in r8s [:lifecycle :pass?]))
      :row-8b-codespace (boolean (get-in r8s [:codespace :pass?]))
      :row-8b-checkpoint (boolean (get-in r8s [:checkpoint :pass?]))
      :row-8b-cross-domain (boolean (get-in r8s [:cross-domain :pass?]))
      :row-11b-predicted (boolean (get-in r11 [:checks :predicted]))
      :row-11b-burst (boolean (get-in r11 [:checks :burst]))
      :row-11b-anomaly (boolean (get-in r11 [:checks :anomaly]))
      :row-11b-readout (boolean (get-in r11 [:checks :readout]))
      :row-11b-interval (boolean (get-in r11 [:checks :interval]))
      :row-11b-cusum (boolean (get-in r11 [:checks :cusum]))
      :row-11b-cold-start (boolean (get-in r11 [:checks :cold-start]))
      :engine-token-scan (boolean (:clean (:scan d)))
      :default-off-identity (boolean (:pass? (:off d)))}
     pchecks)))

(defn deterministic-counts [d]
  (let [refc (get-in d [:ref :counts])
        all (get-in d [:r11 :data])
        rows (fn [k] (get-in all [k :rows] []))]
    {:reference-columns (long (or (:columns refc) 0))
     :reference-regions (long (or (:regions refc) 0))
     :reference-edges (long (or (:edges refc) 0))
     :reference-channels (long (or (:channels refc) 0))
     :reference-candidates (long (or (:candidates refc) 0))
     :reference-events (long (or (:events refc) 0))
     :calibration-trials
     {:predicted (long (reduce + 0 (map #(long (or (:n %) 0)) (rows :predicted))))
      :burst (long (reduce + 0 (map #(long (or (:n %) 0)) (rows :burst))))
      :anomaly (long (reduce + 0 (map #(long (or (:n-null %) 0)) (rows :anomaly))))
      :readout (long (reduce + 0 (map #(long (or (:n %) 0)) (rows :readout))))
      :interval (long (reduce + 0 (map #(long (or (:n %) 0)) (rows :interval))))
      :cusum (long (* 5000 (count (rows :cusum))))}}))

(defn- compute-rows [d]
  (rows-artifact {:r5 (:r5 d) :r8 (:r8 d) :r11 (:r11 d) :ref (:ref d)}))

(defn- compute-calibration [d]
  (calibration-artifact (get-in d [:r11 :data])))

(defn -main [& _]
  (let [d1 (compute-deterministic)
        raw-perf (attempt-val #(bench/run-perf))
        perf (normalize-perf raw-perf)
        pchecks (perf-checks perf (:ref d1))
        checks1 (base-checks d1 pchecks)
        rows1 (compute-rows d1)
        cal1 (compute-calibration d1)
        counts1 (deterministic-counts d1)
        d2 (compute-deterministic)
        checks2 (base-checks d2 pchecks)
        rows2 (compute-rows d2)
        cal2 (compute-calibration d2)
        counts2 (deterministic-counts d2)
        replay-core (and (= (canonical rows1) (canonical rows2))
                         (= (canonical cal1) (canonical cal2))
                         (= (canonical checks1) (canonical checks2))
                         (= (canonical counts1) (canonical counts2)))
        checks-with-replay (assoc checks1 :deterministic-replay replay-core)
        summary1 (summary-artifact {:checks checks-with-replay :counts counts1})
        summary2 (summary-artifact
                  {:checks (assoc checks2 :deterministic-replay replay-core)
                   :counts counts2})
        replay-ok (and replay-core
                       (= (canonical summary1) (canonical summary2)))
        checks-final (assoc checks1 :deterministic-replay (boolean replay-ok))
        summary (summary-artifact {:checks checks-final :counts counts1})
        ok? (= :pass (:status summary))]
    (io/make-parents (str out-dir "/summary.edn"))
    (spit (str out-dir "/summary.edn") (str (canonical summary) "\n"))
    (spit (str out-dir "/rows.edn") (str (canonical rows1) "\n"))
    (spit (str out-dir "/calibration.edn") (str (canonical cal1) "\n"))
    (spit (str out-dir "/perf.edn") (str (canonical perf) "\n"))
    (println "C0" (if ok? "PASS" "FAIL") (pr-str (:checks summary)))
    (when-not ok? (System/exit 1))))
