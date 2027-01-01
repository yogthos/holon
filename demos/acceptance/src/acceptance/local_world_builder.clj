(ns acceptance.local-world-builder
  "Phase 1 acceptance demo — `local-world-builder` (Epic #170).
  Exercises a single canonical column (deterministic SP + local place+signal basal TM +
  `cell->sdr` + `#179` localized calibrator + soft factored looks + ordered topology +
  sparse incremental revision) in paired spatial and relational-algebra worlds, plus
  regression gates for frontier-bounded unseen extrapolation and multi-reading plan
  settling over learned single-column frames (stopping before Phase 2 multi-column consensus)."
  (:require [acceptance.harness :as h]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.place-plan :as plan]
            [holon.columns.column :as column]
            [holon.columns.frame-api :as frames]
            [holon.columns.frame-filing :as filing]
            [holon.columns.frame-topology :as topology]
            [holon.columns.looks :as looks]
            [holon.columns.ruled :as ruled]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

;; --------------------------------------------------------- sensory helpers

(defn- noisy-pat
  "Flips `k` indices of `pat` in `[0, 150)` deterministically using `r`."
  [r pat k]
  (let [gone (set (rng/sample-indices r (count pat) k))]
    (loop [out (set (keep-indexed #(when-not (gone %1) %2) pat))]
      (if (= (count pat) (count out))
        (vec (sort out))
        (recur (conj out (rng/next-int! r 150)))))))

;; ---------------------------------------------------------- paired worlds

(def ^:private spatial-moves {:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]})

(defn- spatial-world
  "Generated 3x2 room with look-alike places ([0 0] and [2 1] share :s1),
  local object/door toggle at [1 0] via :use, noisy & covered steps, plus
  copied (:s_copy) and partially-copied (:s_half) channels."
  [seed]
  (let [places (set (for [x (range 3) y (range 2)] [x y]))
        ;; [0 0] and [2 1] deliberately share :s1 look to require movement disambiguation
        s1-key (fn [at obj] (if (= at [1 0]) [:obj obj] (if (= at [2 1]) [0 0] at)))
        s2-key (fn [at] (first at))]
    {:name :spatial
     :max-states 7
     :from {:at [0 0] :obj 0}
     :signals [:a :b :c :d :use]
     :rules (ruled/by-moves spatial-moves)
     :alt-rules (topology/by-rules nil [{:left [:a :b] :right [] :provenance #{:ab}}
                                        {:left [:b :a] :right [] :provenance #{:ba}}
                                        {:left [:c :d] :right [] :provenance #{:cd}}
                                        {:left [:d :c] :right [] :provenance #{:dc}}] 1000)
     :leads (fn [{:keys [at obj] :as w} sig]
              (if (= sig :use)
                (if (= at [1 0]) (update w :obj #(- 1 (long %))) w)
                (let [to (mapv + at (spatial-moves sig))]
                  (if (places to) (assoc w :at to) w))))
     :truth-key (fn [{:keys [at obj]}] [at obj])
     :base-senses (fn [{:keys [at obj]}]
                    {:s1 (walks/pattern [:sp-s1 seed (s1-key at obj)])
                     :s2 (walks/pattern [:sp-s2 seed (s2-key at)])})
     :s1-id (fn [{:keys [at obj]}] (s1-key at obj))}))

(defn- relational-world
  "Nonspatial relational-algebra world over 6 states (0..5) + binary guard mode:
  - :rot   (cyclic, order 3 on {0,1,2} and {3,4,5})
  - :swap  (noncommutative with :rot: swaps 1<->2 and 4<->5; rot*swap != swap*rot)
  - :proj  (idempotent: collapses 2->1 and 5->4; proj*proj = proj)
  - :flip  (guarded cross-sector jump: moves x <-> x+3 only when mode=1; toggles mode when at 0)"
  [seed]
  (let [s1-key (fn [st] (if (= st 4) 1 st)) ;; look-alike aliasing: 1 and 4 share :s1
        s2-key (fn [st] (quot (long st) 3))]
    {:name :abstract
     :max-states 12
     :from {:st 0 :mode 0}
     :signals [:rot :swap :proj :flip]
     :rules (topology/by-rules nil [{:left [:rot :rot :rot] :right [] :provenance #{:rot3}}
                                    {:left [:swap :swap] :right [] :provenance #{:swap2}}
                                    {:left [:proj :proj] :right [:proj] :provenance #{:proj-idem}}] 1000)
     :alt-rules (topology/by-rules nil [{:left [:rot :rot :rot] :right [] :provenance #{:rot3}}
                                        {:left [:swap :swap] :right [] :provenance #{:swap2}}] 1000)
     :leads (fn [{:keys [st mode]} sig]
              (let [st (long st) mode (long mode)
                    sec (* 3 (quot st 3))
                    off (mod st 3)]
                (case sig
                  :rot  {:st (+ sec (mod (inc off) 3)) :mode mode}
                  :swap {:st (+ sec (case off 1 2 2 1 0)) :mode mode}
                  :proj {:st (+ sec (if (= off 2) 1 off)) :mode mode}
                  :flip (if (zero? st)
                          {:st st :mode (- 1 mode)}
                          (if (= 1 mode)
                            {:st (mod (+ st 3) 6) :mode mode}
                            {:st st :mode mode})))))
     :truth-key (fn [{:keys [st mode]}] [st mode])
     :base-senses (fn [{:keys [st]}]
                    {:s1 (walks/pattern [:ab-s1 seed (s1-key st)])
                     :s2 (walks/pattern [:ab-s2 seed (s2-key st)])})
     :s1-id (fn [{:keys [st]}] (s1-key st))}))

(defn- generate-tour
  "Generates a deterministic tour with optional noise, covered/occluded steps, and copied/half-copied channels."
  [{:keys [from signals leads truth-key base-senses s1-id]} seed steps
   {:keys [include-copies? occlude-steps noise-steps start-state]}]
  (let [r (rng/make-rng (+ 4000 (long seed)))
        occ-set (set (or occlude-steps []))
        noise-set (set (or noise-steps []))]
    (loop [i 0 w (or start-state from) out []]
      (if (= i steps)
        out
        (let [sig (when (pos? i) (nth signals (rng/next-int! r (count signals))))
              w' (if sig (leads w sig) w)
              base (base-senses w')
              s1 (if (noise-set i) (noisy-pat r (:s1 base) 1) (:s1 base))
              senses (cond
                       (= :full (get (if (map? occlude-steps) occlude-steps {}) i)) {}
                       (occ-set i) (dissoc (assoc base :s1 s1) :s1)
                       :else (cond-> (assoc base :s1 s1)
                               include-copies?
                               (assoc :s_copy s1
                                      :s_half (if (zero? (rng/next-int! r 2))
                                                (walks/pattern [:half-same seed (s1-id w')])
                                                (walks/pattern [:half-rand seed (rng/next-int! r 4)])))))]
          (recur (inc i) w' (conj out {:step i
                                       :signal sig
                                       :truth (truth-key w')
                                       :shows senses
                                       :occluded? (boolean (or (empty? senses) (occ-set i)))
                                       :noisy? (boolean (noise-set i))})))))))

;; ------------------------------------------------------- column + frames engine

(defn- make-engine
  [{:keys [signals rules]} seed sense-keys & [{:keys [use-tm?]}]]
  (let [s-dims (into {} (map (fn [k] [k 150])) sense-keys)]
    {:column (column/make {:senses s-dims :signals signals :seed (+ 77 (long seed))})
     :cal (column/make-calibrator {:min-samples 4 :window 40})
     :frames (assoc (ruled/known-to rules) :next-fit 1000000)
     :use-tm? (not= false use-tm?)}))

(defn- step-engine
  [{:keys [column cal frames use-tm?] :as eng}
   {:keys [step signal shows truth occluded? noisy?]}
   {:keys [learn? wrong-loc? wrong-places budget]
    :or {learn? true wrong-loc? false budget {:asked {:rules 0 :ties 0 :readings 0 :views 0}}}}]
  (let [issued (when signal (frames/expected frames signal))
        from-true (when signal (column/likeliest (frames/place-belief frames)))
        wrong-p (when (and wrong-loc? signal)
                  (or (first (remove #{(:place from-true)} wrong-places))
                      [999 999]))
        from-used (if (and wrong-loc? signal)
                    {:place wrong-p :weight 0.35 :reading 0}
                    from-true)
        col1 (if (and use-tm? signal (:place from-used))
               (column/expect column signal (update from-used :place topology/cell->sdr))
               (column/begin column))
        [col2 told] (column/encode col1 shows {:learn? (and learn? use-tm?)})
        [cal2 cand-rep]
        (if use-tm?
          (column/localized-candidates cal told
                                       {:column-id :col-1
                                        :place-ref (:place from-used)
                                        :signal signal
                                        :time-interval step
                                        :learn? learn?})
          [cal {:candidates [] :dropped 0 :incomplete? false :total-candidates 0 :abstain? true}])
        {:keys [state log-likelihood]}
        (frames/observe-transition frames {:signal signal :shows (:shows told)}
                                   (assoc budget :learn? learn?))
        top (first (frames/place-belief state))
        surp-count (reduce + 0 (map count (vals (:surprised told))))
        new-count (reduce + 0 (map count (vals (:new told))))
        realized (:shows told)
        hit? (and (some? issued)
                  (some? (:s1 realized))
                  (= (if (map? issued) (:s1 issued) issued) (:s1 realized)))
        all-hit? (and (map? issued)
                      (seq realized)
                      (every? (fn [[k v]] (= (get issued k) v)) realized))
        ev {:step step
            :signal signal
            :truth truth
            :occluded? occluded?
            :noisy? noisy?
            :issued (when issued (if (map? issued) (update-vals issued count) (count issued)))
            :realized (update-vals realized count)
            :prediction-hit? (boolean hit?)
            :exact-all-hit? (boolean all-hit?)
            :top-place (:place top)
            :top-weight (h/round4 (:weight top 0.0))
            :log-likelihood (h/round4 log-likelihood)
            :tm-surprised surp-count
            :tm-new new-count
            :cand-count (count (:candidates cand-rep))
            :note (cond
                    occluded? "occluded"
                    noisy? "noisy"
                    hit? "hit"
                    :else "step")}]
    [(assoc eng :column col2 :cal cal2 :frames state) ev cand-rep]))

(defn- eval-tour
  "Runs a held-out tour on `eng` (without learning in frames) and returns metrics + events."
  [eng tour {:keys [wrong-loc? wrong-places]}]
  (let [budget {:asked {:rules 0 :ties 0 :readings 0 :views 0} :learn? false}
        [end-eng evs reps]
        (reduce (fn [[e evs reps] tr]
                  (let [[e' ev rep] (step-engine e tr {:learn? false :wrong-loc? wrong-loc? :wrong-places wrong-places :budget budget})]
                    [e' (conj evs ev) (conj reps rep)]))
                [eng [] []] tour)
        non-occ (filter #(and (some? (:signal %)) (not (:occluded? %))) evs)
        n (max 1 (count non-occ))
        mean-ll (/ (double (reduce + 0.0 (map :log-likelihood non-occ))) (double n))
        hit-rate (/ (double (count (filter :prediction-hit? non-occ))) (double n))
        all-hit-rate (/ (double (count (filter :exact-all-hit? non-occ))) (double n))
        mean-top-w (/ (double (reduce + 0.0 (map :top-weight non-occ))) (double n))
        mean-surp (/ (double (reduce + 0.0 (map :tm-surprised non-occ))) (double n))
        mean-unf (/ (double (reduce + 0.0 (map #(+ (long (:tm-surprised %)) (long (:tm-new %))) non-occ))) (double n))]
    {:engine end-eng
     :events evs
     :reports reps
     :mean-ll (h/round4 mean-ll)
     :hit-rate (h/round4 hit-rate)
     :all-hit-rate (h/round4 all-hit-rate)
     :mean-top-weight (h/round4 mean-top-w)
     :mean-tm-surprised (h/round4 mean-surp)
     :mean-tm-unforetold (h/round4 mean-unf)}))

;; ------------------------------------------- sparse revision & R/2R/4R checks

(defn- incremental-and-retraction-check
  "Verifies sparse incremental revision against full replay, R/2R/4R fixed points,
  unrelated-frame bitwise invariance, and rule retraction invalidating dependents."
  [world seed]
  (let [r (rng/make-rng (+ 8800 (long seed)))
        ;; Two completely disjoint visits/frames (Frame A and Frame B)
        visit-a (generate-tour world (+ seed 10) 24 {})
        ;; Frame B uses completely distinct look patterns & distinct signals (a 4-place ring so b-rules pays for itself!)
        b-sigs [:p1 :p2]
        b-rules (topology/by-rules nil [{:left [:p1 :p2] :right [] :provenance #{:p12}}
                                        {:left [:p2 :p1] :right [] :provenance #{:p21}}] 1000)
        b-seq (vec (concat [nil] (repeat 3 :p1) (repeat 3 :p2) (repeat 3 :p1) (repeat 3 :p2) (repeat 3 :p1) (repeat 3 :p2)))
        visit-b (second
                  (reduce (fn [[pos acc] [i sig]]
                            (let [pos' (case sig :p1 (min 3 (inc (long pos))) :p2 (max 0 (dec (long pos))) pos)]
                              [pos' (conj acc {:step i :signal sig :truth [:b pos']
                                               :shows {:s1 (walks/pattern [:unrelated-b seed pos'])
                                                       :s2 (walks/pattern [:unrelated-b2 seed pos'])}})]))
                          [0 []] (map-indexed vector b-seq)))
        budget {:asked {:rules 0 :ties 0 :readings 0 :views 0}}
        run-walk (fn [init steps]
                   (reduce (fn [st {:keys [signal shows]}]
                             (:state (frames/observe-transition st {:signal signal :shows shows} budget)))
                           init steps))
        ;; Consolidate Frame A (visit 0) + Frame B (visit 1) into a clean single reading
        fixed-ask {:rules 0 :ties 0 :readings 0 :views 0}
        init (assoc (ruled/known-to (:rules world) b-rules)
                    :held [(:rules world) b-rules]
                    :next-fit 1000000)
        st-ab (run-walk (run-walk init visit-a) visit-b)
        st-base (@#'filing/again (assoc st-ab :asked fixed-ask :next-fit (count (:log st-ab)) :others []))
        st-base-end (@#'filing/ended st-base)
        fb-base-id (first (for [[id {:keys [rules table]}] (get-in st-base-end [:memory :frames])
                                :when (and (= (:shape b-rules) (:shape rules))
                                           (some (fn [[_ sig]] (#{:p1 :p2} sig)) (mapcat keys (vals table))))]
                            id))
        fb-base-before (get-in st-base-end [:memory :frames fb-base-id])
        ;; Visit Frame A again (unrelated Frame B must stay bitwise unchanged!)
        st-aba-open (run-walk (assoc st-base-end :next-fit 1000000) visit-a)
        st-aba (@#'filing/ended st-aba-open)
        frame-b-after (get-in st-aba [:memory :frames fb-base-id])
        unrelated-unchanged? (and (some? fb-base-before) (identical? fb-base-before frame-b-after))
        ;; Incremental again vs direct full lived replay on the same consolidated looks (under fixed asked budget)
        st-inc-in (assoc st-aba-open :asked fixed-ask :next-fit (count (:log st-aba-open)))
        st-inc (@#'filing/again st-inc-in)
        st-full (@#'filing/lived (merge st-inc-in (select-keys st-inc [:senses :looks :soft])) (:rulesets st-inc) true)
        inc-cost (@#'filing/in-hindsight st-inc)
        full-cost (@#'filing/in-hindsight st-full)
        ;; Sparse revision preserves unrelated clean frames bitwise identical without re-scoring
        ;; clean visits under tiny (<0.15 nat) global-odds shifts from later dirty visits.
        parity-ok? (and (= (frames/outline st-inc) (frames/outline st-full))
                        (<= (Math/abs (- inc-cost full-cost)) 0.15))
        ;; R / 2R / 4R fixed-point check: re-revising converged state 1, 2, 4 times gives identical outline & cost
        rev-once (fn [s] (@#'filing/again (assoc s :asked fixed-ask :next-fit (count (:log s)))))
        r1 (rev-once st-inc)
        r2 (rev-once r1)
        r4 (rev-once (rev-once r2))
        r2r4-ok? (and (= (frames/outline r1) (frames/outline r2) (frames/outline r4))
                      (< (Math/abs (- (@#'filing/in-hindsight r1) (@#'filing/in-hindsight r2))) 1.0e-6)
                      (< (Math/abs (- (@#'filing/in-hindsight r2) (@#'filing/in-hindsight r4))) 1.0e-6))
        ;; Rule retraction: drop (:rules world) from :held on consolidated state -> dependent Frame A re-compiles while Frame B stays bitwise identical
        st-retract (@#'filing/again (assoc st-base-end :held [b-rules] :asked fixed-ask :next-fit (count (:log st-base-end)) :others []))
        retracted-shapes (set (map (comp :shape :rules val) (get-in st-retract [:memory :frames])))
        retraction-ok? (and (some? fb-base-before)
                            (not (contains? retracted-shapes (:shape (:rules world))))
                            (contains? retracted-shapes (:shape b-rules))
                            (identical? fb-base-before (get-in st-retract [:memory :frames fb-base-id])))]
    {:unrelated-frame-bitwise-unchanged? unrelated-unchanged?
     :incremental-full-replay-parity? parity-ok?
     :inc-cost (h/round4 inc-cost)
     :full-cost (h/round4 full-cost)
     :r-2r-4r-fixed-point? r2r4-ok?
     :retraction-invalidates-dependents? retraction-ok?}))

;; ---------------------------------------------------------- recompilation check

(defn- recompilation-and-cell-sdr-check
  "Verifies `topology/cell->sdr` durability and `place-ref` survival across coordinate/topology
  recompilation and EDN snapshot/restore."
  [world seed]
  (let [tour (generate-tour world (+ seed 50) 36 {})
        [pre post] (split-at 24 tour)
        budget {:asked {:rules 0 :ties 0 :readings 0 :views 0}}
        eng0 (make-engine world seed [:s1 :s2])
        eng1 (reduce (fn [e tr] (first (step-engine e tr {:learn? true :budget budget}))) eng0 pre)
        ref0 (frames/place-ref (:frames eng1) 0)
        sdr-before (topology/cell->sdr ref0)
        ;; Force topology recompilation to :alt-rules on next observation
        eng-recomp (update eng1 :frames #(assoc % :held [(:alt-rules world)] :next-fit (count (:log %))))
        eng2 (reduce (fn [e tr] (first (step-engine e tr {:learn? true :budget budget}))) eng-recomp post)
        ref-after (frames/place-ref (:frames eng2) ref0)
        sdr-after (topology/cell->sdr ref-after)
        snap-frames (h/edn-roundtrip (:frames eng2))
        ref-snap (frames/place-ref snap-frames ref0)]
    {:cell-sdr-stable? (= sdr-before sdr-after (topology/cell->sdr ref-snap))
     :ref-before ref0
     :ref-after ref-after
     :snapshot-exact? (= (:frames eng2) snap-frames)}))

;; --------------------- frontier extrapolation & multi-reading plan settling

(defn- frontier-extrapolation-check
  "Verifies free-product / free-monoid rules name 1-step frontier coordinates adjacent to met
  places while stepping deeper beyond the frontier leaves onward mass in `:place nil`,
  conserving probability mass without generating an unbounded tree of unvisited places."
  [dom-key seed]
  (let [{:keys [rules from signals leads seen frontier beyond]}
        (case dom-key
          :spatial {:rules (topology/by-rules nil [{:left [:a :b] :right []} {:left [:b :a] :right []}
                                                   {:left [:c :d] :right []} {:left [:d :c] :right []}] 1000)
                    :from [] :signals [:a :b :c :d] :seen [:a :b] :frontier [:a :c] :beyond :a
                    :leads (fn [at sig]
                             (let [inv {:a :b :b :a :c :d :d :c}]
                               (if (= (peek at) (inv sig)) (pop at) (conj at sig))))}
          :abstract {:rules (topology/by-rules nil [{:left [:x :off] :right []} {:left [:y :off] :right []}] 1000)
                     :from [] :signals [:x :y :off] :seen [:x :off] :frontier [:x :x] :beyond :y
                     :leads (fn [at sig] (if (= :off sig) (if (seq at) (pop at) []) (conj at sig)))})
        pat (fn [at] (walks/pattern [:frontier-bound dom-key seed at]))
        walk (fn [[st at] sigs]
               (reduce (fn [[s a] sig]
                         (let [to (leads a sig)]
                           [(frames/observe s sig (pat to)) to]))
                       [st at] sigs))
        used-to (assoc (ruled/known-to rules) :usual (zipmap signals (repeat {:step 100 :same 1})))
        [state _] (walk [(frames/observe used-to nil (pat from)) from] seen)
        step-seq (fn [sigs]
                   (reduce (fn [bel sig] (:hypotheses (frames/generative-step state bel sig {})))
                           (frames/place-belief state) sigs))
        at-frontier (step-seq frontier)
        frontier-h (apply max-key :weight (filter :place at-frontier))
        past (:hypotheses (frames/generative-step state [(assoc frontier-h :weight 1.0)] beyond {}))
        weight-sum (double (reduce + 0.0 (map :weight past)))
        nil-mass (double (reduce + 0.0 (map :weight (remove :place past))))
        frontier-named? (vector? (peek (:place frontier-h)))
        weights-sum-to-one? (< (Math/abs (- 1.0 weight-sum)) 1.0e-6)
        no-depth2-invented? (every? #(or (nil? (:place %)) (= (:place frontier-h) (:place %))) past)
        onward-left-open? (< 0.5 nil-mass)]
    {:ok? (and frontier-named? weights-sum-to-one? no-depth2-invented? onward-left-open?)
     :frontier-named? frontier-named?
     :weights-sum-to-one? weights-sum-to-one?
     :no-depth2-invented? no-depth2-invented?
     :onward-left-open? onward-left-open?
     :weight-sum (h/round4 weight-sum)
     :nil-mass (h/round4 nil-mass)}))

(def ^:private plan-wanted
  (merge {:gamma 0.9
          :preferences [(Math/log 0.2) (Math/log 0.8)]
          :info-gain-weight 0.0}
         efe-math/no-parameter-learning))

(defn- wanting-step
  [state sensed]
  (let [look (looks/recognize (get-in state [:senses :look]) sensed)]
    (fn [st belief signal budget]
      (update (frames/generative-step st belief signal budget) :hypotheses
              (partial mapv (fn [{:keys [place features] :as h}]
                              (let [p (get-in features [:look look] 0.0)]
                                (cond-> h place (assoc :outcome-dist {:outcome {0 (- 1.0 p) 1 p}})))))))))

(defn- shortest-path
  [{:keys [signals leads]} from to]
  (loop [ways {from []}]
    (or (ways to)
        (recur (into ways (for [[at way] ways
                                sig signals
                                :let [nxt (leads at sig)]
                                :when (not (ways nxt))]
                            [nxt (conj way sig)]))))))

(def ^:private learned-hole-worlds
  "Cached learned 3x3-with-hole worlds (spatial grid and 2^a*3^b arithmetic twin) where the goal
  has untried signals on its frontier and beliefs span >10 readings."
  (delay
   (let [open (set (for [x (range 3) y (range 3) :when (not= [1 1] [x y])] [x y]))
         moves [[0 1] [0 -1] [1 0] [-1 0]]
         number (fn [[a b]] (long (* (Math/pow 2 a) (Math/pow 3 b))))
         at-num (into {} (map (juxt number identity)) open)
         go (fn [sigs here sig]
              (let [by-sig (zipmap sigs moves)
                    to (mapv + here (get by-sig sig))]
                (if (open to) to here)))
         specs {:spatial {:from [0 0] :signals [:a :b :c :d] :goal [2 2]
                          :leads (partial go [:a :b :c :d])
                          :starts-by-seed {1 [[0 0] [0 2]] 2 [[1 0] [0 1]] 3 [[2 0] [1 2]]}}
                :abstract {:from 1 :signals [:triple :third :double :half] :goal 36
                           :leads (fn [x sig] (number (go [:triple :third :double :half] (at-num x) sig)))
                           :starts-by-seed {1 [1 9] 2 [2 3] 3 [4 18]}}}]
     (into {}
           (for [[k world] specs
                 :let [walk (walks/wandered world 5 140)
                       st (reduce (fn [s [sig at]] (frames/observe s sig (walks/pattern at)))
                                  frames/nothing walk)]]
             [k (assoc world :state (frames/in-thought st) :at (second (peek walk)))])))))

(defn- synthetic-step
  [world belief signal _budget]
  (let [hyps (vec
              (for [{:keys [place reading weight]} belief
                    :when (some? place)
                    :let [spec (get world reading)
                          dests (get-in spec [:leads place signal])]
                    :when (some? dests)
                    [p to] (if (and (vector? dests) (vector? (first dests))) dests [[1.0 dests]])
                    :let [w (* (double weight) (double p))]
                    :when (pos? w)]
                {:place to
                 :reading reading
                 :weight w
                 :features {:look {(get-in spec [:shows to]) 1.0}}
                 :overlay {}
                 :outcome-dist {:outcome (if (= to (:goal spec)) {1 1.0} {0 1.0})}}))]
    {:hypotheses (if (seq hyps)
                   hyps
                   [{:place nil :weight 1.0 :features {} :overlay {} :outcome-dist {}}])
     :complete? true}))

(defn- frontier-plan-settling-check
  "Verifies that multi-reading plans with an unvisited goal frontier settle within `:nodes 40`,
  that minority readings with distinct opaque place IDs are not starved, and that `strays?`
  blocks premature settling when >10% of the best path enters an unopened belief."
  [dom-key seed]
  (let [{:keys [signals leads goal state at starts-by-seed] :as world} (get @learned-hole-worlds dom-key)
        starts (get starts-by-seed seed (get starts-by-seed 1))
        went (fn [[st cur] sig]
               (let [to (leads cur sig)]
                 [(frames/observe st sig (walks/pattern to)) to]))
        asked (atom [])
        reading-counts (atom [])
        chosen (fn [st]
                 (let [st (frames/in-thought st)
                       bel (frames/place-belief st)
                       res (plan/rollout st bel signals
                                         (merge plan-wanted
                                                {:step (wanting-step st (walks/pattern goal))
                                                 :budget {:nodes 40}}))]
                   (swap! reading-counts conj (count (distinct (keep :reading bel))))
                   (swap! asked conj res)
                   (:chosen res)))
        [_ tours] (reduce (fn [[[_ cur :as now] tours] start]
                            (let [now (reduce went now (shortest-path world cur start))
                                  far (count (shortest-path world start goal))]
                              (loop [[st cur :as now] now n 0]
                                (if (or (= goal cur) (< (+ 3 far) n))
                                  [now (conj tours [n far])]
                                  (recur (went now (chosen st)) (inc n))))))
                          [[state at] []] starts)
        stopped-set (set (map :stopped @asked))
        max-left-along (double (reduce max 0.0 (keep :left-along @asked)))
        max-eval (long (reduce max 0 (map :evaluated-steps @asked)))
        min-readings (long (if (seq @reading-counts) (reduce min @reading-counts) 0))
        learned-ok? (and (< 10 min-readings)
                         (= #{:settled} stopped-set)
                         (every? (fn [[n far]] (= n far)) tours)
                         (< 0.0 max-left-along 0.2)
                         (<= max-eval (* (count signals) 41)))
        ;; Synthetic sub-check A: 6-reading opaque place IDs settle at tight budget
        [on back] (if (= dom-key :spatial) [:walk :return] [:double :half])
        opaque-world (into {}
                           (for [r (range 6)
                                 :let [p0 [r 0] p1 [r 1] p2 [r 2] p3 [r 3]]]
                             [r {:goal p3
                                 :shows {p0 0 p1 1 p2 2 p3 3}
                                 :leads {p0 {on [[0.92 p1] [0.08 p0]] back p0}
                                         p1 {on [[0.92 p2] [0.08 p1]] back p0}
                                         p2 {on [[0.92 p3] [0.08 p2]] back p1}
                                         p3 {on [[0.92 p3] [0.08 p2]] back p2}}}]))
        opaque-begin (mapv (fn [r share]
                             {:place [r 0] :reading r :weight share
                              :features {:look {0 1.0}} :overlay {}})
                           (range 6) [0.7 0.06 0.06 0.06 0.06 0.06])
        opaque-res (plan/rollout opaque-world opaque-begin [on back]
                                 (merge plan-wanted {:step synthetic-step :budget {:nodes 8 :least 4}}))
        opaque-ok? (and (= on (:chosen opaque-res))
                        (= :settled (:stopped opaque-res))
                        (< (double (:left-along opaque-res)) 0.1))
        ;; Synthetic sub-check B: strays? prevents premature settling into unopened beliefs
        [go bad] (if (= dom-key :spatial) [:go :bad] [:step :abort])
        stray-world {:a {:goal 1 :shows {0 :s 1 :g} :leads {0 {go 1 bad 0} 1 {go [[0.7 1] [0.3 0]] bad 0}}}
                     :b {:goal 1 :shows {0 :s 1 :g} :leads {0 {go 1 bad 0} 1 {go [[0.05 1] [0.95 0]] bad 0}}}}
        stray-begin [{:place 0 :reading :a :weight 0.5 :features {:look {:s 1.0}} :overlay {}}
                     {:place 0 :reading :b :weight 0.5 :features {:look {:s 1.0}} :overlay {}}]
        stray-few (plan/rollout stray-world stray-begin [go bad]
                                (merge plan-wanted {:step synthetic-step :budget {:nodes 4 :least 1}}))
        stray-more (plan/rollout stray-world stray-begin [go bad]
                                 (merge plan-wanted {:step synthetic-step :budget {:nodes 16 :least 1}}))
        stray-ok? (and (= :budget (:stopped stray-few))
                       (= :settled (:stopped stray-more))
                       (< (double (:left-along stray-more)) 0.1))]
    {:ok? (and learned-ok? opaque-ok? stray-ok?)
     :learned-ok? learned-ok?
     :tours tours
     :stopped (vec (sort stopped-set))
     :min-readings min-readings
     :max-left-along (h/round4 max-left-along)
     :max-evaluated-steps max-eval
     :opaque-ok? opaque-ok?
     :opaque-stopped (:stopped opaque-res)
     :opaque-left-along (h/round4 (:left-along opaque-res))
     :stray-ok? stray-ok?
     :stray-stopped [(:stopped stray-few) (:stopped stray-more)]}))

;; ------------------------------------------------------------------ main runner

(defn run
  "Executes the Phase 1 `local-world-builder` demo and writes the artifact bundle."
  [{:keys [mode out-dir commit branch command]
    :or {mode :smoke out-dir "target/acceptance/local-world-builder"}}]
  (let [t0 (System/currentTimeMillis)
        seeds (if (= :acceptance mode) [1 2 3] [1])
        train-steps (if (= :acceptance mode) 44 30)
        test-steps (if (= :acceptance mode) 20 14)
        protocol {:schema-version 1
                  :demo :local-world-builder
                  :phase :phase-1
                  :mode mode
                  :seeds seeds
                  :train-steps train-steps
                  :test-steps test-steps
                  :controls [:beats-frozen-control
                             :beats-shuffled-sense-control
                             :exact-next-sensation-prediction-competence
                             :tm-anticipation-and-zero-frames-leakage
                             :wrong-localization-provenance-and-isolation
                             :occlusion-mints-no-look-place-or-calibrator-mutation
                             :copied-channels-do-not-multiply-confidence
                             :cell-sdr-survives-recompilation-and-snapshot
                             :retraction-invalidates-dependents
                             :incremental-parity-and-r-2r-4r-fixed-point
                             :unrelated-frames-bitwise-unchanged
                             :metamorphic-rename-and-snapshot-determinism
                             :frontier-bounded-unseen-extrapolation
                             :multi-reading-frontier-plan-settling]}
        per-seed
        (vec
         (for [seed seeds]
           (let [run-domain
                 (fn [dom-key world]
                   (let [budget {:asked {:rules 0 :ties 0 :readings 0 :views 0}}
                         ;; Training tour with noise and occasional covered sense
                         train-tour (generate-tour world (+ seed 100) train-steps
                                                   {:occlude-steps [12] :noise-steps [8 18]})
                         ;; Disjoint held-out test tour
                         test-tour (generate-tour world (+ seed 500) test-steps {:noise-steps [6]})
                         ;; Shuffled-sense training control (same signals, permuted observations)
                         r-shuf (rng/make-rng (+ 9000 (long seed)))
                         shuf-shows (vec (sort-by (fn [_] (rng/next-double! r-shuf)) (mapv :shows train-tour)))
                         shuf-tour (mapv (fn [tr sh] (assoc tr :shows sh)) train-tour shuf-shows)
                         ;; 1. Treatment (SP + basal TM + calibrator + frames)
                         eng-tr (reduce (fn [e tr] (first (step-engine e tr {:learn? true :budget budget})))
                                        (make-engine world seed [:s1 :s2] {:use-tm? true})
                                        train-tour)
                         ;; 2. No-TM control (SP/frames only; verifies zero TM->frames evidence leakage!)
                         eng-notm (reduce (fn [e tr] (first (step-engine e tr {:learn? true :budget budget})))
                                          (make-engine world seed [:s1 :s2] {:use-tm? false})
                                          train-tour)
                         ;; 3. Shuffled-sense control
                         eng-shuf (reduce (fn [e tr] (first (step-engine e tr {:learn? true :budget budget})))
                                          (make-engine world seed [:s1 :s2] {:use-tm? true})
                                          shuf-tour)
                         ;; 4. Frozen/no-learning control
                         eng-frz (make-engine world seed [:s1 :s2] {:use-tm? true})
                         ;; Evaluate all arms on the EXACT same disjoint held-out test tour!
                         eval-tr (eval-tour eng-tr test-tour {})
                         eval-notm (eval-tour eng-notm test-tour {})
                         eval-shuf (eval-tour eng-shuf test-tour {})
                         eval-frz (eval-tour eng-frz test-tour {})
                         ;; 5. Wrong/uncertain localization control (feed a genuinely DIFFERENT learned place SDR on the SAME test-tour!)
                         snap-tr-col (column/snapshot (:column eng-tr))
                         all-learned-places (vec (distinct (keep #(frames/place-ref (:frames eng-tr) %) (range (count (:log (:frames eng-tr)))))))
                         eval-wrong (eval-tour (assoc eng-tr :column (column/restored snap-tr-col))
                                               test-tour {:wrong-loc? true :wrong-places all-learned-places})
                         wrong-weights (for [rep (:reports eval-wrong) c (:candidates rep)] (:localization-weight c))
                         ;; Verify clean restoration after wrong-loc produces exact same TM predictions
                         eval-clean-after (eval-tour (assoc eng-tr :column (column/restored snap-tr-col))
                                                     (subvec test-tour 0 6) {:wrong-loc? false})
                         ;; 6. Occlusion control: full empty observation {} mints no look/place & mutates no calibrator or TM
                         cal-before (:cal eng-tr)
                         senses-before (:senses (:frames eng-tr))
                         outline-before (frames/outline (:frames eng-tr))
                         col-restored (column/restored snap-tr-col)
                         tm-before (:memories col-restored)
                         [eng-occ _ occ-rep] (step-engine (assoc eng-tr :column col-restored)
                                                          {:step 999 :signal (first (:signals world)) :shows {} :occluded? true}
                                                          {:learn? true :budget budget})
                         occ-ok? (and (= cal-before (:cal eng-occ))
                                      (= senses-before (:senses (:frames eng-occ)))
                                      (= tm-before (:memories (:column eng-occ)))
                                      (<= (reduce + 0 (frames/outline (:frames eng-occ)))
                                          (reduce + 0 outline-before))
                                      (empty? (:candidates occ-rep)))
                         ;; 7. Copied & partially-copied channel control (verifies no confidence inflation,
                         ;;    bounded one-time discovery overhead, :goes-by detection, and no spurious place explosion)
                         copy-tour (generate-tour world (+ seed 100) 44 {:include-copies? true})
                         plain-tour (mapv #(update % :shows select-keys [:s1 :s2]) copy-tour)
                         exact-copy-tour (mapv #(update % :shows select-keys [:s1 :s2 :s_copy]) copy-tour)
                         run-ll (fn [tour]
                                  (reduce (fn [[st nats] {:keys [signal shows]}]
                                            (let [{:keys [state log-likelihood]} (frames/observe-transition st {:signal signal :shows shows} {:guesses 16 :ways 0 :asked {:rules 0 :ties 0 :readings 0 :views 0}})]
                                              [state (- (double nats) (double log-likelihood))]))
                                          [(ruled/known-to (:rules world)) 0.0] tour))
                         [st-plain nats-plain] (run-ll plain-tour)
                         [st-exact nats-exact] (run-ll exact-copy-tour)
                         [st-copy nats-copy] (run-ll copy-tour)
                         top-w (fn [st] (double (:weight (first (frames/place-belief st)) 0.0)))
                         w-plain (top-w st-plain)
                         w-exact (top-w st-exact)
                         w-copy (top-w st-copy)
                         out-plain (frames/outline st-plain)
                         out-exact (frames/outline st-exact)
                         out-copy (frames/outline st-copy)
                         half-dep (- 1.0 (double (get-in st-copy [:memory :goes-by :s_half nil] 1.0)))
                         exact-overhead (- (double nats-exact) (double nats-plain))
                         copy-ok? (and (<= (reduce + 0 out-exact) (reduce + 0 out-plain))
                                       (< exact-overhead 25.0)
                                       (<= w-exact (+ w-plain 0.02))
                                       (> half-dep 0.9)
                                       (<= (reduce + 0 out-copy) (long (:max-states world)))
                                       (<= w-copy (+ w-plain 0.12)))
                         ;; 8. Recompilation & cell->sdr survival
                         recomp (recompilation-and-cell-sdr-check world seed)
                         ;; 9. Incremental revision, R/2R/4R fixed points, retraction & unrelated invariance
                         incr (incremental-and-retraction-check world seed)
                         ;; 10. Snapshot/restore determinism of full column+calibrator+frames
                         snap-bundle {:column snap-tr-col :cal (:cal eng-tr) :frames (:frames eng-tr)}
                         restored (let [{:keys [column cal frames]} (h/edn-roundtrip snap-bundle)]
                                    {:column (column/restored column) :cal cal :frames frames :use-tm? true})
                         eval-rt (eval-tour restored (subvec test-tour 0 6) {})
                         snap-eq? (= (:events eval-clean-after) (:events eval-rt))
                         ;; 11. Metamorphic sense renaming check (reuses st-plain!)
                         rename-senses (fn [tour] (mapv #(update % :shows (fn [m] (into {} (map (fn [[k v]] [(keyword (str "r-" (name k))) v])) m))) tour))
                         st-r1 (first (run-ll (rename-senses plain-tour)))
                         meta-ok? (= out-plain (frames/outline st-r1))
                         ;; 12. Frontier-bounded unseen extrapolation check (free-product / free-monoid)
                         frontier-extrap (frontier-extrapolation-check dom-key seed)
                         ;; 13. Multi-reading frontier plan settling + opaque reading & strays? regression check
                         frontier-plan (frontier-plan-settling-check dom-key seed)]
                     {:domain dom-key
                      :treatment {:mean-ll (:mean-ll eval-tr)
                                  :hit-rate (:hit-rate eval-tr)
                                  :all-hit-rate (:all-hit-rate eval-tr)
                                  :mean-top-weight (:mean-top-weight eval-tr)
                                  :mean-tm-surprised (:mean-tm-surprised eval-tr)
                                  :mean-tm-unforetold (:mean-tm-unforetold eval-tr)
                                  :outline (frames/outline (:frames eng-tr))}
                      :no-tm {:mean-ll (:mean-ll eval-notm)
                              :frames-identical? (= (:frames eng-tr) (:frames eng-notm))}
                      :shuffled-sense {:mean-ll (:mean-ll eval-shuf)
                                       :hit-rate (:hit-rate eval-shuf)
                                       :all-hit-rate (:all-hit-rate eval-shuf)}
                      :frozen {:mean-ll (:mean-ll eval-frz)
                               :hit-rate (:hit-rate eval-frz)
                               :all-hit-rate (:all-hit-rate eval-frz)}
                      :wrong-localization {:mean-tm-surprised (:mean-tm-surprised eval-wrong)
                                           :mean-tm-unforetold (:mean-tm-unforetold eval-wrong)
                                           :carries-low-weight? (every? #(= 0.35 %) wrong-weights)
                                           :isolated-after-restore? (= (take 6 (:events eval-tr)) (:events eval-clean-after))}
                      :occlusion-ok? occ-ok?
                      :copied-channel {:ok? copy-ok?
                                       :outline-plain out-plain
                                       :outline-exact out-exact
                                       :outline-copy out-copy
                                       :top-w-plain (h/round4 w-plain)
                                       :top-w-exact (h/round4 w-exact)
                                       :top-w-copy (h/round4 w-copy)
                                       :exact-overhead-nats (h/round4 exact-overhead)
                                       :half-dep (h/round4 half-dep)
                                       :overhead-nats (h/round4 (- nats-copy nats-plain))}
                      :recompilation recomp
                      :incremental incr
                      :snapshot-deterministic? snap-eq?
                      :metamorphic-rename? meta-ok?
                      :frontier-extrapolation frontier-extrap
                      :frontier-plan-settling frontier-plan
                      :events (:events eval-tr)
                      :final-frames (:frames eng-tr)
                      :snapshot snap-bundle}))]
             {:seed seed
              :spatial (run-domain :spatial (spatial-world seed))
              :abstract (run-domain :abstract (relational-world seed))})))
        both (fn [pred] (every? #(and (pred (:spatial %)) (pred (:abstract %))) per-seed))
        checks
        [(h/check :beats-frozen-control
                  (both #(and (> (:mean-ll (:treatment %)) (:mean-ll (:frozen %)))
                              (> (:hit-rate (:treatment %)) (:hit-rate (:frozen %)))))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp-ll [(:mean-ll (:treatment (:spatial s))) (:mean-ll (:frozen (:spatial s)))]
                                 :ab-ll [(:mean-ll (:treatment (:abstract s))) (:mean-ll (:frozen (:abstract s)))]
                                 :sp-hit [(:hit-rate (:treatment (:spatial s))) (:hit-rate (:frozen (:spatial s)))]
                                 :ab-hit [(:hit-rate (:treatment (:abstract s))) (:hit-rate (:frozen (:abstract s)))]}) per-seed))
         (h/check :beats-shuffled-sense-control
                  (both #(and (> (:mean-ll (:treatment %)) (:mean-ll (:shuffled-sense %)))
                              (> (:hit-rate (:treatment %)) (:hit-rate (:shuffled-sense %)))))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp-ll [(:mean-ll (:treatment (:spatial s))) (:mean-ll (:shuffled-sense (:spatial s)))]
                                 :ab-ll [(:mean-ll (:treatment (:abstract s))) (:mean-ll (:shuffled-sense (:abstract s)))]
                                 :sp-hit [(:hit-rate (:treatment (:spatial s))) (:hit-rate (:shuffled-sense (:spatial s)))]
                                 :ab-hit [(:hit-rate (:treatment (:abstract s))) (:hit-rate (:shuffled-sense (:abstract s)))]}) per-seed))
         (h/check :exact-next-sensation-prediction-competence
                  (both #(and (>= (:hit-rate (:treatment %)) 0.6)
                              (>= (:all-hit-rate (:treatment %)) 0.6)
                              (> (:hit-rate (:treatment %)) (:hit-rate (:frozen %)))
                              (> (:hit-rate (:treatment %)) (:hit-rate (:shuffled-sense %)))))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp {:tr [(:hit-rate (:treatment (:spatial s))) (:all-hit-rate (:treatment (:spatial s)))]
                                      :frz [(:hit-rate (:frozen (:spatial s))) (:all-hit-rate (:frozen (:spatial s)))]
                                      :shuf [(:hit-rate (:shuffled-sense (:spatial s))) (:all-hit-rate (:shuffled-sense (:spatial s)))]}
                                 :ab {:tr [(:hit-rate (:treatment (:abstract s))) (:all-hit-rate (:treatment (:abstract s)))]
                                      :frz [(:hit-rate (:frozen (:abstract s))) (:all-hit-rate (:frozen (:abstract s)))]
                                      :shuf [(:hit-rate (:shuffled-sense (:abstract s))) (:all-hit-rate (:shuffled-sense (:abstract s)))]}}) per-seed))
         (h/check :tm-anticipation-and-zero-frames-leakage
                  (both #(and (:frames-identical? (:no-tm %))
                              (< (:mean-tm-unforetold (:treatment %)) (:mean-tm-unforetold (:wrong-localization %)))))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp-iso (:frames-identical? (:no-tm (:spatial s)))
                                 :ab-iso (:frames-identical? (:no-tm (:abstract s)))
                                 :sp-unf [(:mean-tm-unforetold (:treatment (:spatial s))) (:mean-tm-unforetold (:wrong-localization (:spatial s)))]
                                 :ab-unf [(:mean-tm-unforetold (:treatment (:abstract s))) (:mean-tm-unforetold (:wrong-localization (:abstract s)))]}) per-seed))
         (h/check :wrong-localization-provenance-and-isolation
                  (both #(and (:carries-low-weight? (:wrong-localization %))
                              (:isolated-after-restore? (:wrong-localization %))))
                  (mapv (fn [s] {:seed (:seed s) :sp (:wrong-localization (:spatial s)) :ab (:wrong-localization (:abstract s))}) per-seed))
         (h/check :occlusion-mints-no-look-place-or-calibrator-mutation
                  (both :occlusion-ok?)
                  (mapv (fn [s] {:seed (:seed s) :sp (:occlusion-ok? (:spatial s)) :ab (:occlusion-ok? (:abstract s))}) per-seed))
         (h/check :copied-channels-do-not-multiply-confidence
                  (both #(:ok? (:copied-channel %)))
                  (mapv (fn [s] {:seed (:seed s) :sp (:copied-channel (:spatial s)) :ab (:copied-channel (:abstract s))}) per-seed))
         (h/check :cell-sdr-survives-recompilation-and-snapshot
                  (both #(and (:cell-sdr-stable? (:recompilation %)) (:snapshot-exact? (:recompilation %))))
                  (mapv (fn [s] {:seed (:seed s) :sp (:recompilation (:spatial s)) :ab (:recompilation (:abstract s))}) per-seed))
         (h/check :retraction-invalidates-dependents
                  (both #(:retraction-invalidates-dependents? (:incremental %)))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp (:retraction-invalidates-dependents? (:incremental (:spatial s)))
                                 :ab (:retraction-invalidates-dependents? (:incremental (:abstract s)))}) per-seed))
         (h/check :incremental-parity-and-r-2r-4r-fixed-point
                  (both #(and (:incremental-full-replay-parity? (:incremental %))
                              (:r-2r-4r-fixed-point? (:incremental %))))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp (select-keys (:incremental (:spatial s)) [:inc-cost :full-cost :r-2r-4r-fixed-point?])
                                 :ab (select-keys (:incremental (:abstract s)) [:inc-cost :full-cost :r-2r-4r-fixed-point?])}) per-seed))
         (h/check :unrelated-frames-bitwise-unchanged
                  (both #(:unrelated-frame-bitwise-unchanged? (:incremental %)))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp (:unrelated-frame-bitwise-unchanged? (:incremental (:spatial s)))
                                 :ab (:unrelated-frame-bitwise-unchanged? (:incremental (:abstract s)))}) per-seed))
         (h/check :metamorphic-rename-and-snapshot-determinism
                  (both #(and (:metamorphic-rename? %) (:snapshot-deterministic? %)))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp [(:metamorphic-rename? (:spatial s)) (:snapshot-deterministic? (:spatial s))]
                                 :ab [(:metamorphic-rename? (:abstract s)) (:snapshot-deterministic? (:abstract s))]}) per-seed))
         (h/check :frontier-bounded-unseen-extrapolation
                  (both #(:ok? (:frontier-extrapolation %)))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp (:frontier-extrapolation (:spatial s))
                                 :ab (:frontier-extrapolation (:abstract s))}) per-seed))
         (h/check :multi-reading-frontier-plan-settling
                  (both #(:ok? (:frontier-plan-settling %)))
                  (mapv (fn [s] {:seed (:seed s)
                                 :sp (:frontier-plan-settling (:spatial s))
                                 :ab (:frontier-plan-settling (:abstract s))}) per-seed))]
        elapsed-ms (- (System/currentTimeMillis) t0)
        passed? (h/all-passed? checks)
        summary {:schema-version 1
                 :demo :local-world-builder
                 :phase :phase-1
                 :mode mode
                 :passed? passed?
                 :inconclusive-for-broad-competence? (= :smoke mode)
                 :elapsed-ms elapsed-ms
                 :checks checks
                 :seeds (mapv (fn [{:keys [seed spatial abstract]}]
                                {:seed seed
                                 :spatial (dissoc spatial :events :final-frames :snapshot)
                                 :abstract (dissoc abstract :events :final-frames :snapshot)})
                              per-seed)}
        s0 (first per-seed)
        report-md (str "# Phase 1 Demo Report — `local-world-builder`\n\n"
                       "- **Mode:** `" (name mode) "` | **Passed:** `" passed? "` | **Elapsed:** " elapsed-ms " ms\n"
                       (when (= :smoke mode)
                         "- **Note:** Smoke run proves execution and exact invariants; run `--mode acceptance` for multi-seed evaluation.\n")
                       "\n## Control Checks\n\n"
                       (h/render-checks-table checks)
                       (h/render-frame-graph (:final-frames (:spatial s0)) "Spatial Rooms (seed 1)")
                       (h/render-trace-table (:events (:spatial s0)) "Spatial Held-Out Test Tour (seed 1)")
                       (h/render-frame-graph (:final-frames (:abstract s0)) "Abstract Relational World (seed 1)")
                       (h/render-trace-table (:events (:abstract s0)) "Abstract Held-Out Test Tour (seed 1)"))
        events-by-seed (into {} (map (fn [{:keys [seed spatial abstract]}]
                                       [seed (vec (concat (map #(assoc % :domain :spatial) (:events spatial))
                                                          (map #(assoc % :domain :abstract) (:events abstract))))])
                                     per-seed))]
    (h/write-bundle! out-dir
                     {:protocol protocol
                      :provenance (h/provenance-info {:demo :local-world-builder :mode mode :commit commit :branch branch :command command})
                      :events-by-seed events-by-seed
                      :snapshots {:spatial (:snapshot (:spatial s0))
                                  :abstract (:snapshot (:abstract s0))}
                      :summary summary
                      :report-md report-md})
    summary))
