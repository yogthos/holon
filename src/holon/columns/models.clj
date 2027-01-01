(ns holon.columns.models
  "Knows the things it met, by where moves lead on them and what is there.

  Long-term memory holds models: places on a grid, what each place showed and
  where moves are blocked. The working context holds hypotheses: this is that
  model, turned like this, and the agent is at that place of it, or it is a
  model not known yet. Each action moves all of them, and each sensation is
  evidence for or against them. When a thing is left, its most likely model is
  what is remembered.

  The steps follow the evidence based learning module of Monty
  (thousandbrainsproject/tbp.monty, evidence_matching, MIT license), with other
  means: evidence is log probability, learned from counts instead of set
  tolerances, and how an action moves is found out instead of told.

  Things that are much alike share one frame, as the rows of a table share its
  columns: the same place is the same in all of them. What one does not know of
  a place, those tell that agree with it elsewhere. A thing that turns out to
  differ from a known one becomes a row of its own with only what was seen of
  it. So what is alike is stored once, and which of them it is now, or in which
  state, is no fact of its own, but a view: what was seen, asked of the rest.

  A turn is any way to take the actions for each other that keeps how they
  relate, so it needs no space to turn in."
  (:require [holon.columns.looks :as looks]
            [holon.columns.relations :as relations]))

(def nothing
  {:looks looks/nothing :models {} :next 0 :frames 0 :moves nil :turns nil :turned {} :log [] :past [] :hypotheses [] :steps 0 :next-fit 1 :firm [0 0]})

(def ^:private config
  ;; what there is room for, not what is likely. Not for the first look at
  ;; something: what it is may be any place of any thing, and nothing tells yet
  {:room 64})

(defn- never
  "How likely something is that did not happen in so many steps."
  ^double [steps]
  (/ 0.5 (inc (double steps))))

(defn- cost ^double [p] (- (Math/log (double p))))

(defn- add-pos [a b]
  (case (count a)
    2 [(+ (double (nth a 0)) (double (nth b 0)))
       (+ (double (nth a 1)) (double (nth b 1)))]
    1 [(+ (double (nth a 0)) (double (nth b 0)))]
    3 [(+ (double (nth a 0)) (double (nth b 0)))
       (+ (double (nth a 1)) (double (nth b 1)))
       (+ (double (nth a 2)) (double (nth b 2)))]
    4 [(+ (double (nth a 0)) (double (nth b 0)))
       (+ (double (nth a 1)) (double (nth b 1)))
       (+ (double (nth a 2)) (double (nth b 2)))
       (+ (double (nth a 3)) (double (nth b 3)))]
    (mapv + a b)))

(def ^:private others-for-moves
  (memoize (fn [moves]
             (let [ks (vec (keys moves))]
               (reduce (fn [m a] (assoc m a (filterv #(not= % a) ks))) {} ks)))))

(def ^:private undone-for-moves
  (memoize (fn [moves]
             (reduce-kv
               (fn [m action move]
                 (if (every? zero? move)
                   m
                   (if-let [back (first (filter #(= (map - move) (map + (moves %) (repeat 0.0))) (keys moves)))]
                     (assoc m action back)
                     m)))
               {} moves))))

;; ------------------------------------------------------------------ the grid

(defn- turns-of
  "All ways to take the moves for each other that keep how they relate."
  [moves]
  (let [actions (keys moves) unit? (fn [v] (= 1.0 (reduce + (map #(Math/abs (double %)) v)) (reduce max (map #(Math/abs (double %)) v))))
        n (count (val (first moves))) axis (fn [i] (first (filter #(let [v (moves %)] (and (unit? v) (= 1.0 (double (v i))))) actions)))
        axes (mapv axis (range n)) named (into {} (map (fn [[a v]] [(mapv #(Math/round (* 100.0 (double %))) v) a])) moves)
        choices (fn choices [i] (if (zero? i) [[]] (for [c (choices (dec i)) a actions :when (not (some #{a} c))] (conj c a))))]
    (vec (for [images (choices n)
               :let [turn (into {} (map (fn [[a v]] [a (named (apply mapv (fn [& xs] (Math/round (* 100.0 (double (reduce + xs))))) (map (fn [x b] (mapv #(* (double x) (double %)) (moves b))) v images)))])) moves)]
               :when (and (every? some? axes) (every? some? (vals turn)) (= (count turn) (count (set (vals turn)))))]
           turn))))

;; ------------------------------------------------------------------ evidence

(defn- likelihoods
  "How much better than chance each look explains what is sensed: {look p}."
  [{:keys [looks]} sensed]
  (into {} (map (fn [[id c]] [id (if (= :new id) 1.0 (Math/exp (- (+ (double c) (Math/log (double (get-in looks [:looks id :n])))))))])) (looks/surprises looks sensed)))

(defn- make-reader
  "Precomputes look probabilities and priors for a single step so `reading` is O(1)
  for the common cases (unseen place, or known place without `told`/`came`)."
  [{:keys [looks]} {:keys [doubt change changes]} likely]
  (let [doubt (double doubt)
        change (double change)
        changes (double changes)
        all (inc (double (:n looks)))
        lmap (:looks looks)
        next-look (:next looks)
        n-ent (count likely)
        ls (object-array n-ent)
        ps (double-array n-ent)
        prs (double-array n-ent)
        p-of (volatile! (transient {}))
        pr-of (volatile! (transient {}))
        _ (let [idx (volatile! 0)]
            (reduce-kv
              (fn [_ look p]
                (let [i (long @idx)
                      pd (double p)
                      pr (/ (double (if (= :new look) 1 (:n (get lmap look)))) all)]
                  (aset ls i look)
                  (aset ps i pd)
                  (aset prs i pr)
                  (vswap! p-of assoc! look pd)
                  (vswap! pr-of assoc! look pr)
                  (vreset! idx (inc i))))
              nil likely))
        p-map (persistent! @p-of)
        pr-map (persistent! @pr-of)
        [base-sum base-max-l base-max-v max-p]
        (loop [i 0 sum 0.0 bl nil bv -1.0 mp 0.0]
          (if (= i n-ent)
            [sum bl bv mp]
            (let [pi (aget ps i)
                  v (* pi (aget prs i))
                  mp' (if (> pi mp) pi mp)]
              (if (>= v bv)
                (recur (inc i) (+ sum v) (aget ls i) v mp')
                (recur (inc i) (+ sum v) bl bv mp')))))
        base-sum (double base-sum)
        base-max-v (double base-max-v)
        min-cost (if (pos? (double max-p)) (- (Math/log (double max-p))) Double/POSITIVE_INFINITY)
        empty-res [(- (Math/log base-sum)) (if (= :new base-max-l) next-look base-max-l)]
        cache (volatile! {})
        last-cache (volatile! {})
        read4
        (fn [names last came told]
          (cond
            (and (nil? names) (nil? last) (nil? came) (nil? told))
            empty-res

            (and (nil? last) (nil? told))
            (cond
              (empty? names) empty-res
              (== 1 (count names))
              (if-let [c (get @cache names)]
                c
                (let [e (first names)
                      l (key e)
                      cd (double (val e))
                      p (double (get p-map l 0.0))
                      pr (double (get pr-map l 0.0))
                      v (* p (+ cd (* doubt pr)))
                      tot (/ (+ (* p cd) (* doubt base-sum)) (+ cd doubt))
                      best-l (if (>= v (* doubt base-max-v)) l base-max-l)
                      res [(- (Math/log tot)) (if (= :new best-l) next-look best-l)]]
                  (vswap! cache assoc names res)
                  res))
              :else
              (if-let [c (get @cache names)]
                c
                (let [acc (double-array 2)
                      bl (volatile! base-max-l)
                      bv (volatile! (* doubt base-max-v))]
                  (reduce-kv
                    (fn [_ l cnt]
                      (let [cd (double cnt)
                            p (double (get p-map l 0.0))
                            pr (double (get pr-map l 0.0))
                            v (* p (+ cd (* doubt pr)))]
                        (aset acc 0 (+ (aget acc 0) cd))
                        (aset acc 1 (+ (aget acc 1) (* p cd)))
                        (when (>= v (double @bv))
                          (vreset! bl l)
                          (vreset! bv v))))
                    nil names)
                  (let [tot (/ (+ (aget acc 1) (* doubt base-sum)) (+ (aget acc 0) doubt))
                        l @bl
                        res [(- (Math/log tot)) (if (= :new l) next-look l)]]
                    (vswap! cache assoc names res)
                    res))))

            (and (some? last) (nil? came) (nil? told))
            (if (and (some? names) (== 1 (count names)))
              (let [lk [names last]]
                (if-let [c (get @last-cache lk)]
                  c
                  (let [one-minus-c (- 1.0 change)
                        p-last (double (get p-map last 0.0))
                        e (first names)
                        l0 (key e)
                        cd (double (val e))
                        p0 (double (get p-map l0 0.0))
                        inv (/ 1.0 (+ cd 1.0))
                        tot (+ (* change (* (+ (* p0 cd) base-sum) inv)) (* one-minus-c p-last))
                        bv0 (* change (* base-max-v inv))
                        pr0 (double (get pr-map l0 0.0))
                        v0 (* p0 (+ (* change (* (+ cd pr0) inv)) (if (= l0 last) one-minus-c 0.0)))
                        [bl bv] (if (>= v0 bv0) [l0 v0] [base-max-l bv0])
                        best-l (if (= l0 last)
                                 bl
                                 (let [pr-l (double (get pr-map last 0.0))
                                       vl (* p-last (+ (* change (* pr-l inv)) one-minus-c))]
                                   (if (>= vl (double bv)) last bl)))
                        res [(- (Math/log tot)) (if (= :new best-l) next-look best-l)]]
                    (vswap! last-cache assoc lk res)
                    res)))
              (let [lk [names last]]
                (if-let [c (get @last-cache lk)]
                  c
                  (let [one-minus-c (- 1.0 change)
                        p-last (double (get p-map last 0.0))
                        acc (double-array 2)]
                    (when (seq names)
                      (reduce-kv
                        (fn [_ l cnt]
                          (let [cd (double cnt)
                                p (double (get p-map l 0.0))]
                            (aset acc 0 (+ (aget acc 0) cd))
                            (aset acc 1 (+ (aget acc 1) (* p cd)))))
                        nil names))
                    (let [inv (/ 1.0 (+ (aget acc 0) 1.0))
                          tot (+ (* change (* (+ (aget acc 1) base-sum) inv)) (* one-minus-c p-last))
                          bl (volatile! base-max-l)
                          bv (volatile! (* change (* base-max-v inv)))
                          check-l (fn [l]
                                    (let [p (double (get p-map l 0.0))
                                          pr (double (get pr-map l 0.0))
                                          nm (double (get names l 0))
                                          ever (* (+ nm pr) inv)
                                          v (* p (+ (* change ever) (if (= l last) one-minus-c 0.0)))]
                                      (when (>= v (double @bv))
                                        (vreset! bl l)
                                        (vreset! bv v))))]
                      (when (seq names)
                        (reduce-kv (fn [_ l _] (check-l l)) nil names))
                      (check-l last)
                      (let [l @bl
                            res [(- (Math/log tot)) (if (= :new l) next-look l)]]
                        (vswap! last-cache assoc lk res)
                        res))))))

            :else
            (let [shown [names last came told]]
              (if-let [c (get @cache shown)]
                c
                (let [rest-p (if (empty? told) 1.0 (- 1.0 (double (reduce-kv (fn [^double s _ v] (+ s (double v))) 0.0 told))))
                      n (if (empty? names) 0.0 (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 names)))
                      times (if (empty? came) 0.0 (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 came)))
                      d (if last 1.0 doubt)
                      inv-nd (/ 1.0 (+ n d))
                      inv-tc (when last (/ 1.0 (+ times changes)))
                      one-minus-c (- 1.0 change)
                      res
                      (loop [i 0 sum 0.0 bl nil bv -1.0]
                        (if (= i n-ent)
                          [(- (Math/log sum)) (if (= :new bl) next-look bl)]
                          (let [look (aget ls i)
                                p (aget ps i)
                                pr (aget prs i)
                                ever (* (+ (double (get names look 0))
                                           (* d (+ (double (get told look 0.0)) (* rest-p pr))))
                                        inv-nd)
                                v (* p (if last
                                         (* (+ (double (get came look 0))
                                               (* changes (+ (* change ever) (if (= look last) one-minus-c 0.0))))
                                            (double inv-tc))
                                         ever))]
                            (if (>= v bv)
                              (recur (inc i) (+ sum v) look v)
                              (recur (inc i) (+ sum v) bl bv)))))]
                  (vswap! cache assoc shown res)
                  res)))))]
    (fn
      ([] min-cost)
      ([[names last came told]] (read4 names last came told))
      ([names last came told] (read4 names last came told)))))

;; All a model knows of what happens is one table, `:links`: at a place that
;; showed this, a signal came, and then the agent was at a place that showed
;; that, so often. {[place look signal] {[place look] times}}. A signal is
;; whatever came: an action, or none, when a place is come back to. A step, a
;; way that is shut and something that opens differ only in what came next. The
;; following are views of it, nothing of them is kept.

(defn- linked-to [counts [from to]]
  (let [m (get counts from)]
    (assoc counts from (assoc (or m {}) to (inc (long (get m to 0)))))))

(defn- led-packed
  "Returns `(bit-or (bit-shift-left stayed 32) went)` for `[at look signal]` without allocating."
  ^long [links at ahead look signal]
  (if-let [ends (get links [at look signal])]
    (if (== 1 (count ends))
      (let [e (first ends)
            to (nth (key e) 0)
            nl (long (val e))]
        (cond (= to at) (bit-shift-left nl 32)
              (= to ahead) nl
              :else 0))
      (reduce-kv (fn [^long acc [to _] n]
                   (let [nl (long n)]
                     (cond (= to at) (+ acc (bit-shift-left nl 32))
                           (= to ahead) (+ acc nl)
                           :else acc)))
                 0 ends))
    0))

(defn- led
  "How often a signal left the agent where it was, and how often it led where
  it leads: [stayed went]. Anything else is neither."
  [moves {:keys [links]} at look signal]
  (if-let [ends (get links [at look signal])]
    (let [move (moves signal)
          ahead (when move (add-pos at move))
          acc (long-array 2)]
      (reduce-kv (fn [_ [to _] n]
                   (cond (= to at) (aset acc 0 (+ (aget acc 0) (long n)))
                         (= to ahead) (aset acc 1 (+ (aget acc 1) (long n))))
                   nil)
                 nil ends)
      [(aget acc 0) (aget acc 1)])
    [0 0]))

(defn- became
  "What a place that showed `was` showed after a signal that left the agent
  there: {look times}."
  [{:keys [links]} at was signal]
  (when-let [ends (when (seq links) (get links [at was signal]))]
    (reduce-kv (fn [m [to look] n] (if (= to at) (assoc m look n) m)) nil ends)))

(defn- there
  "What tells what a place shows, for `reading`. `action` is what was done if
  the agent did not get there just now, but stayed."
  [{:keys [tells]} {:keys [model last] :as h} at action]
  (let [was (get last at) names (get (:places model) at)]
    [names was (when was (became model at was action)) (when-not names (tells h at :shows))]))

(defn- read-there
  "Calls `read` directly on `(there sure h at action)` without allocating a 4-element vector."
  ([read {:keys [tells]} {:keys [model last] :as h} at action]
   (let [was (when last (get last at))
         names (get (:places model) at)]
     (read names was (when was (became model at was action)) (when (and (nil? names) tells) (tells h at :shows)))))
  ([read tells {:keys [model last] :as h} at action _]
   (let [was (when last (get last at))
         names (get (:places model) at)]
     (read names was (when was (became model at was action)) (when (and (nil? names) tells) (tells h at :shows))))))

(defonce ^:private agreeing-struct-cache (atom nil))

(defn- agreeing
  "What is known of a place from the others in the same frame: `:shows` {look p},
  and `:blocks` {action [p how often others are blocked there]}, each up to what is
  left for one like none of them. Each counts for as much as it agrees with what is
  known of this one. How rarely those in a frame differ at a place is counted, among
  them and here."
  [{:keys [models looks moves]}]
  (if (empty? models)
    (constantly nil)
    (let [sc @agreeing-struct-cache
          [rows ids-by-frame single-id shows-by-id frame-shows-at frame-blocks-at]
          (if (and sc (identical? models (:models sc)) (identical? moves (:moves sc)))
            (:val sc)
            (let [rows (group-by (comp :frame val) models)
                  ids-by-frame (update-vals rows #(mapv key %))
                  single-id (reduce-kv (fn [m f fids] (if (== 1 (count fids)) (assoc m f (nth fids 0)) m)) {} ids-by-frame)
                  shows-by-id (reduce-kv (fn [m id {:keys [places]}]
                                           (assoc m id (reduce-kv (fn [pm at names] (assoc pm at (key (apply max-key val names)))) {} places)))
                                         {} models)
                  frame-shows-at (reduce-kv
                                   (fn [fm f fids]
                                     (assoc fm f
                                            (reduce (fn [am id]
                                                      (reduce-kv (fn [am2 at _] (assoc am2 at (conj (get am2 at []) id)))
                                                                 am (get shows-by-id id)))
                                                    {} fids)))
                                   {} ids-by-frame)
                  frame-blocks-at (reduce-kv
                                    (fn [fm f fids]
                                      (assoc fm f
                                             (reduce (fn [am id]
                                                       (let [{:keys [places links]} (get models id)]
                                                         (if (empty? links)
                                                           am
                                                           (let [seen (volatile! {})]
                                                             (reduce-kv
                                                               (fn [_ [at _ a] _]
                                                                 (when (and (contains? moves a) (contains? places at))
                                                                   (let [k [at a]]
                                                                     (when-not (contains? @seen k)
                                                                       (let [ahead (add-pos at (moves a))
                                                                             at-looks (get places at)
                                                                             pt (reduce-kv (fn [^long acc lk _] (+ acc (led-packed links at ahead lk a))) 0 at-looks)
                                                                             b (unsigned-bit-shift-right pt 32)
                                                                             fr (bit-and pt 0xffffffff)]
                                                                         (vswap! seen assoc k (when (or (pos? b) (pos? fr)) [id b fr])))))))
                                                               nil links)
                                                             (reduce-kv (fn [am2 k v] (if v (assoc am2 k (conj (get am2 k []) v)) am2)) am @seen)))))
                                                     {} fids)))
                                    {} ids-by-frame)
                  v [rows ids-by-frame single-id shows-by-id frame-shows-at frame-blocks-at]]
              (reset! agreeing-struct-cache {:models models :moves moves :val v})
              v))
          all (inc (double (:n looks)))
          lmap (:looks looks)
          usual (fn ^double [look] (/ (inc (double (long (:n (get lmap look) 0)))) all))
          met (delay (reduce (fn [tally [a b]] (reduce-kv (fn [[same other] at look] (let [there (get b at)] (cond (nil? there) [same other] (= look there) [(inc (double same)) other] :else [same (inc (double other))]))) tally a))
                             [0.5 0.5] (for [[_ alike] rows :let [ids (vec (sort (map key alike)))] i (range (count ids)) j (range i)] [(get shows-by-id (ids i)) (get shows-by-id (ids j))])))
          weights (memoize (fn [id frame here]
                             (vec (for [[other _] (get rows frame) :when (not= other id) :let [there (get shows-by-id other)]]
                                    (let [[w same differ] (reduce-kv (fn [[w same differ :as so-far] at look]
                                                                       (if-let [is (get there at)]
                                                                         (let [all (+ (double same) (double differ)) odds (/ (double differ) all)]
                                                                           (if (= is look)
                                                                             [(+ (double w) (Math/log (+ odds (/ (- 1.0 odds) (usual look))))) (inc (double same)) differ]
                                                                             [(+ (double w) (Math/log odds)) same (inc (double differ))]))
                                                                         so-far))
                                                                     (into [0.0] @met) here)]
                                      [other (Math/exp (double w)) (/ (double same) (+ (double same) (double differ)))])))))
          h-shows-cache (volatile! {})
          told-for (fn [id frame places]
                     (let [k [id frame places]]
                       (or (get @h-shows-cache k)
                           (let [hs (reduce-kv (fn [pm at names] (assoc pm at (key (apply max-key val names)))) {} places)
                                 t (weights id frame hs)]
                             (vswap! h-shows-cache assoc k t)
                             t))))
          blocks-at (fn [id frame places at a]
                      (when-not (= id (get single-id frame))
                        (when-let [entries (get-in frame-blocks-at [frame [at a]])]
                          (let [has-other? (some #(not= id (nth % 0)) entries)]
                            (when has-other?
                              (let [told (told-for id frame places)
                                    bf-by-id (reduce (fn [m e] (assoc m (nth e 0) e)) {} entries)
                                    of (double (reduce (fn [^double s e]
                                                         (if (contains? bf-by-id (nth e 0))
                                                           (+ s (double (nth e 1)))
                                                           s))
                                                       1.0 told))]
                                (reduce (fn [[p often] [oid w same]]
                                          (if-let [e (get bf-by-id oid)]
                                            (let [sw (* (double same) (/ (double w) of))
                                                  b (long (nth e 1))
                                                  f (long (nth e 2))]
                                              [(+ (double p) sw) (+ (double often) (if (< f b) sw 0.0))])
                                            [p often]))
                                        [0.0 0.0] told)))))))]
      (with-meta
        (fn
          ([{:keys [id model]} at]
           (when-let [frame (:frame model)]
             (when-not (= id (get single-id frame))
               (when (get ids-by-frame frame)
                 (let [places (:places model)]
                   {:shows (when-let [sids (get-in frame-shows-at [frame at])]
                             (when (some #(not= id %) sids)
                               (let [told (told-for id frame places)
                                     of (double (reduce (fn [^double s e]
                                                          (if (contains? (get shows-by-id (nth e 0)) at)
                                                            (+ s (double (nth e 1)))
                                                            s))
                                                        1.0 told))]
                                 (reduce (fn [m [oid w same]]
                                           (if-let [lk (get (get shows-by-id oid) at)]
                                             (let [sw (* (double same) (/ (double w) of))]
                                               (assoc m lk (+ (double (get m lk 0.0)) sw)))
                                             m))
                                         {} told))))
                    :blocks (fn [a] (or (blocks-at id frame places at a) [0.0 0.0]))})))))
          ([{:keys [id model]} at mode]
           (when-let [frame (:frame model)]
             (when-not (= id (get single-id frame))
               (if (= :shows mode)
                 (when-let [sids (get-in frame-shows-at [frame at])]
                   (when (some #(not= id %) sids)
                     (let [places (:places model)
                           told (told-for id frame places)
                           of (double (reduce (fn [^double s e]
                                                (if (contains? (get shows-by-id (nth e 0)) at)
                                                  (+ s (double (nth e 1)))
                                                  s))
                                              1.0 told))]
                       (reduce (fn [m [oid w same]]
                                 (if-let [lk (get (get shows-by-id oid) at)]
                                   (let [sw (* (double same) (/ (double w) of))]
                                     (assoc m lk (+ (double (get m lk 0.0)) sw)))
                                   m))
                               {} told))))
                 (when (get frame-blocks-at frame)
                   (let [places (:places model)]
                     (fn [a] (blocks-at id frame places at a))))))))
          ([{:keys [id model]} at _mode a]
           (when-let [frame (:frame model)]
             (blocks-at id frame (:places model) at a))))
        {:single-id single-id :frame-blocks-at frame-blocks-at :frame-shows-at frame-shows-at}))))

(defonce ^:private model-stats-cache (atom {:moves nil :models nil :models-tot nil :by-id {}}))

(defn- compute-model-habit-stats [moves {:keys [places links]}]
  (let [acc (long-array 13)]
    ;; acc: 0=shut-ways 1=n-ways 2=again 3=other 4=astray 5=shown-again 6=shown-other
    ;;      7=stays 8=goes 9=came-again 10=came-other 11=same 12=differ
    (when (seq links)
      (let [ways-map (volatile! {})
            buf (long-array 5)]
        (reduce-kv
          (fn [_ [at was signal] ends]
            (let [move (moves signal)
                  ahead (when move (add-pos at move))]
              (aset buf 0 0) (aset buf 1 0) (aset buf 2 0) (aset buf 3 0) (aset buf 4 0)
              (reduce-kv
                (fn [_ [to look] n]
                  (let [nl (long n)]
                    (if (= to at)
                      (do (aset buf 0 (+ (aget buf 0) nl))
                          (aset buf 2 (+ (aget buf 2) nl))
                          (when (> nl (aget buf 3)) (aset buf 3 nl))
                          (when (= look was) (aset buf 4 (+ (aget buf 4) nl))))
                      (when move
                        (if (= to ahead)
                          (aset buf 1 (+ (aget buf 1) nl))
                          (aset acc 4 (+ (aget acc 4) nl)))))))
                nil ends)
              (when move
                (let [k [at signal]
                      pair [(aget buf 0) (aget buf 1)]]
                  (vswap! ways-map assoc k (conj (get @ways-map k []) pair))))
              (let [ct (aget buf 2)]
                (when (pos? ct)
                  (let [cs (aget buf 4)
                        cm (aget buf 3)]
                    (aset acc 7 (+ (aget acc 7) cs))
                    (aset acc 8 (+ (aget acc 8) (- ct cs)))
                    (aset acc 9 (+ (aget acc 9) (dec ct)))
                    (aset acc 10 (+ (aget acc 10) (- ct cm))))))))
          nil links)
        (reduce-kv
          (fn [_ _ looks]
            (let [cnt (count looks)]
              (loop [i 0 sb 0 sf 0 nt 0 shut 0]
                (if (= i cnt)
                  (let [n (+ sb sf)]
                    (when (pos? n)
                      (aset acc 1 (inc (aget acc 1)))
                      (when (< sf sb) (aset acc 0 (inc (aget acc 0))))
                      (aset acc 2 (+ (aget acc 2) (dec n)))
                      (aset acc 3 (+ (aget acc 3) (if (< sb sf) sb sf))))
                    (when (pos? nt)
                      (let [op (- nt shut)]
                        (aset acc 11 (+ (aget acc 11) (dec (if (> shut op) shut op))))
                        (aset acc 12 (+ (aget acc 12) (if (< shut op) shut op))))))
                  (let [[b f] (nth looks i)
                        bl (long b) fl (long f)]
                    (if (or (pos? bl) (pos? fl))
                      (recur (inc i) (+ sb bl) (+ sf fl) (inc nt) (if (< fl bl) (inc shut) shut))
                      (recur (inc i) sb sf nt shut)))))))
          nil @ways-map)))
    (when (seq places)
      (let [pbuf (long-array 2)]
        (reduce-kv
          (fn [_ _ names]
            (if (== 1 (count names))
              (let [t (long (val (first names)))]
                (when (pos? t)
                  (aset acc 5 (+ (aget acc 5) (dec t)))))
              (do (aset pbuf 0 0) (aset pbuf 1 0)
                  (reduce-kv (fn [_ _ v]
                               (let [vl (long v)]
                                 (aset pbuf 0 (+ (aget pbuf 0) vl))
                                 (when (> vl (aget pbuf 1)) (aset pbuf 1 vl))))
                             nil names)
                  (let [t (aget pbuf 0)]
                    (when (pos? t)
                      (aset acc 5 (+ (aget acc 5) (dec t)))
                      (aset acc 6 (+ (aget acc 6) (- t (aget pbuf 1)))))))))
          nil places)))
    acc))

(defn- habits
  "How ways behave, by all ways gone so far: [how often one is blocked, how much
  that is worth against having tried it, how often the agent went another way
  than it meant to, what `reading` needs]. The less often a way did something
  else than before, or a place showed something else, the more one time tells.
  `:firm` is how many times places are taken to have been as they were before
  anything was seen: [in another visit, in the same one]."
  [{:keys [models hypotheses steps moves] [across within] :firm :as state}]
  (let [h (first hypotheses)
        h-id (when h (:id h))
        h-model (when h (:model h))
        c @model-stats-cache
        same-moves? (identical? moves (:moves c))
        by-id-cache (if same-moves? (:by-id c) {})
        same-models? (and same-moves? (identical? models (:models c)) (some? (:models-tot c)))
        tot (long-array 13)]
    (if same-models?
      (let [^longs mt (:models-tot c)]
        (dotimes [i 13] (aset tot i (aget mt i)))
        (when h
          (when-let [e (when (contains? models h-id) (get by-id-cache h-id))]
            (let [^longs s (nth e 1)]
              (dotimes [i 13] (aset tot i (- (aget tot i) (aget s i))))))
          (let [e (get by-id-cache h-id)
                ^longs s (if (and e (identical? h-model (nth e 0)))
                           (nth e 1)
                           (compute-model-habit-stats moves h-model))]
            (dotimes [i 13] (aset tot i (+ (aget tot i) (aget s i)))))))
      (let [updates (volatile! nil)
            models-tot (long-array 13)
            get-stats! (fn [id model]
                         (let [entry (get by-id-cache id)]
                           (if (and entry (identical? model (nth entry 0)))
                             (nth entry 1)
                             (let [st (compute-model-habit-stats moves model)]
                               (vswap! updates assoc id [model st])
                               st))))]
        (reduce-kv (fn [_ id model]
                     (let [^longs s (get-stats! id model)]
                       (dotimes [i 13] (aset models-tot i (+ (aget models-tot i) (aget s i))))))
                   nil models)
        (dotimes [i 13] (aset tot i (aget models-tot i)))
        (when h
          (when (contains? models h-id)
            (let [^longs s (get-stats! h-id (get models h-id))]
              (dotimes [i 13] (aset tot i (- (aget tot i) (aget s i))))))
          (let [e (get by-id-cache h-id)
                ^longs s (if (and e (identical? h-model (nth e 0)))
                           (nth e 1)
                           (compute-model-habit-stats moves h-model))]
            (dotimes [i 13] (aset tot i (+ (aget tot i) (aget s i))))))
        (let [u @updates
              by-id' (if u
                       (let [m (merge by-id-cache u)] (if (> (count m) 256) u m))
                       by-id-cache)]
          (reset! model-stats-cache {:moves moves :models models :models-tot models-tot :by-id by-id'}))))
    (let [shut-ways (aget tot 0) n-ways (aget tot 1) again (aget tot 2) other (aget tot 3)
          astray (aget tot 4) shown-again (aget tot 5) shown-other (aget tot 6)
          stays (aget tot 7) goes (aget tot 8) came-again (aget tot 9) came-other (aget tot 10)
          same (aget tot 11) differ (aget tot 12)
          doubt (fn [ag ot taken] (* 2.0 (/ (+ 0.5 (double ot)) (+ 1.0 (double taken) (double ag)))))
          change (/ (+ 0.5 (double goes)) (+ 1.0 (double within) (double stays) (double goes)))
          changes (doubt came-again came-other 0)]
      [(/ (+ 0.5 (double shut-ways)) (inc (double n-ways))) (doubt again other 0)
       (/ (+ 0.5 (double astray)) (inc (double steps)))
       (let [tells (agreeing state)
             tm (meta tells)]
         {:tells tells :single-id (:single-id tm) :frame-blocks-at (:frame-blocks-at tm) :frame-shows-at (:frame-shows-at tm)
          :moves moves :others-map (others-for-moves moves)
          :holds (/ (+ 0.5 (double same)) (+ 1.0 (double same) (double differ)))
          :doubt (doubt shown-again shown-other across)
          :change change :changes changes})])))

(defn- wall-fast
  "Allocation-free `wall` with hoisted `links`, `has-links?`, `at-looks`, `single?`, `tells`.
  When `ebef-out` (`^longs` len 2) is non-nil, stores `[eb ef]` into it for `goes-new?`."
  ^double [^double often ^double worth ^double holds tells h links has-links? at at-looks single? look a ahead ^longs ebef-out]
  (if-not has-links?
    (do
      (when ebef-out (aset ebef-out 0 0) (aset ebef-out 1 0))
      (if tells
        (if-let [[p others] (tells h at :blocks a)]
          (+ (double (or others 0.0)) (* (- 1.0 (double (or p 0.0))) often))
          often)
        often))
    (let [p0 (led-packed links at ahead look a)
          hb (unsigned-bit-shift-right p0 32)
          hf (bit-and p0 0xffffffff)
          p-tot (if (or single? (nil? at-looks))
                  p0
                  (reduce-kv (fn [^long acc lk _]
                               (if (= lk look)
                                 acc
                                 (+ acc (led-packed links at ahead lk a))))
                             p0 at-looks))
          eb (unsigned-bit-shift-right p-tot 32)
          ef (bit-and p-tot 0xffffffff)
          _ (when ebef-out (aset ebef-out 0 eb) (aset ebef-out 1 ef))]
      (if (and (zero? eb) (zero? ef))
        (if tells
          (if-let [[p others] (tells h at :blocks a)]
            (+ (double (or others 0.0)) (* (- 1.0 (double (or p 0.0))) often))
            often)
          often)
        (let [usual (/ (+ (* worth often) (double eb)) (+ worth (double eb) (double ef)))
              of (if (and (== eb hb) (== ef hf))
                   usual
                   (+ (* holds usual) (* (- 1.0 holds) often)))]
          (if (and (zero? hb) (zero? hf))
            of
            (/ (+ (* worth of) (double hb)) (+ worth (double hb) (double hf)))))))))

(defn- wall
  "How likely the way is blocked: as often as it was while the place showed
  `look`. As far as that does not tell, as often as it was at all, if ways stay
  as they were when a place looks different, which `holds` says how often. What
  opens a door changes how it looks, and what else leads from there stays.
  Where nothing was tried yet, things in the same frame tell."
  (^double [habits h at look a]
   (let [moves (:moves (nth habits 3))
         move (moves a)]
     (wall habits h at look a (when move (add-pos at move)))))
  (^double [[often worth _ {:keys [holds tells]}] {:keys [model] :as h} at look a ahead]
   (let [links (:links model)
         has-links? (boolean (seq links))
         at-looks (when has-links? (get (:places model) at))
         single? (and at-looks (== 1 (count at-looks)) (= look (key (first at-looks))))]
     (wall-fast (double often) (double worth) (double holds) tells h links has-links? at at-looks single? look a ahead nil))))

(defn- shown
  "Takes note of what `:then` tells: the place shows the look, and `signal` led
  there if the agent was at this thing before. If it comes back to a place, that
  is a link from what it showed last."
  [{[at look signal] :then from :at was-there :look last-m :last model :model path :path :as h}]
  (let [was (when last-m (get last-m at))
        l1 (when signal [[from was-there signal] [at look]])
        l2 (when (and was (not= at from)) [[at was nil] [at look]])
        links (cond (and l1 l2) [l1 l2]
                    l1 [l1]
                    l2 [l2]
                    :else [])
        places (:places model)
        pm (get places at)
        places' (assoc places at (assoc (or pm {}) look (inc (long (get pm look 0)))))
        mlinks (:links model)
        mlinks' (cond-> mlinks
                  l1 (linked-to l1)
                  l2 (linked-to l2))]
    (assoc (dissoc h :then)
           :at at
           :look look
           :last (assoc (or last-m {}) at look)
           :model (assoc model :places places' :links mlinks')
           :path (conj (or path []) {:at at :look look :links links}))))

(defn- best-first
  "The hypotheses worth keeping. Two that say the same are one: at the same
  place of the same map. Maps still being drawn may differ.

  To drop some adds log (1 + dropped / kept) to the free energy. That is
  nothing once all that is dropped is less likely than what never happened in
  as many steps as there were: more than that can not be told from them. So few
  are kept where it is clear, and many where it is not. Only those kept take
  note of what they were shown."
  [hypotheses steps room]
  (let [n (count hypotheses)
        least (double (reduce (fn [^double mn h] (let [c (double (:cost h))] (if (< c mn) c mn))) Double/POSITIVE_INFINITY hypotheses))
        nothing (never steps)
        room-n (if room (long room) Long/MAX_VALUE)
        cut (+ least (- (Math/log nothing)) 15.0)
        [open0 cands]
        (loop [i 0 s 0.0 cs (transient [])]
          (if (= i n)
            [s (persistent! cs)]
            (let [h (nth hypotheses i)
                  c (double (:cost h))
                  dc (- c least)
                  s' (if (> dc 45.0) s (+ s (Math/exp (- dc))))]
              (recur (inc i) s' (if (<= c cut) (conj! cs h) cs)))))
        run-sorted
        (fn [sorted]
          (loop [xs (seq sorted) open (double open0) kept 0.0 seen {} out []]
            (if (or (nil? xs) (< open (* nothing kept)) (= room-n (count out)))
              [out open kept]
              (let [h (shown (first xs))
                    w (Math/exp (- least (double (:cost h))))
                    k [(:id h) (:turn h) (:at h)]
                    model (:model h)
                    prev (get seen k)]
                (if (and prev (some #(or (identical? model %) (= model %)) prev))
                  (recur (next xs) (- open w) kept seen out)
                  (recur (next xs) (- open w) (+ kept w) (assoc seen k (conj prev model)) (conj out h)))))))
        [out open kept] (run-sorted (sort-by :cost cands))]
    (if (and (< (count cands) n) (< (count out) room-n) (>= (double open) (* nothing (double kept))))
      (first (run-sorted (sort-by :cost hypotheses)))
      out)))

(def ^:private blank {:places {} :links {} :visits 0})

(defn- drawn-path
  "Fast single-path `drawn` avoiding `apply concat` and nested `update-in`."
  [model path]
  (let [n (count path)]
    (loop [i 0 places (:places model) mlinks (:links model)]
      (if (= i n)
        (assoc model :places places :links mlinks)
        (let [{:keys [at look links]} (nth path i)
              pm (get places at)
              places' (assoc places at (assoc (or pm {}) look (inc (long (get pm look 0)))))
              mlinks' (if (empty? links)
                        mlinks
                        (let [nl (count links)]
                          (loop [j 0 ml mlinks]
                            (if (= j nl) ml (recur (inc j) (linked-to ml (nth links j)))))))]
          (recur (inc i) places' mlinks'))))))

(defn- drawn
  "The model with what these paths showed."
  [model paths]
  (reduce drawn-path model paths))

(defn- redrawn
  "A guess once the `models` it goes by are others. What it showed is drawn on
  them again, with what ended before in this account first: it may have been at
  the same thing more than once."
  [models {:keys [ended] :as h}]
  (let [[_ all] (reduce (fn [[known out] {:keys [id path] :as visit}]
                          (let [frame (:frame (:model visit)) model (-> (known id (assoc blank :frame frame)) (update :frame #(or % frame)) (drawn [path]))]
                            [(assoc known id (update model :visits inc)) (conj out (assoc visit :model model))]))
                        [models []] (conj (or ended []) h))]
    (cond-> (peek all) ended (assoc :ended (pop all)))))

(defn- foretold
  "How much more surprising the places on the `path` were for a new thing in the
  `frame` than for the known one. The known one had shown them before. The new
  one was only like others that did, and more or less so with each place."
  [{:keys [models next looks]} {:keys [tells doubt]} id frame path]
  (let [all (inc (double (:n looks)))
        lmap (:looks looks)
        m-places (:places (get models id))
        doubt (double doubt)
        n (count path)]
    (loop [i 0 places {} sum 0.0]
      (if (= i n)
        sum
        (let [{:keys [at look]} (nth path i)]
          (if (contains? places at)
            (recur (inc i) places sum)
            (let [places' (assoc places at {look 1})]
              (if-let [names (get m-places at)]
                (let [u (/ (double (long (:n (get lmap look) 1))) all)
                      told (tells {:id next :model {:frame frame :places places}} at :shows)
                      new (if (empty? told)
                            u
                            (let [tot-t (double (reduce-kv (fn [^double s _ v] (+ s (double v))) 0.0 told))]
                              (+ (double (get told look 0.0)) (* (- 1.0 tot-t) u))))
                      n-tot (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 names))
                      known (/ (+ (double (long (get names look 0))) (* doubt u)) (+ n-tot doubt))]
                  (recur (inc i) places' (+ sum (- (cost new) (cost known)))))
                (recur (inc i) places' sum)))))))))

(defn- doubtful
  "How much what is usual counts against one time that something came of the
  same. `times` is how often something had come of it already, for each time
  that it was tried again, `other` how often another came then than ever before.

  It is such that another was to be expected as often as it did come. The
  longer it went on, the less likely it ends now, so what was tried for the
  k-th time tells as much as 1 in k."
  [times other]
  (nth (iterate (fn [doubt] (/ (+ 0.5 (double other)) (+ 0.5 (double (reduce (fn [sum k] (+ (double sum) (/ 1.0 (+ (double k) (double doubt))))) 0.0 times))))) 1.0) 8))

(defonce ^:private following-cache (atom []))

(defn- following
  "How likely each thing is to come now, by its id: how often it came after the
  one before, and, as far as that does not tell, after how many different ones
  it came (a hierarchical Dirichlet process, as in the COIN model of Heald,
  Lengyel and Wolpert 2021). So what came a hundred times after the same thing
  does not make it any less likely that something new comes after another.

  How much the order tells is counted, see `doubtful`.
  `:after` are visits known to come later, when one in between is sorted out."
  [{:keys [next past after]}]
  (let [ids (mapv :id past)
        hit (some (fn [e]
                    (when (and (= next (:next e)) (identical? after (:after e)) (= ids (:ids e)))
                      (:fn e)))
                  @following-cache)]
    (or hit
        (let [[follows times other] (reduce (fn [[follows times other] [a b]]
                                              (let [came (get follows a)]
                                                [(update-in follows [a b] (fnil inc 0)) (if came (conj times (double (reduce + (vals came)))) times)
                                                 (if (and came (not (get came b))) (inc (long other)) other)]))
                                            [{} [] 0] (concat (partition 2 1 (cons nil ids)) (partition 2 1 (map :id after))))
              doubt (doubtful times other)
              after-how-many (frequencies (mapcat keys (vals follows))) all (inc (double (reduce + 0 (vals after-how-many))))
              came (get follows (peek ids)) n (double (reduce + 0 (vals came)))
              f (fn [id]
                  (let [met (/ (double (if (= id next) 1 (get after-how-many id 1))) all)]
                    (/ (+ (double (get came id 0)) (* (double doubt) met)) (+ n (double doubt)))))]
          (swap! following-cache (fn [v] (let [v (conj v {:next next :after after :ids ids :fn f})] (if (> (count v) 8) (subvec v 1) v))))
          f))))

(defn- between
  "How the map of one is turned against that of another: which action there does
  what this one does here."
  [turn other]
  (into {} (map (fn [[action here]] [here (get other action)])) turn))

(defn- counted
  "What came of each of the `pairs` [from to]: {from {to times}}, and how much
  what is usual counts against one time, see `doubtful`."
  [pairs]
  (let [[came times other] (reduce (fn [[came times other] [a b]]
                                     (let [before (get came a)]
                                       [(update-in came [a b] (fnil inc 0)) (if before (conj times (reduce + (vals before))) times)
                                        (if (and before (not (get before b))) (inc (long other)) other)]))
                                   [{} [] 0] pairs)]
    {:came came :doubt (doubtful times other)}))

(defn- way
  "The way that leaves a visit with `action`: [thing place action], as the map
  of the thing has it. An action that moves nothing is itself on any map, and
  no action is none."
  [{:keys [id turn path]} action]
  [id (:at (peek path)) (get turn action action)])

(defonce ^:private links-cache (atom []))

(defn- last-visit-sig [v]
  (when v [(:id v) (:came v) (:turn v) (:at (first (:path v)))]))

(defn- links
  "Where ways out of one thing led in another, and where things were entered.
  An action that leads into something, and out of it, is no other than one that
  leads to the next place, only that the place is on another map."
  [{:keys [past after]}]
  (let [np (count past)
        p-init (when (pos? np) (pop past))
        l-sig (when (pos? np) (last-visit-sig (peek past)))
        hit (some (fn [e]
                    (when (and (identical? after (:after e))
                               (or (identical? past (:past e))
                                   (and (= np (:np e))
                                        (or (zero? np)
                                            (and (= l-sig (:l-sig e))
                                                 (or (identical? p-init (:p-init e)) (= p-init (:p-init e))))))))
                      (:res e)))
                  @links-cache)]
    (or hit
        (let [into-it (fn [{:keys [id path]}] [id (:at (first path))])
              ways (fn [visits] (map (fn [[a b]] [(way a (:came b)) (conj (into-it b) (between (:turn a) (:turn b)))]) (partition 2 1 visits)))
              res {:ways (counted (concat (ways past) (ways after))) :entered (counted (map into-it (concat past after)))}]
          (swap! links-cache (fn [v] (let [v (conj v {:past past :after after :np np :p-init p-init :l-sig l-sig :res res})] (if (> (count v) 8) (subvec v 1) v))))
          res))))

(defn- share
  "How likely `b` comes of `a`, as far as counted, else as `usual`."
  [{:keys [came doubt]} a b usual]
  (let [came (get came a)] (/ (+ (double (get came b 0)) (* (double doubt) (double usual))) (+ (double (reduce + 0 (vals came))) (double doubt)))))

;; Frames are linked place by place: an action at a place of one leads to a
;; place of the other. Nothing is asked of their coordinates, which may have
;; any number of dimensions each. The agent is in one of the frames, so the
;; links lead from it to all it ever came by.

(defn- linked
  "The links with those of the way from visit `a` to `b`, and the one back: what
  undoes the move that led there."
  [{:keys [models moves]} links a b]
  (let [fa (get-in models [(:id a) :frame])
        fb (get-in models [(:id b) :frame])]
    (if (and fa fb (not= fa fb))
      (let [from [fa (:at (peek (:path a)))]
            to [fb (:at (first (:path b)))]
            there (get (:turn a) (:came b))
            here (get (:turn b) (:came b))
            undone ((undone-for-moves moves) here)
            add (fn [links from action to turned] (if action (update-in links [(conj from action) (first to) [(second to) turned]] (fnil inc 0)) links))]
        (-> links (add from there to (between (:turn a) (:turn b))) (add to undone from (between (:turn b) (:turn a)))))
      links)))

(defn- arrives
  "Where a way that leaves a visit with `action` ends, as [turn place], if it
  leads to the thing `other`. In the same frame the coordinates tell: the turn
  stays, and the place is the next one. Another frame is entered where a link
  leads. nil if nothing tells."
  [{:keys [models moves]} links {:keys [id turn path]} action other]
  (let [frame (get-in models [id :frame]) to (get-in models [other :frame]) at (:at (peek path)) there (get turn action) move (moves there)]
    (cond (or (nil? frame) (nil? to)) nil
          (= frame to) (when move [turn (add-pos at move)])
          :else (when-let [ends (get-in links [[frame at there] to])]
                  (let [[place turned] (key (apply max-key val ends))] [(update-vals turn turned) place])))))

(defonce ^:private consistent-cache (atom []))

(defn- frame-map [models]
  (reduce-kv (fn [m id v] (assoc m id (:frame v))) {} models))

(defn- consistent-step [state fits other links a b]
  (if (nil? (:came b))
    [fits other links]
    (let [arr (arrives state links a (:came b) (:id b))
          ok? (or (nil? arr) (= arr [(:turn b) (:at (first (:path b)))]))]
      [(if ok? (inc (double fits)) (double fits))
       (if ok? (double other) (inc (double other)))
       (linked state links a b)])))

(defn- consistent
  "The `:links` between frames by all ways so far, and how likely a way ends
  where they or the coordinates say, `:fits`. One that nothing was known of
  does not contradict them."
  [{:keys [models moves past after] :as state}]
  (let [np (count past)]
    (if (and (<= np 1) (empty? after))
      {:links {} :fits 0.5}
      (let [p-init (when (pos? np) (pop past))
        l-sig (when (pos? np) (last-visit-sig (peek past)))
        fmap (delay (frame-map models))
        same-fm? (fn [e] (or (identical? models (:models e)) (= (:fmap e) @fmap)))
        hit (some (fn [e]
                    (when (and (identical? moves (:moves e))
                               (identical? after (:after e))
                               (or (identical? past (:past e))
                                   (and (= np (:np e))
                                        (or (zero? np)
                                            (and (= l-sig (:l-sig e))
                                                 (or (identical? p-init (:p-init e)) (= p-init (:p-init e)))))))
                               (same-fm? e))
                      e))
                  @consistent-cache)]
    (if hit
      (:res hit)
      (let [prefix (when (> np 1)
                     (some (fn [e]
                             (when (and (identical? moves (:moves e))
                                        (identical? after (:after e))
                                        (= (dec np) (:np e))
                                        (or (identical? p-init (:past e)) (= p-init (:past e)))
                                        (let [fm (:fmap e)]
                                          (reduce-kv (fn [_ id f] (if (= f (get-in models [id :frame])) true (reduced false))) true fm)))
                               e))
                           @consistent-cache))
            [fits other links]
            (if prefix
              (consistent-step state (:fits prefix) (:other prefix) (:links prefix) (nth past (- np 2)) (nth past (dec np)))
              (let [[f o l] (if (seq after)
                              (loop [xs (seq after) f 0.5 o 0.5 l {}]
                                (let [nx (next xs)]
                                  (if-not nx
                                    [f o l]
                                    (let [[f' o' l'] (consistent-step state f o l (first xs) (first nx))]
                                      (recur nx f' o' l')))))
                              [0.5 0.5 {}])]
                (if (> np 1)
                  (loop [i 1 f (double f) o (double o) l l]
                    (if (= i np)
                      [f o l]
                      (let [[f' o' l'] (consistent-step state f o l (nth past (dec i)) (nth past i))]
                        (recur (inc i) (double f') (double o') l'))))
                  [f o l])))
            res {:links links :fits (/ (double fits) (+ (double fits) (double other)))}
            entry {:moves moves :past past :after after :np np :p-init p-init :l-sig l-sig
                   :models models :fmap @fmap :fits fits :other other :links links :res res}]
        (swap! consistent-cache (fn [v] (let [v (conj v entry)] (if (> (count v) 8) (subvec v 1) v))))
        res))))))

(defn- begun
  "The hypotheses at the first look at something. `action` led there."
  [{:keys [models next moves turns turned past after] :as state} read action & [cost-cap]]
  (if (and (empty? models) (empty? past) (empty? after))
    (let [[c0 l0] (read nil nil nil nil)]
      [{:id next :turn (first turns) :model blank :came action :cost (double c0)
        :then [(vec (repeat (count (val (first moves))) 0.0)) l0 nil]}])
    (let [likely (following state) n (count (val (first moves))) all (double (reduce + 0 (vals turned)))
        {:keys [ways entered]} (links state) from (peek past) out (when from (way from action))
        {:keys [fits links]} (consistent state)
        fits (double fits)
        one-minus-fits (- 1.0 fits)
        out-came (when from (get-in ways [:came out]))
        turn-betweens (when (and from out-came)
                        (let [ft (:turn from)]
                          (reduce (fn [m t] (assoc m t (between ft t))) {} turns)))
        ways-doubt (double (:doubt ways))
        out-n (if out-came (double (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 out-came)) 0.0)
        out-denom (+ out-n ways-doubt)
        prior (fn ^double [id at turn ^double usual]
                (- (Math/log (if from
                               (if out-came
                                 (/ (+ (double (get out-came [id at (get turn-betweens turn)] 0)) (* ways-doubt usual)) out-denom)
                                 usual)
                               usual))))
        [c0 l0] (read nil nil nil nil)
        t0 (first turns)
        fresh {:id next :turn t0 :model blank :came action :cost (+ (prior next nil t0 (double (likely next))) (double c0))
               :then [(vec (repeat n 0.0)) l0 nil]}
        nturns (double (count turns))
        turn-shares (mapv (fn [t]
                            (let [ts (/ (+ (double (get turned t 0)) (/ 1.0 nturns)) (inc all))]
                              [t ts (- (Math/log ts))]))
                          turns)
        n-ts (count turn-shares)
        min-tc (double (reduce (fn [^double mn e] (min mn (double (nth e 2)))) Double/POSITIVE_INFINITY turn-shares))
        cap (when cost-cap (double cost-cap))
        out-v (volatile! (transient [fresh]))]
    (reduce-kv
      (fn [_ id model]
        (let [there (double (likely id))
              places (:places model)
              inv-size (/ 1.0 (double (count places)))
              target (when (and from action) (arrives state links from action id))
              simple-prior? (and (nil? out-came) (nil? target))]
          (reduce-kv
            (fn [_ at names]
              (let [[c look] (read names nil nil nil)
                    cd (double c)]
                (when (or (nil? cap) (< cd (double cap)))
                  (let [here (* there (double (share entered id at inv-size)))]
                    (if simple-prior?
                      (let [base-c (+ cd (- (Math/log here)))]
                        (when (or (nil? cap) (< (+ base-c min-tc) (double cap)))
                          (loop [i 0]
                            (when (< i n-ts)
                              (let [ts-e (nth turn-shares i)
                                    tot (+ base-c (double (nth ts-e 2)))]
                                (when (or (nil? cap) (< tot (double cap)))
                                  (vswap! out-v conj! {:id id :turn (nth ts-e 0) :model model :came action :then [at look nil]
                                                       :cost tot})))
                              (recur (inc i))))))
                      (loop [i 0]
                        (when (< i n-ts)
                          (let [ts-e (nth turn-shares i)
                                turn (nth ts-e 0)
                                tshare (double (nth ts-e 1))
                                u0 (* here tshare)
                                usual (cond (nil? target) u0
                                            (= target [turn at]) (+ (* fits there) (* one-minus-fits u0))
                                            :else (* one-minus-fits u0))
                                tot (+ cd (prior id at turn usual))]
                            (when (or (nil? cap) (< tot (double cap)))
                              (vswap! out-v conj! {:id id :turn turn :model model :came action :then [at look nil]
                                                   :cost tot})))
                          (recur (inc i)))))))))
            nil places)))
      nil models)
    (persistent! @out-v))))

(defn- left
  "Remembers what the agent was at."
  [{:keys [hypotheses next frames learn?] :as state :or {learn? true}}]
  (if-let [{:keys [id turn model path came]} (first hypotheses)]
    (cond-> (-> state (cond-> learn? (assoc-in [:models id] (-> model (update :visits inc) (update :frame #(or % frames)))) (and learn? (nil? (:frame model))) (update :frames inc)) (assoc :hypotheses []) (update :past conj {:id id :turn turn :came came :known? (not= id next) :path path}))
      (and learn? (= id next)) (update :next inc)
      (and learn? (not= id next)) (update-in [:turned turn] (fnil inc 0)))
    state))

(defn- known-by
  "The state once a hypothesis is all there is: what it says has ended is
  remembered, and what the agent is at now as well."
  [state h]
  (reduce (fn [state h] (left (assoc state :hypotheses [h]))) state (conj (:ended h []) (dissoc h :ended))))

(defn- elsewhere
  "What may be if the agent is somewhere else all of a sudden, which costs
  `price`: at something it knows, or at something new."
  [state read h price action & [best-here]]
  (let [ended (when h (conj (:ended h []) (dissoc h :ended)))
        price (+ (double price) (double (:cost h 0.0)))
        cap (when best-here (- (+ (double best-here) (- (Math/log (never (:steps state)))) 25.0) price))]
    (mapv #(cond-> (assoc % :cost (+ price (double (:cost %)))) h (assoc :ended ended)) (begun (if h (known-by state h) state) read action cap))))

(defonce ^:private leaving-cache (atom []))

(defn- stayed-at [{:keys [places links]} at a]
  (if (empty? links)
    0
    (if-let [at-looks (get places at)]
      (reduce-kv (fn [^long s look _]
                   (if-let [ends (get links [at look a])]
                     (reduce-kv (fn [^long s2 _ v] (+ s2 (long v))) s ends)
                     s))
                 0 at-looks)
      0)))

(defn- leaving
  "How likely each way leads to something else: as often as it did so far, and
  as far as that does not tell, as often as any step did. How much one time
  tells is counted: whether ways that led out once did so again. Stairs do,
  where something was put in place of another it does not. A visit that began
  without an action says nothing about ways."
  [{:keys [models steps past after] :as state}]
  (let [hit (some (fn [e]
                    (when (and (identical? models (:models e))
                               (identical? past (:past e))
                               (identical? after (:after e)))
                      e))
                  @leaving-cache)
        [base-departed out doubt]
        (if hit
          (:val hit)
          (let [base-departed (long (count (filter :came (concat past after))))
                out (reduce-kv (fn [m way to] (assoc m way (reduce-kv (fn [^long s _ v] (+ s (long v))) 0 to)))
                               {} (get-in (links state) [:ways :came]))
                [same other] (reduce-kv (fn [[same other] [id at a] n]
                                          [(+ (long same) (dec (long n))) (+ (long other) (long (stayed-at (models id) at a)))])
                                        [0 0] out)
                doubt (/ (+ 0.5 (double other)) (+ 0.5 (double same)))
                v [base-departed out doubt]]
            (swap! leaving-cache (fn [c] (let [c (conj c {:models models :past past :after after :val v})] (if (> (count c) 4) (subvec c 1) c))))
            v))
        base-departed (long base-departed)
        doubt (double doubt)
        denom (+ 1.0 (double steps))
        best-ended (:ended (first (:hypotheses state)))
        ever-no-came (/ (+ 0.5 (double base-departed)) denom)
        ever-came (/ (+ 0.5 (double (inc base-departed))) denom)]
    (fn [{:keys [id turn at model came ended]} action]
      (let [ever (if (and came (seq ended) (not= ended best-ended)) ever-came ever-no-came)
            a (get turn action action)
            gone (double (get out [id at a] 0))]
        (/ (+ gone (* doubt ever)) (+ gone doubt (double (stayed-at model at a))))))))

(defn- agreed
  "What all hypotheses take for ended is over, and is remembered. They have to
  agree on when it ended, too, or their stories would no longer fit what
  happened."
  [{:keys [hypotheses] :as state}]
  (let [over (fn [h] (when-let [e (first (:ended h))] [(:id e) (:turn e) (:at e) (count (:path e))])) end (over (first hypotheses))]
    (if (and end (every? #(= end (over %)) hypotheses))
      (recur (assoc (left (assoc state :hypotheses [(first (:ended (first hypotheses)))]))
                    :hypotheses (mapv #(let [more (subvec (:ended %) 1)] (if (seq more) (assoc % :ended more) (dissoc % :ended))) hypotheses)))
      state)))

(defn- another-build
  "Constructs the new-thing hypothesis for `mh` once `looks-new?` or `goes-new?` is already confirmed,
  reusing lazily computed `[like-id like-model ft]` in `like-box`."
  [{:keys [moves next] :as state} [often worth slip {:keys [holds tells frame-blocks-at] :as sure}] read ^double price
   {[at _ signal :as then] :then from :at was :look :as h}
   like-box ^double known-cost stayed? meant? ahead]
  (let [[like-id like-model ^double ft]
        (or @like-box
            (let [ended (:ended h)
                  lid (if (empty? ended) next (reduce max next (map (comp inc :id) ended)))
                  frame (:frame (:model h))
                  lm (drawn-path (assoc blank :frame frame) (:path h))
                  f (double (foretold state sure (:id h) frame (:path h)))
                  v [lid lm f]]
              (vreset! like-box v)
              v))
        action (when stayed? signal)
        like (assoc h :id like-id :model like-model)
        [c look] (read-there read sure like at action)
        c (if meant?
            (let [slip (double slip)
                  often (double often)
                  worth (double worth)
                  holds (double holds)
                  links (:links like-model)
                  has-links? (boolean (seq links))
                  at-looks (when has-links? (get (:places like-model) from))
                  single? (and at-looks (== 1 (count at-looks)) (= was (key (first at-looks))))
                  tells-b (when (and (:frame like-model) (get frame-blocks-at (:frame like-model))) tells)
                  p (wall-fast often worth holds tells-b like links has-links? from at-looks single? was signal ahead nil)
                  sp (if stayed?
                       (let [others ((or (:others-map sure) (others-for-moves moves)) signal)
                             no (count others)
                             each (/ slip (double (inc no)))
                             ss (loop [i 0 s 1.0]
                                  (if (= i no)
                                    s
                                    (let [o (nth others i)
                                          m (moves o)]
                                      (recur (inc i)
                                             (+ s (wall-fast often worth holds tells-b like links has-links? from at-looks single? was o (when m (add-pos from m)) nil))))))]
                         (+ (* (- 1.0 slip) p) (* each ss)))
                       (* (- 1.0 slip) (- 1.0 p)))]
              (+ (double c) (- (Math/log sp))))
            (double c))]
    (assoc like :cost (+ (double (:cost h)) (- c known-cost) price ft)
           :then (assoc then 1 look))))

(defn- moved-into!
  "Fast fused `moved` + `another` emitting directly into transient `out` with `stays` already folded in."
  [out {:keys [moves models] :as state} [often worth slip {:keys [holds tells single-id frame-blocks-at frame-shows-at] :as sure} :as habits]
   read ^double min-read-c ^double drop-gap ^doubles best-c
   price ^longs ebef-buf {:keys [id turn at look cost model last path] :as h} action ^double stays]
  (let [base-cost (+ (double cost) stays)
        in-models? (contains? models id)]
    (if (and (not in-models?) (> (+ base-cost min-read-c) (+ (aget best-c 0) drop-gap)))
      out
      (let [a (get turn action)
            act (or a action)
            places (:places model)
            frame (:frame model)
            has-tells? (boolean (and frame (not= id (get single-id frame))))
            tells-s (when (and has-tells? (get frame-shows-at frame)) tells)
            tells-b (when (and has-tells? (get frame-blocks-at frame)) tells)
            like-box (when in-models? (volatile! nil))]
        (if (nil? a)
          (let [[hc hl] (read-there read tells-s h at act true)
                hcd (double hc)
                tot (+ base-cost hcd)
                _ (when (< tot (aget best-c 0)) (aset best-c 0 tot))
                mh (assoc h :cost tot :then [at hl act])
                out (conj! out mh)]
            (if (and in-models? (nil? (when last (get last at))) (when-let [nm (get places at)] (not (get nm hl))))
              (let [ah (another-build state habits read (double (price id)) mh like-box hcd true false nil)
                    ac (double (:cost ah))]
                (when (< ac (aget best-c 0)) (aset best-c 0 ac))
                (conj! out ah))
              out))
          (let [often (double often)
                worth (double worth)
                holds (double holds)
                slip (double slip)
                one-minus-slip (- 1.0 slip)
                links (:links model)
                has-links? (boolean (seq links))
                at-looks (when has-links? (get places at))
                single? (and at-looks (== 1 (count at-looks)) (= look (key (first at-looks))))
                others ((or (:others-map sure) (others-for-moves moves)) a)
                n-other (count others)
                each (/ slip (double (inc n-other)))
                neg-log-each (- (Math/log each))
                to-a (add-pos at (moves a))
                ba (wall-fast often worth holds tells-b h links has-links? at at-looks single? look a to-a ebef-buf)
                eb (aget ebef-buf 0)
                ef (aget ebef-buf 1)
                [ca la] (read-there read tells-s h to-a nil true)
                step-a-c (- (Math/log (* one-minus-slip (- 1.0 ba))))
                tot-a (+ base-cost step-a-c (double ca))
                _ (when (< tot-a (aget best-c 0)) (aset best-c 0 tot-a))
                mh-a (assoc h :cost tot-a :then [to-a la act])
                out (conj! out mh-a)
                out (if in-models?
                      (let [looks-new? (and (nil? (when last (get last to-a))) (when-let [nm (get places to-a)] (not (get nm la))))
                            goes-new? (and (not looks-new?) (zero? ef) (pos? eb)
                                           (not-any? (fn [step] (some (fn [[[p _ s] _]] (and (= p at) (= s act))) (:links step))) path))]
                        (if (or looks-new? goes-new?)
                          (let [ah (another-build state habits read (double (price id)) mh-a like-box (+ (double ca) step-a-c) false true to-a)
                                ac (double (:cost ah))]
                            (when (< ac (aget best-c 0)) (aset best-c 0 ac))
                            (conj! out ah))
                          out))
                      out)
                slip-min (+ base-cost neg-log-each min-read-c)
                [stay-sum out]
                (loop [i 0 s 1.0 out out]
                  (if (= i n-other)
                    [s out]
                    (let [o (nth others i)
                          to (add-pos at (moves o))
                          bo (wall-fast often worth holds tells-b h links has-links? at at-looks single? look o to nil)
                          skip-o? (and (> slip-min (+ (aget best-c 0) drop-gap))
                                       (or (not in-models?)
                                           (some? (when last (get last to)))
                                           (nil? (get places to))))]
                      (if skip-o?
                        (recur (inc i) (+ s bo) out)
                        (let [[co lo] (read-there read tells-s h to nil true)
                              tot-o (+ base-cost (- (Math/log (* each (- 1.0 bo)))) (double co))
                              _ (when (< tot-o (aget best-c 0)) (aset best-c 0 tot-o))
                              mh-o (assoc h :cost tot-o :then [to lo act])
                              out (conj! out mh-o)
                              out (if (and in-models?
                                           (nil? (when last (get last to)))
                                           (when-let [nm (get places to)] (not (get nm lo))))
                                    (let [ah (another-build state habits read (double (price id)) mh-o like-box (double co) false false to-a)
                                          ac (double (:cost ah))]
                                      (when (< ac (aget best-c 0)) (aset best-c 0 ac))
                                      (conj! out ah))
                                    out)]
                          (recur (inc i) (+ s bo) out))))))
                step-stay-c (- (Math/log (+ (* one-minus-slip ba) (* each (double stay-sum)))))
                skip-stay? (and (> (+ base-cost step-stay-c min-read-c) (+ (aget best-c 0) drop-gap))
                                (not in-models?))]
            (if skip-stay?
              out
              (let [[hc hl] (read-there read tells-s h at act true)
                    hcd (double hc)
                    tot-s (+ base-cost step-stay-c hcd)
                    _ (when (< tot-s (aget best-c 0)) (aset best-c 0 tot-s))
                    mh-stay (assoc h :cost tot-s :then [at hl act])
                    out (conj! out mh-stay)]
                (if in-models?
                  (let [looks-new? (and (nil? (when last (get last at))) (when-let [nm (get places at)] (not (get nm hl))))
                        goes-new? (and (not looks-new?) (zero? eb) (pos? ef)
                                       (not-any? (fn [step] (some (fn [[[p _ s] _]] (and (= p at) (= s act))) (:links step))) path))]
                    (if (or looks-new? goes-new?)
                      (let [ah (another-build state habits read (double (price id)) mh-stay like-box (+ hcd step-stay-c) true true to-a)
                            ac (double (:cost ah))]
                        (when (< ac (aget best-c 0)) (aset best-c 0 ac))
                        (conj! out ah))
                      out))
                  out)))))))))

(defn- follow
  "One step of the hypotheses. The action moved the agent, or it is somewhere
  else now. Without an action only the latter can be."
  [{:keys [hypotheses] :as state} action sensed]
  (let [likely ((:likely state #(likelihoods state %)) sensed)
        habits (habits state)
        read (make-reader state (peek habits) likely)
        min-read-c (double (read))
        drop-gap (max 45.0 (+ (- (Math/log (never (:steps state)))) 20.0))
        best (first hypotheses)
        leaves (leaving (if (seq (:ended best)) (update state :past into (:ended best)) state))
        likely-next (following state)
        new (double (likely-next (:next state)))
        price (memoize (fn [id] (- (cost new) (cost (likely-next id)))))
        best-c (double-array 1 Double/POSITIVE_INFINITY)
        here (when action
               (let [ebef-buf (long-array 2)
                     nh (count hypotheses)]
                 (loop [i 0 out (transient [])]
                   (if (= i nh)
                     (persistent! out)
                     (let [h (nth hypotheses i)
                           stays (cost (- 1.0 (double (leaves h action))))]
                       (recur (inc i) (moved-into! out state habits read min-read-c drop-gap best-c price ebef-buf h action stays)))))))
        best-here (when (seq here) (aget best-c 0))
        there (elsewhere state read best (if (seq here) (cost (leaves best action)) 0.0) action best-here)
        hs (best-first (if (seq here) (into here there) there) (:steps state) (when (seq here) (:room config)))
        least (double (:cost (first hs)))]
    (agreed (assoc state :steps (inc (long (:steps state))) :hypotheses (mapv #(update % :cost - least) hs) :surprise (+ least (double (:surprise state 0.0)))))))

;; ------------------------------------------------------------------ learning

(defn- trail
  "At which place of which model the agent was at each step, as far as is known
  by now. What came later tells about it as well."
  [{:keys [past hypotheses]}]
  (into [] (mapcat (fn [{:keys [id path]}] (map (fn [{:keys [at]}] [id at]) path))) (cond-> past (seq hypotheses) (-> (into (:ended (first hypotheses))) (conj (first hypotheses))))))

(defn- went [state steps] (reduce (fn [state [action sensed]] (follow state action sensed)) state steps))

(defn- replayed
  "All that happened gone through again, had the actions moved like this from
  the start. `:surprise` is how surprising that would have been."
  [state moves]
  (went (assoc state :moves moves :turns (turns-of moves) :turned {} :models {} :next 0 :frames 0 :hypotheses [] :past [] :steps 0 :surprise 0.0) (:log state)))

(defn- without
  "The models as if a visit had not been."
  [{:keys [models] :as state} {:keys [id turn known? path]}]
  (let [less (fn [m k] (let [n (dec (long (get m k)))] (if (zero? n) (dissoc m k) (assoc m k n))))
        fewer (fn [m k v] (let [left (less (get m k) v)] (if (empty? left) (dissoc m k) (assoc m k left))))
        model (reduce (fn [model {:keys [at look links]}] (-> model (update :places fewer at look) (update :links #(reduce (fn [m [from to]] (fewer m from to)) % links))))
                      (update (models id) :visits dec) path)]
    (cond-> (if (zero? (long (:visits model))) (update state :models dissoc id) (assoc-in state [:models id] model))
      known? (update-in [:turned turn] dec))))

(defn- apart
  "Places no visit leads between are not on one map. If the visits to a thing
  fall into groups that share no place, each group was to a thing of its own.
  `:past` and `:after` hold all visits. The one that is still `:open?` is not
  part of the model yet."
  [{:keys [models next past after] :as state} id]
  (let [groups (reduce (fn [groups visit]
                         (let [places (into #{} (map :at) (:path visit)) touches? #(some places %)]
                           (conj (filterv (complement touches?) groups) (reduce into places (filter touches? groups)))))
                       [] (filter #(and (= id (:id %)) (not (:open? %))) (concat past after)))]
    (if (< (count groups) 2)
      state
      (let [more (dec (count groups)) ids (into [id] (range next (+ (long next) more))) named (map vector ids groups)
            rename (fn [visit] (if (= id (:id visit)) (assoc visit :id (or (some (fn [[id places]] (when (some places (map :at (:path visit))) id)) named) id)) visit))
            past (mapv rename past) after (map rename after) frames (cons (get-in models [id :frame]) (iterate inc (:frames state)))]
        (assoc state :past past :after after :next (+ (long next) more) :frames (+ (long (:frames state)) more)
               :models (into (dissoc models id) (map (fn [id frame] (let [mine (filter #(and (= id (:id %)) (not (:open? %))) (concat past after))] [id (drawn (assoc blank :frame frame :visits (count mine)) (map :path mine))])) ids frames)))))))

(defn- held-out
  "The state had a visit not been. What it is now known by, or as two things if
  only this visit connected them, holds for all guesses as well."
  [{:keys [models next] :as state} {:keys [id] :as visit}]
  (let [less (without state visit) now (if (contains? (:models less) id) (apart less id) less) more (- (long (:next now)) (long next))
        named (fn [{:keys [path] :as h}]
                (let [was (:id h)]
                  (assoc h :id (cond (not (contains? models was)) (if (<= (long next) (long was)) (+ (long was) more) was)
                                     (= id was) (or (some (fn [i] (when (some #(contains? (get-in now [:models i :places]) (:at %)) path) i)) (cons id (range next (:next now)))) id)
                                     :else was))))]
    (assoc now :hypotheses (mapv #(redrawn (:models now) (cond-> (named %) (:ended %) (update :ended (partial mapv named)))) (:hypotheses now)))))

(defn- laid-on
  "A visit, or a hypothesis, as it is on another map: `by` tells which action
  there does what one does here, and `shift` where the middle of it is there."
  [{:keys [moves]} by shift {:keys [turn path at last] :as visit}]
  (let [axes (for [i (range (count shift))] (first (filter #(= (assoc (vec (repeat (count shift) 0.0)) i 1.0) (moves %)) (keys moves))))
        there (fn [at] (reduce (fn [to [x a]] (mapv #(+ (double %1) (* (double x) (double %2))) to (moves (by a)))) shift (map vector at axes)))
        does #(get by % %)]
    (cond-> (assoc visit :turn (update-vals turn does)
                   :path (mapv (fn [step] (-> step (update :at there) (update :links (partial mapv (fn [[[at look signal] [to shows]]] [[(there at) look (does signal)] [(there to) shows]])))))
                               path))
      at (update :at there)
      last (update :last update-keys there))))

(defn- known-after-all
  "Something was new when it was left. Now that all it showed is there, it may
  still have been one of the things known before, turned and moved, though the
  guess was given up when only little of it was seen. If that is less
  surprising than that there is one more thing, it was (Bayesian model
  reduction, Friston, Parr and Zeidman 2018)."
  [{:keys [moves turns turned past] :as state} id]
  (let [mine (filter #(= id (:id %)) past) rest (-> state (update :models dissoc id) (assoc :next id :past (into [] (take-while #(not= id (:id %))) past)))
        path (into [] (mapcat :path) mine) sure (peek (habits rest)) likely (following rest) shows #(key (apply max-key val %))
        all (reduce + 1.0 (vals turned))
        fits (for [[known {:keys [frame places]}] (:models rest)
                   :let [at-look (reduce-kv (fn [m at names] (update m (shows names) conj at)) {} places)]
                   by turns
                   :let [zero (vec (repeat (count (val (first moves))) 0.0)) turned-path (:path (laid-on state by zero {:path path :turn {}}))
                         shifts (frequencies (for [[at look] (distinct (map (juxt :at :look) turned-path)) to (at-look look)] (mapv - to at)))]
                   :when (seq shifts)
                   :let [shift (key (apply max-key val shifts))]]
               [(- (+ (double (foretold rest sure known frame (map #(update % :at (partial mapv + shift)) turned-path))) (double (cost (likely id))))
                   (double (cost (/ (* (double (likely known)) (+ (double (get turned (update-vals (:turn (first mine)) #(get by % %)) 0)) (/ 1.0 (count turns)))) (* all (count places))))))
                known by shift])
        [saved known by shift] (when (seq fits) (apply max-key first fits))]
    (if-not (and saved (pos? (double saved)))
      state
      (let [there #(assoc (laid-on state by shift %) :id known) mine? #(= id (:id %))
            past (mapv #(if (mine? %) (assoc (there %) :known? true) %) past)
            models (assoc (:models rest) known (drawn (update (get-in rest [:models known]) :visits + (count mine)) (map :path (filter #(= known (:id %)) (map there mine)))))
            again #(if (mine? %) (there %) %)]
        (assoc state :past past :models models :turned (reduce (fn [m v] (update m (:turn (there v)) (fnil inc 0))) turned (remove :known? mine))
               :hypotheses (mapv #(redrawn models (cond-> (again %) (:ended %) (update :ended (partial mapv again)))) (:hypotheses state)))))))

(defn- in-one-frame
  "Things may have come by frames of their own although they are laid out alike,
  as when little was seen of them at first. Then what one shows tells nothing of
  the other, and no coordinates hold between them. A frame with all that is
  drawn in it is laid on another one, turned and moved, if that makes what the
  things show less surprising, with the turn and the place paid for."
  [{:keys [models moves turns turned looks past after] :as state}]
  (let [shows #(key (apply max-key val %)) by-frame (group-by (comp :frame val) models) all (inc (double (:n looks)))
        usual (fn [look] (/ (double (get-in looks [:looks look :n] 1)) all)) {:keys [tells]} (peek (habits state)) zero (vec (repeat (count (val (first moves))) 0.0))
        saved (fn [frame path] (peek (reduce (fn [[places sum] {:keys [at look]}]
                                               (let [told (:shows (tells {:id :none :model {:frame frame :places places}} at)) u (double (usual look))
                                                     new (+ (double (get told look 0.0)) (* (- 1.0 (double (reduce + 0.0 (vals told)))) u))]
                                                 [(assoc places at {look 1}) (+ (double sum) (Math/log (/ new u)))]))
                                             [{} 0.0] path)))
        fits (for [[from things] by-frame [to others] by-frame :when (and from to (< (long to) (long from)))
                   :let [there (reduce (fn [m [at names]] (update m (shows names) (fnil conj #{}) at)) {} (mapcat (comp :places val) others)) size (count (into #{} (mapcat (comp keys :places val)) others))
                         paths (map (fn [[_ {:keys [places]}]] (mapv (fn [[at names]] {:at at :look (shows names) :links []}) (sort-by key places))) things)]
                   by turns
                   :let [laid (map #(:path (laid-on state by zero {:path % :turn {}})) paths)
                         shifts (frequencies (for [path laid {:keys [at look]} path to (there look)] (mapv - to at)))]
                   :when (seq shifts)
                   :let [shift (key (apply max-key val shifts))]]
               [(- (double (reduce + (map (fn [path] (saved to (map #(update % :at (partial mapv + shift)) path))) laid))) (Math/log (* (count turns) (double size)))) from to by shift])
        [gain from to by shift] (when (seq fits) (apply max-key first fits))]
    (if-not (and gain (pos? (double gain)))
      state
      (let [ids (into #{} (map key) (by-frame from)) there #(if (ids (:id %)) (laid-on state by shift %) %) all-visits (concat past after)
            now (reduce (fn [m id] (assoc m id (drawn (assoc blank :frame to :visits (get-in models [id :visits])) (map :path (map there (filter #(and (= id (:id %)) (not (:open? %))) all-visits)))))) models ids)]
        (recur (cond-> (assoc state :models now :past (mapv there past)
                              :turned (reduce (fn [m v] (-> m (update (:turn v) dec) (update (:turn (there v)) (fnil inc 0)))) turned (filter #(and (ids (:id %)) (:known? %)) past))
                              :hypotheses (mapv #(redrawn now (cond-> (there %) (:ended %) (update :ended (partial mapv there)))) (:hypotheses state)))
                 after (assoc :after (map there after))))))))

(defn- sorted-out
  "Goes through the visits once more, each as if it had not been, with all that
  is known from the others. What was taken for two things may be one, or the
  other way round. As long as that makes all of it less surprising.

  Where an action led to the next visit, it may as well have been a step at the
  same thing. So the guesses go on there, and the next one is held out too."
  [{:keys [log] :as state}]
  (let [all (count log)
        ended (fn [state] (if-let [h (first (:hypotheses state))] (assoc (known-by state h) :hypotheses []) state))
        ;; what is held out is not part of any model
        hold (fn [{[visit & more] :after :as state}]
               (if (or (nil? visit) (:open? visit)) state (held-out (assoc state :after (cons (assoc visit :open? true) more)) visit)))
        once (fn [state]
               (loop [state (hold (assoc state :surprise 0.0 :hypotheses [] :past [] :after (:past state))) from 0]
                 (let [[visit & more] (:after state) size (count (:path visit)) to (+ from size)
                       state (cond-> state (nil? (:came visit)) ended)
                       state (went (assoc (hold (assoc state :after more)) :steps (- all size)) (subvec log from to))]
                   (if (seq more) (recur state to) (dissoc state :after)))))
        ;; the last visit still goes on
        whole (fn [state] (let [h (first (:hypotheses state))] (-> (reduce (fn [state h] (left (assoc state :hypotheses [h]))) state (:ended h)) (update :past conj (assoc h :open? true)))))]
    (loop [state (once (whole state))]
      (let [other (once (whole state))]
        (if (< (double (:surprise other)) (- (double (:surprise state)) 1.0e-6)) (recur other) state)))))

(defn- named-as-before
  "Gives things the names they had: each the one it mostly had `before`, if no
  other had it more. What else is remembered goes by those names."
  [before {:keys [models next] :as state}]
  (let [had (frequencies (filter (fn [[now old]] (and now old)) (map vector (map first (trail state)) (map first (trail before)))))
        ;; what is not known yet is always called the next
        [names] (reduce (fn [[names taken] [[now old] _]] (if (or (names now) (taken old) (= now next)) [names taken] [(assoc names now old) (conj taken old)]))
                        [{} #{}] (sort-by (fn [[pair times]] [(- (long times)) pair]) had))
        fresh (reduce max (long (:next before)) (map inc (vals names))) others (sort (remove #(or (names %) (= next %)) (keys models)))
        names (into names (map vector (concat others [next]) (iterate inc fresh)))
        ;; a guess may have several things that are not known yet
        rename (fn [visit] (update visit :id #(or (names %) (+ (long (names next)) (- (long %) (long next))))))]
    (assoc state :next (names next) :models (update-keys models names) :past (mapv rename (:past state))
           :hypotheses (mapv #(cond-> (rename %) (:ended %) (update :ended (partial mapv rename))) (:hypotheses state)))))

(defn- again
  "Goes through all that happened once more, with what is known by now. How the
  actions move is looked for each time: what does not show clearly may hold
  nevertheless."
  [{:keys [log looks moves] :as before}]
  (let [state before names (mapv peek log) sensations (mapv second log)
        [looks names] (if moves (looks/reconsider looks sensations names (trail state)) (looks/reconsider looks sensations names))
        n (count log) starts (set (reductions + 0 (map #(count (:path %)) (concat (:past state) (:ended (first (:hypotheses state)))))))
        ranked (relations/ranked names (vec (map-indexed (fn [i [a]] (when-not (and moves (starts i)) a)) log)))
        state (assoc state :looks looks :log (mapv (fn [entry name] (assoc entry 2 name)) log names) :next-fit (* 2 n))
        ;; the looks stay as they are meanwhile, so each sensation is weighed once
        state (assoc state :likely (memoize #(likelihoods state %)))
        ;; Early on nothing tells yet whether places keep to their look, and a
        ;; view that began with doubt confirms itself. So how actions move is
        ;; judged as if they did, and only then whether they do. What came since
        ;; the last time is enough to find what may be better, all of it decides
        view (memoize (fn [moves firm] (replayed (assoc state :firm firm) moves)))
        actions (distinct (keep first log))
        lately (memoize #(:surprise (replayed (assoc state :firm [n n] :log (subvec (:log state) (quot n 2))) %)))
        found (relations/search ranked actions lately)
        least #(when (seq %) (apply min-key :surprise %))
        ;; a place may change while the agent is there, as a door does. That it
        ;; shows something else in another visit speaks for another thing.
        ;; Leave-one-out (`sorted-out`) lets every repeated inter-visit link in `:ways`
        ;; peek at future occurrences in `:after`, skipping the first-time cost of naming
        ;; its target model (`log |models|`). Add that description length back when
        ;; comparing candidate move tables so fragmented 1D grids cannot beat true grids
        ;; via LOO link leakage.
        scored (fn [s]
                 (let [all-vs (if-let [h (first (:hypotheses s))]
                                (conj (into (:past s) (:ended h)) h)
                                (:past s))
                       m (count (:models s))]
                   (if (<= m 1)
                     (double (:surprise s))
                     (let [ways-came (get-in (links (assoc s :past all-vs :after nil)) [:ways :came])
                           rep (long (reduce-kv (fn [^long c _ dsts]
                                                  (+ c (long (reduce-kv (fn [^long c2 _ n] (if (>= (long n) 2) (inc c2) c2)) 0 dsts))))
                                                0 ways-came))]
                       (+ (double (:surprise s)) (* (double rep) (Math/log (double m))))))))
        best (when-let [cands (seq (for [moves (distinct (if moves (cons moves found) found))
                                         :let [firm (:firm (least (map #(view moves %) [[n n] [0 0]])))]]
                                     (sorted-out (in-one-frame (least (map #(view moves %) (if (= [0 0] firm) [[n n] [n 0] [0 0]] [[n n] [n 0]])))))))]
               (apply min-key scored cands))]
    (dissoc (if best (cond->> best moves (named-as-before before)) state) :likely)))

(defn- mistaken?
  "Whether what was sensed so far makes more looks than are known, or fewer,
  now that all of what was left can be compared."
  [{:keys [log looks] :as state}]
  (not= (count (:looks looks)) (count (:looks (first (looks/reconsider looks (mapv second log) (mapv peek log) (trail state)))))))

(defn observe
  "`action` led to `sensed`. Without an action the agent is somewhere, at
  something it knows or does not know. Without `learn?` it finds its way, but
  knows no more than before afterwards.

  When a thing was left, what was sensed at it is gone through, as two looks
  may have been taken for one. All else takes longer, and is gone through when
  there is twice as much of it."
  ([state action sensed] (observe state action sensed true))
  ([{:keys [moves past] :as state} action sensed learn?]
   (let [followed (if moves (dissoc (follow (assoc state :learn? learn?) action sensed) :learn?) state)
         followed (if (and moves learn?) (reduce known-after-all followed (distinct (keep #(when-not (:known? %) (:id %)) (subvec (:past followed) (min (count past) (count (:past followed))))))) followed)
         followed (if (and moves learn? (< (count past) (count (:past followed)))) (in-one-frame followed) followed)]
     (if-not learn?
       (merge followed (select-keys state [:models :past :turned :next :frames :steps]))
       (let [h (first (:hypotheses followed))
             [looks look] (if h (let [look (:look h)] (looks/learn (:looks followed) sensed (if (= look (:next (:looks followed))) :new look))) (looks/learn (:looks followed) sensed))
             state (-> followed (assoc :looks looks) (update :log conj [action sensed look]))]
         (if (or (<= (long (:next-fit state)) (count (:log state))) (and (< (count past) (count (:past state))) (mistaken? state))) (again state) state))))))

(defn expected
  "What the agent will most likely sense after an action, nil if that is
  something at a place it has not seen."
  [{:keys [hypotheses moves looks models] :as state} action]
  (let [habits (habits state) {:keys [change changes] :as sure} (peek habits) change (double change) changes (double changes) best (first hypotheses)
        leaves (leaving (update state :past into (:ended best)))
        shows (fn [votes [names was came told] w]
                (let [w (double w) n (double (reduce + 0 (vals names))) times (double (reduce + 0 (vals came))) of (fn [votes counts n w] (reduce (fn [v [look c]] (update v look (fnil + 0.0) (* (double w) (/ (double c) (double n))))) votes counts))]
                  (cond (zero? n) (reduce (fn [v [look p]] (update v look (fnil + 0.0) (* w (double p)))) (update votes :unseen + (* w (- 1.0 (double (reduce + 0.0 (vals told)))))) told)
                        was (let [usual (/ changes (+ times changes))]
                              (-> votes (of came (+ times changes) w) (update was (fnil + 0.0) (* w usual (- 1.0 change))) (of names n (* w usual change))))
                        :else (of votes names (inc n) w))))
        votes (reduce (fn [votes {:keys [turn at look cost] :as h}]
                        (let [gone (double (leaves h action)) w (* (- 1.0 gone) (Math/exp (- (double cost)))) a (get turn action) p (if a (double (wall habits h at look a)) 1.0)
                              ;; where the way led before
                              out (get-in (links (update state :past into (:ended h))) [:ways :came (way h action)]) n (double (reduce + 0 (vals out)))]
                          (reduce (fn [votes [[id to] times]] (if-let [names (get-in models [id :places to])] (shows votes [names] (* gone (Math/exp (- (double cost))) (/ (double times) n))) votes))
                                  (cond-> (shows votes (there sure h at (or a action)) (* w p)) a (shows (there sure h (mapv + at (moves a)) nil) (* w (- 1.0 p))))
                                  out)))
                      {:unseen 0.0} hypotheses)
        look (key (apply max-key val votes))]
    (when-not (= :unseen look) (looks/pattern looks look))))

(defn known
  "What is known, for those who plan: what things in the same frame tell of a
  place (see `agreeing`), how likely a way is blocked, what came
  of each that led to something else, how likely it does so again, and how
  likely an action that moves nothing changes a place that shows `look`. Where
  it was not tried yet, that is as likely as it did so at any of the places
  where it was, however often that was."
  [{:keys [models moves] :as state}]
  (let [habits (habits state) best (first (:hypotheses state)) {:keys [changes]} (peek habits) state (update state :past into (:ended best))
        [did tried] (reduce (fn [[did tried] [model [at was signal]]] (let [came (became model at was signal)]
                                                                        (if (or (nil? came) (moves signal)) [did tried] [(if (some #(not= was %) (keys came)) (inc (long did)) did) (inc (long tried))])))
                            [0 0] (for [model (vals (assoc models (:id best) (:model best))) k (keys (:links model))] [model k]))
        usual (/ (+ 0.5 (double did)) (+ 1.0 (double tried)))]
    {:tells (:tells (peek habits)) :wall-of (partial wall habits) :led (partial led moves) :became became :ways (get-in (links state) [:ways :came]) :leaves (leaving state)
     :changes-of (fn [model at look action]
                   (let [came (became model at look action) n (double (reduce + 0 (vals came)))]
                     (/ (+ (- n (double (get came look 0))) (* (double changes) usual)) (+ n (double changes)))))}))

(defn recognized
  "What the agent is at, and how sure that is: [model, or :new, probability]."
  [{:keys [hypotheses models]}]
  (when (seq hypotheses)
    (let [odds (reduce (fn [m {:keys [id cost]}] (update m (if (contains? models id) id :new) (fnil + 0.0) (Math/exp (- (double cost))))) {} hypotheses)
          [id w] (apply max-key val odds)]
      [id (/ (double w) (double (reduce + (vals odds))))])))

(defn- entropy ^double [weights]
  (let [all (double (reduce + 0.0 weights))]
    (- (double (reduce (fn [e w] (let [p (/ (double w) all)] (if (pos? p) (+ (double e) (* p (Math/log p))) e))) 0.0 weights)))))

(defn telling
  "The action to take to find out what the agent is at, nil if nothing would
  tell. It leads to where the hypotheses, as likely as they are, disagree most
  about what is there, for each step it takes. After Monty's goal generator,
  which compares the two best and jumps there."
  [{:keys [hypotheses moves] :as state}]
  (let [habits (habits state) weights (mapv #(Math/exp (- (double (:cost %)))) hypotheses) actions (keys moves)
        ;; where each would be, nil where it was never seen
        goes (fn [{:keys [turn model last] :as h} at action]
               (when at
                 (let [a (get turn action) to (mapv + at (moves a))]
                   (cond (< 0.5 (double (wall habits h at (get last at) a))) at (contains? (:places model) to) to))))
        shows (fn [{:keys [model]} at] (if at (key (apply max-key val (get-in model [:places at]))) :unseen))
        gain (fn [places] (entropy (vals (reduce (fn [m [h at w]] (update m (shows h at) (fnil + 0.0) w)) {} (map vector hypotheses places weights)))))
        ;; no place tells more than there is to know
        most (entropy weights) start (mapv :at hypotheses)]
    (when (< 1 (count hypotheses))
      (loop [steps 1 edge [[start nil]] seen #{start} best 0.0 choice nil]
        (let [next-edge (reduce (fn [[out seen] [places first-action]]
                                  (reduce (fn [[out seen] action]
                                            (let [to (mapv #(goes %1 %2 action) hypotheses places)]
                                              (if (seen to) [out seen] [(conj out [to (or first-action action)]) (conj seen to)])))
                                          [out seen] actions))
                                [[] seen] edge)
              [edge seen] next-edge
              [best choice] (reduce (fn [[best choice] [places action]]
                                      (let [g (/ (gain places) steps)] (if (< (double best) g) [g action] [best choice])))
                                    [best choice] edge)]
          (if (or (empty? edge) (<= (/ most (inc steps)) (+ (double best) 1.0e-9))) choice (recur (inc steps) edge seen best choice)))))))

(defn outline [{:keys [models moves turns log]}]
  {:things (count models) :places (sort (map (comp count :places) (vals models))) :moves moves :turns (count turns) :steps (count log)})
