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
  (into {} (map (fn [[id c]] [id (Math/exp (- (+ (double c) (if (= :new id) 0.0 (Math/log (double (get-in looks [:looks id :n])))))))])) (looks/surprises looks sensed)))

(defn- reading
  "What is sensed if the agent is at a place: [surprise look]. `names` is what
  the place showed so far, {look times}. A place that never showed anything
  shows a look as likely as that is met anywhere. How much that counts at a
  place seen before, `doubt`, is how rarely places kept to their look so far.

  If the agent was there already, it still shows what it showed `last`, but for
  how rarely that is not so, `change`, or what came of it before when this was
  done there, `came` {look times}. If it did change, how firmly it kept to its
  look says nothing about what it shows now.

  `told` is what others tell of a place nothing was seen at, {look p}, as far
  as they do."
  [{:keys [looks]} {:keys [doubt change changes]} likely [names last came told object]]
  (let [doubt (double doubt) change (double change) changes (double changes) all (inc (double (:n looks))) rest (- 1.0 (double (reduce + 0.0 (vals told)))) n (double (reduce + 0 (vals names))) times (double (reduce + 0 (vals came))) unlike (- 1.0 (double (reduce + 0.0 (vals object))))
        ps (map (fn [[look p]]
                  (let [doubt (if last 1.0 doubt) ever (/ (+ (double (get names look 0)) (* doubt (+ (double (get told look 0.0)) (* rest (/ (double (if (= :new look) 1 (get-in looks [:looks look :n]))) all))))) (+ n doubt))]
                    [look (* (double p) (if last
                                          (/ (+ (double (get came look 0)) (* changes (+ (double (get object look 0.0)) (* unlike (+ (* change ever) (if (= look last) (- 1.0 change) 0.0)))))) (+ times changes))
                                          ever))]))
                likely)]
    [(cost (reduce + (map second ps))) (let [look (first (apply max-key second ps))] (if (= :new look) (:next looks) look))]))

;; All a model knows of what happens is one table, `:links`: at a place that
;; showed this, a signal came, and then the agent was at a place that showed
;; that, so often. {[place look signal] {[place look] times}}. A signal is
;; whatever came: an action, or none, when a place is come back to. A step, a
;; way that is shut and something that opens differ only in what came next. The
;; following are views of it, nothing of them is kept.

(defn- linked-to [counts [from to]] (update-in counts [from to] (fnil inc 0)))

(defn- led
  "How often a signal left the agent where it was, and how often it led where
  it leads: [stayed went]. Anything else is neither."
  [moves {:keys [links]} at look signal]
  (let [move (moves signal) ahead (when move (mapv + at move))]
    (reduce-kv (fn [[stayed went :as so-far] [to _] n]
                 (cond (= to at) [(+ (long stayed) (long n)) went] (= to ahead) [stayed (+ (long went) (long n))] :else so-far))
               [0 0] (get links [at look signal]))))

(defn- tried
  "The same whatever the place showed."
  [moves model at signal]
  (reduce (fn [sum look] (mapv + sum (led moves model at look signal))) [0 0] (keys (get-in model [:places at]))))

(defn- became
  "What a place that showed `was` showed after a signal that left the agent
  there: {look times}."
  [{:keys [links]} at was signal]
  (reduce-kv (fn [m [to look] n] (if (= to at) (assoc m look n) m)) nil (get links [at was signal])))

(defn- there
  "What tells what a place shows, for `reading`. `action` is what was done if
  the agent did not get there just now, but stayed."
  [{:keys [tells object]} {:keys [model last] :as h} at action]
  (let [was (get last at) names (get-in model [:places at])]
    [names was (when was (became model at was action)) (when-not names (:shows (tells h at))) (when was (object h at was action))]))

(defn- objects
  "What stands at a place may be what was met at another. Both show the same
  then, and the same comes of the same signals. So places that share a frame of
  their own, that of an object, are found by surprise alone: each place that
  showed `was` and was given the signal counts for as much as what is known of
  this one is less surprising if it is the same. How often places that showed
  the same went on alike is counted as well. A function that tells what came of
  it at those, {look p}, up to what is left for something like none of them."
  [models came signals {:keys [change changes]}]
  (let [at-look (delay (reduce (fn [m [id at was signal came]] (update m [was signal] (fnil conj []) [id at came])) {} came))
        ;; of the places that did the same thing to the same look, how many went as most did
        alike (delay (let [[same differ] (reduce (fn [[same differ] places]
                                                   (let [ends (vals (frequencies (map #(key (apply max-key val (peek %))) places))) n (long (reduce + ends)) most (long (reduce max ends))]
                                                     [(+ (long same) (dec most)) (+ (long differ) (- n most))]))
                                                 [0 0] (vals @at-look))]
                       (/ (+ 0.5 (double same)) (+ 0.5 (double differ)))))
        n-looks (delay (inc (count (into #{} (mapcat #(keys (peek %))) came))))
        usual (fn ^double [was look] (+ (/ (double change) (double @n-looks)) (if (= was look) (- 1.0 (double change)) 0.0)))
        ;; how much less surprising these counts are, coming of what those came of
        fits (fn [was mine theirs]
               (let [n (double (reduce + 0 (vals theirs)))]
                 (reduce-kv (fn [sum look times] (let [u (usual was look)] (+ (double sum) (* (double times) (Math/log (/ (+ (double (get theirs look 0)) (* (double changes) u)) (* (+ n (double changes)) u))))))) 0.0 mine)))]
    (fn [{:keys [id model]} at was signal]
      (when-let [others (seq (remove (fn [[i a]] (and (= i id) (= a at))) (get @at-look [was signal])))]
        (let [mine (for [look (keys (get-in model [:places at])) s signals :let [came (became model at look s)] :when came] [look s came])
              weighed (map (fn [[i a came]]
                             (let [other (get models i)]
                               [came (* (double @alike) (Math/exp (reduce (fn [sum [look s mine]] (if-let [theirs (became other a look s)] (+ (double sum) (double (fits look mine theirs))) sum)) 0.0 mine)))]))
                           others)
              all (reduce + 1.0 (map second weighed))]
          (reduce (fn [m [came w]] (let [n (double (reduce + 0 (vals came)))]
                                     (reduce-kv (fn [m look times] (update m look (fnil + 0.0) (* (/ (double w) (double all)) (/ (double times) n)))) m came)))
                  {} weighed))))))

(defn- agreeing
  "A function that tells what is known of a place from the other things in the
  same frame: `:shows` {look p}, and `:blocks` {action [p how often others are
  blocked there]}, each up to what is left for a thing like none of them. Each
  counts for as much as it agrees with what is known of this one. How rarely
  things in a frame differ at a place is counted, among them and here."
  [{:keys [models looks moves]}]
  (let [rows (group-by (comp :frame val) models) all (inc (double (:n looks))) usual (fn ^double [look] (/ (inc (double (get-in looks [:looks look :n] 0))) all))
        shows (memoize (fn [id] (update-vals (:places (models id)) #(key (apply max-key val %)))))
        ;; how often things in a frame were the same at a place, and how often not
        met (delay (reduce (fn [tally [a b]] (reduce-kv (fn [[same other] at look] (let [there (get b at)] (cond (nil? there) [same other] (= look there) [(inc (double same)) other] :else [same (inc (double other))]))) tally a))
                           [0.5 0.5] (for [[_ alike] rows :let [ids (vec (sort (map key alike)))] i (range (count ids)) j (range i)] [(shows (ids i)) (shows (ids j))])))
        weights (memoize (fn [id frame here]
                           (vec (for [[other _] (get rows frame) :when (not= other id) :let [there (shows other)]]
                                  ;; what fits is evidence that the next will fit as well
                                  (let [[w same differ] (reduce-kv (fn [[w same differ :as so-far] at look]
                                                                     (if-let [is (get there at)]
                                                                       (let [all (+ (double same) (double differ)) odds (/ (double differ) all)]
                                                                         (if (= is look)
                                                                           [(+ (double w) (Math/log (+ odds (/ (- 1.0 odds) (usual look))))) (inc (double same)) differ]
                                                                           [(+ (double w) (Math/log odds)) same (inc (double differ))]))
                                                                       so-far))
                                                                   (into [0.0] @met) here)]
                                    [other (Math/exp (double w)) (/ (double same) (+ (double same) (double differ)))])))))]
    (fn [{:keys [id model]} at]
      (when-let [frame (:frame model)]
        (when-let [others (seq (remove #(= id %) (map key (get rows frame))))]
          (let [told (delay (weights id frame (update-vals (:places model) #(key (apply max-key val %)))))
                ;; how much is agreed on the whole is only looked at if any of them knows
                share (fn [knows] (when (some knows others)
                                    (let [told (filter #(knows (first %)) @told) of (reduce + 1.0 (map second told))] (map (fn [[id w same]] [id (* (double same) (/ (double w) of))]) told))))]
            {:shows (reduce (fn [m [id w]] (update m ((shows id) at) (fnil + 0.0) w)) {} (share #(contains? (shows %) at)))
             :blocks (fn [a] (reduce (fn [[p often] [id w]] (let [[b f] (tried moves (models id) at a)] [(+ (double p) (double w)) (+ (double often) (if (< (long f) (long b)) (double w) 0.0))]))
                                     [0.0 0.0] (share #(not= [0 0] (tried moves (models %) at a)))))}))))))

(defn- habits
  "How ways behave, by all ways gone so far: [how often one is blocked, how much
  that is worth against having tried it, how often the agent went another way
  than it meant to, what `reading` needs]. The less often a way did something
  else than before, or a place showed something else, the more one time tells.
  `:firm` is how many times places are taken to have been as they were before
  anything was seen: [in another visit, in the same one]."
  [{:keys [models hypotheses steps moves] [across within] :firm :as state}]
  (let [h (first hypotheses) by-id (cond-> models h (assoc (:id h) (:model h))) known (vals by-id)
        ;; how often things came as they mostly did, and how often not, for each way to look at the links
        most (fn [[again other] counts] (let [n (long (reduce + 0 counts))] (if (zero? n) [again other] [(+ (long again) (dec n)) (+ (long other) (- n (long (reduce max counts))))])))
        ways (into [] (mapcat (fn [{:keys [links] :as model}]
                                (vals (reduce (fn [m [at look signal]] (if (moves signal) (update m [at signal] (fnil conj []) (led moves model at look signal)) m)) {} (keys links)))))
                   known)
        all (into [] (comp (map #(reduce (partial mapv +) %)) (remove #(= [0 0] %))) ways)
        [again other] (reduce most [0 0] all)
        astray (reduce + 0 (for [{:keys [links]} known [[at _ signal] ends] links :when (moves signal) :let [ahead (mapv + at (moves signal))] [[to _] n] ends :when (not (or (= to at) (= to ahead)))] n))
        shown (reduce most [0 0] (mapcat #(map vals (vals (:places %))) known))
        ;; the same for what a place shows after what it showed last
        came (into [] (mapcat (fn [[id {:keys [links] :as model}]] (keep (fn [[at was signal]] (when-let [came (became model at was signal)] [id at was signal came])) (keys links)))) by-id)
        [stays goes] (reduce (fn [[stays goes] [_ _ was _ came]] (let [n (long (reduce + 0 (vals came))) same (long (get came was 0))] [(+ (long stays) same) (+ (long goes) (- n same))])) [0 0] came)
        [same differ] (reduce (fn [[same differ] looks]
                                (let [tried (remove #(= [0 0] %) looks) shut (count (filter (fn [[b f]] (< (long f) (long b))) tried)) n (count tried)]
                                  (if (zero? n) [same differ] [(+ (long same) (dec (max shut (- n shut)))) (+ (long differ) (min shut (- n shut)))])))
                              [0 0] ways)
        doubt (fn [[again other] taken] (* 2.0 (/ (+ 0.5 (double other)) (+ 1.0 (double taken) (double again)))))]
    (let [change (/ (+ 0.5 (double goes)) (+ 1.0 (double within) (double stays) (double goes))) changes (doubt (reduce most [0 0] (map (comp vals peek) came)) 0)]
    [(/ (+ 0.5 (double (count (filter (fn [[b f]] (< (long f) (long b))) all)))) (inc (double (count all)))) (doubt [again other] 0)
     (/ (+ 0.5 (double astray)) (inc (double steps)))
     {:tells (agreeing state) :moves moves
      :holds (/ (+ 0.5 (double same)) (+ 1.0 (double same) (double differ)))
      :doubt (doubt shown across)
      :change change :changes changes
      :object (objects by-id came (into #{} (map #(nth % 3)) came) {:change change :changes changes})}])))

(defn- wall
  "How likely the way is blocked: as often as it was while the place showed
  `look`. As far as that does not tell, as often as it was at all, if ways stay
  as they were when a place looks different, which `holds` says how often. What
  opens a door changes how it looks, and what else leads from there stays.
  Where nothing was tried yet, things in the same frame tell."
  [[often worth _ {:keys [holds tells moves]}] {:keys [model] :as h} at look a]
  (let [worth (double worth) holds (double holds)
        ever (tried moves model at a)
        [p others] (when (= [0 0] ever) (when-let [{:keys [blocks]} (tells h at)] (blocks a)))
        often (+ (double (or others 0.0)) (* (- 1.0 (double (or p 0.0))) (double often)))
        weigh (fn [often [blocked free]] (/ (+ (* worth (double often)) (double blocked)) (+ worth (double blocked) (double free))))
        here (led moves model at look a) usual (double (weigh often ever))]
    (weigh (if (= ever here) usual (+ (* holds usual) (* (- 1.0 holds) often))) here)))

(defn- shown
  "Takes note of what `:then` tells: the place shows the look, and `signal` led
  there if the agent was at this thing before. If it comes back to a place, that
  is a link from what it showed last."
  [{[at look signal] :then from :at was-there :look :as h}]
  (let [was (get-in h [:last at])
        links (cond-> [] signal (conj [[from was-there signal] [at look]]) (and was (not= at from)) (conj [[at was nil] [at look]]))]
    (-> h (dissoc :then) (assoc :at at :look look) (assoc-in [:last at] look) (update-in [:model :places at look] (fnil inc 0))
        (update :path (fnil conj []) {:at at :look look :links links}) (update-in [:model :links] #(reduce linked-to % links)))))

(defn- best-first
  "The hypotheses worth keeping. Two that say the same are one: at the same
  place of the same map. Maps still being drawn may differ.

  To drop some adds log (1 + dropped / kept) to the free energy. That is
  nothing once all that is dropped is less likely than what never happened in
  as many steps as there were: more than that can not be told from them. So few
  are kept where it is clear, and many where it is not. Only those kept take
  note of what they were shown."
  [hypotheses steps room]
  (let [says (juxt :id :turn :at) sorted (sort-by :cost hypotheses) least (double (:cost (first sorted)))
        weight (fn [h] (Math/exp (- least (double (:cost h)))))
        nothing (never steps)]
    (loop [[h & more] sorted open (double (reduce + 0.0 (map weight sorted))) kept 0.0 seen {} out []]
      (if (or (nil? h) (< open (* nothing kept)) (= room (count out)))
        out
        (let [w (double (weight h)) h (shown h) says (says h) model (:model h)]
          (if (some #(= model %) (seen says)) (recur more (- open w) kept seen out) (recur more (- open w) (+ kept w) (update seen says conj model) (conj out h))))))))

(defn- moved
  "What may have come of an action if a hypothesis holds. It did what it does,
  or, as rarely as that was so far, the agent went as any other action leads,
  or not at all."
  [{:keys [moves]} [_ _ slip sure :as habits] read {:keys [turn at look] :as h} action]
  (let [a (get turn action) here (read (there sure h at (or a action))) slip (double slip) blocked? (fn [a] (double (wall habits h at look a)))
        then (fn [p [c look] place] (assoc h :cost (+ (double (:cost h)) (double (cost p)) (double c)) :then [place look (or a action)]))]
    (if (nil? a)
      [(then 1.0 here at)]
      (let [others (disj (set (keys moves)) a) each (/ slip (inc (count others)))
            goes (fn [a p] (let [to (mapv + at (moves a))] (then (* (double p) (- 1.0 (double (blocked? a)))) (read (there sure h to nil)) to)))]
        (into [(goes a (- 1.0 slip))
               (then (+ (* (- 1.0 slip) (double (blocked? a))) (* each (double (reduce + 1.0 (map blocked? others))))) here at)]
              (map #(goes % each)) others)))))

(def ^:private blank {:places {} :links {} :visits 0})

(defn- drawn
  "The model with what these paths showed."
  [model paths]
  (reduce (fn [model {:keys [at look links]}] (-> model (update-in [:places at look] (fnil inc 0)) (update :links #(reduce linked-to % links))))
          model (apply concat paths)))

(defn- foretold
  "How much more surprising the places on the `path` were for a new thing in the
  `frame` than for the known one. The known one had shown them before. The new
  one was only like others that did, and more or less so with each place."
  [{:keys [models next looks]} {:keys [tells doubt]} id frame path]
  (let [all (inc (double (:n looks))) doubt (double doubt) usual (fn [look] (/ (double (get-in looks [:looks look :n] 1)) all))]
    (peek (reduce (fn [[places sum] {:keys [at look]}]
                    (if (places at)
                      [places sum]
                      [(assoc places at {look 1})
                       (if-let [names (get-in models [id :places at])]
                         (let [told (:shows (tells {:id next :model {:frame frame :places places}} at))
                               new (+ (double (get told look 0.0)) (* (- 1.0 (double (reduce + 0.0 (vals told)))) (double (usual look))))
                               known (/ (+ (double (get names look 0)) (* doubt (double (usual look)))) (+ (double (reduce + 0 (vals names))) doubt))]
                           (+ (double sum) (- (double (cost new)) (double (cost known)))))
                         sum)]))
                  [{} 0.0] path))))

(defn- another
  "What came of an action, if the agent is not at the thing it is taken for
  but at a new one much like it. Only where it shows what that never did, or a
  way there does what it never did, does this say anything else. It is known by
  what this visit showed, and shares the frame of the other, which tells the
  rest. `price` is what a new thing is more surprising than a known one, and
  what it showed so far has to be paid for as well, see `foretold`. What ended
  before in this account may have taken a name already."
  [{:keys [models next moves] :as state} [_ _ _ {:keys [tells] :as sure} :as habits] read price
   {[at look signal :as then] :then from :at was :look :keys [id model last path ended] :as h}]
  (let [names (get-in model [:places at]) move (moves signal) stayed? (= at from) meant? (and move (or stayed? (= at (mapv + from move))))
        tally (if meant? (tried moves model from signal) [0 0]) action (when stayed? signal)
        looks-new? (and (nil? (get last at)) names (not (get names look)))
        goes-new? (and meant? (zero? (long (tally (if stayed? 0 1)))) (not= [0 0] tally)
                       (not-any? (fn [step] (some (fn [[[at _ s] _]] (= [from signal] [at s])) (:links step))) path))]
    (when (and (contains? models id) (or looks-new? goes-new?))
      (let [like (assoc h :id (reduce max next (map (comp inc :id) ended)) :model (drawn (assoc blank :frame (:frame model)) [path]))
            pays (fn [h] (let [[c look] (read (there sure h at action)) p (when meant? (double (wall habits h from was signal)))]
                           [(+ (double c) (if p (double (cost (if stayed? p (- 1.0 (double p))))) 0.0)) look]))
            [c look] (pays like) [known] (pays h)]
        (assoc like :cost (+ (double (:cost h)) (- (double c) (double known)) (double price) (double (foretold state sure id (:frame model) path)))
               :then (assoc then 1 look))))))

(defn- doubtful
  "How much what is usual counts against one time that something came of the
  same. `times` is how often something had come of it already, for each time
  that it was tried again, `other` how often another came then than ever before.

  It is such that another was to be expected as often as it did come. The
  longer it went on, the less likely it ends now, so what was tried for the
  k-th time tells as much as 1 in k."
  [times other]
  (nth (iterate (fn [doubt] (/ (+ 0.5 (double other)) (+ 0.5 (double (reduce (fn [sum k] (+ (double sum) (/ 1.0 (+ (double k) (double doubt))))) 0.0 times))))) 1.0) 8))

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
        [follows times other] (reduce (fn [[follows times other] [a b]]
                                        (let [came (get follows a)]
                                          [(update-in follows [a b] (fnil inc 0)) (if came (conj times (double (reduce + (vals came)))) times)
                                           (if (and came (not (get came b))) (inc (long other)) other)]))
                                      [{} [] 0] (concat (partition 2 1 (cons nil ids)) (partition 2 1 (map :id after))))
        doubt (doubtful times other)
        after-how-many (frequencies (mapcat keys (vals follows))) all (inc (double (reduce + 0 (vals after-how-many))))
        came (get follows (peek ids)) n (double (reduce + 0 (vals came)))]
    (fn [id]
      (let [met (/ (double (if (= id next) 1 (get after-how-many id 1))) all)]
        (/ (+ (double (get came id 0)) (* (double doubt) met)) (+ n (double doubt)))))))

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

(defn- links
  "Where ways out of one thing led in another, and where things were entered.
  An action that leads into something, and out of it, is no other than one that
  leads to the next place, only that the place is on another map."
  [{:keys [past after]}]
  (let [into-it (fn [{:keys [id path]}] [id (:at (first path))])
        ways (fn [visits] (map (fn [[a b]] [(way a (:came b)) (conj (into-it b) (between (:turn a) (:turn b)))]) (partition 2 1 visits)))]
    {:ways (counted (concat (ways past) (ways after))) :entered (counted (map into-it (concat past after)))}))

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
  (let [frame #(get-in models [(:id %) :frame]) from [(frame a) (:at (peek (:path a)))] to [(frame b) (:at (first (:path b)))]
        there (get (:turn a) (:came b)) here (get (:turn b) (:came b))
        undone (fn [action] (when-let [move (moves action)]
                              (when-not (every? zero? move) (first (filter #(= (map - move) (map + (moves %) (repeat 0.0))) (keys moves))))))
        add (fn [links from action to turned] (if action (update-in links [(conj from action) (first to) [(second to) turned]] (fnil inc 0)) links))]
    (if (and (first from) (first to) (not= (first from) (first to)))
      (-> links (add from there to (between (:turn a) (:turn b))) (add to (undone here) from (between (:turn b) (:turn a))))
      links)))

(defn- arrives
  "Where a way that leaves a visit with `action` ends, as [turn place], if it
  leads to the thing `other`. In the same frame the coordinates tell: the turn
  stays, and the place is the next one. Another frame is entered where a link
  leads. nil if nothing tells."
  [{:keys [models moves]} links {:keys [id turn path]} action other]
  (let [frame (get-in models [id :frame]) to (get-in models [other :frame]) at (:at (peek path)) there (get turn action) move (moves there)]
    (cond (or (nil? frame) (nil? to)) nil
          (= frame to) (when move [turn (mapv + at move)])
          :else (when-let [ends (get-in links [[frame at there] to])]
                  (let [[place turned] (key (apply max-key val ends))] [(update-vals turn turned) place])))))

(defn- consistent
  "The `:links` between frames by all ways so far, and how likely a way ends
  where they or the coordinates say, `:fits`. One that nothing was known of
  does not contradict them."
  [{:keys [past after] :as state}]
  (let [[[fits other] links] (reduce (fn [[[fits other] links] [a b]]
                                       (if (nil? (:came b)) [[fits other] links]
                                           [(if (contains? #{nil [(:turn b) (:at (first (:path b)))]} (arrives state links a (:came b) (:id b)))
                                              [(inc (double fits)) other] [fits (inc (double other))])
                                            (linked state links a b)]))
                                     [[0.5 0.5] {}] (concat (partition 2 1 after) (partition 2 1 past)))]
    {:links links :fits (/ (double fits) (+ (double fits) (double other)))}))

(defn- begun
  "The hypotheses at the first look at something. `action` led there."
  [{:keys [models next moves turns turned past] :as state} read action]
  (let [likely (following state) n (count (val (first moves))) all (double (reduce + 0 (vals turned)))
        {:keys [ways entered]} (links state) from (peek past) out (when from (way from action))
        {:keys [fits links]} (consistent state) to (memoize (fn [id] (when (and from action) (arrives state links from action id))))
        ;; the way tells what it leads to, as far as it was gone
        prior (fn [id at turn usual] (cost (if from (share ways out [id at (when (get-in ways [:came out]) (between (:turn from) turn))] usual) usual)))
        fresh {:id next :turn (first turns) :model blank :came action :cost (+ (double (prior next nil (first turns) (likely next))) (double (first (read [nil]))))}]
    (cons (assoc fresh :then [(vec (repeat n 0.0)) (second (read [nil])) nil])
          (for [[id model] models
                :let [there (likely id) size (double (count (:places model)))]
                [at names] (:places model)
                :let [[c look] (read [names]) here (* (double there) (double (share entered id at (/ 1.0 size))))]
                turn turns]
            {:id id :turn turn :model model :came action :then [at look nil]
             :cost (let [usual (* here (/ (+ (double (get turned turn 0)) (/ 1.0 (count turns))) (inc all)))
                               ;; the coordinates of the frame tell where it leads, and links into others
                               usual (cond (nil? (to id)) usual (= (to id) [turn at]) (+ (* fits (double there)) (* (- 1.0 fits) usual)) :else (* (- 1.0 fits) usual))]
                           (+ (double c) (double (prior id at turn usual))))}))))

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
  [state read h price action]
  (let [ended (when h (conj (:ended h []) (dissoc h :ended))) price (+ (double price) (double (:cost h 0.0)))]
    (map #(cond-> (assoc % :cost (+ price (double (:cost %)))) h (assoc :ended ended)) (begun (if h (known-by state h) state) read action))))

(defn- leaving
  "How likely each way leads to something else: as often as it did so far, and
  as far as that does not tell, as often as any step did. How much one time
  tells is counted: whether ways that led out once did so again. Stairs do,
  where something was put in place of another it does not. A visit that began
  without an action says nothing about ways."
  [{:keys [models steps past after] :as state}]
  (let [ever (/ (+ 0.5 (double (count (filter :came (concat past after))))) (+ 1.0 (double steps)))
        out (into {} (map (fn [[way to]] [way (long (reduce + (vals to)))])) (get-in (links state) [:ways :came]))
        ;; how often it was taken and led to nothing else
        stayed (memoize (fn [{:keys [places links]} at a] (reduce + 0 (mapcat #(vals (get links [at % a])) (keys (get places at))))))
        [same other] (reduce (fn [[same other] [[id at a] n]] [(+ (long same) (dec (long n))) (+ (long other) (long (stayed (models id) at a)))]) [0 0] out)
        doubt (/ (+ 0.5 (double other)) (+ 0.5 (double same)))]
    (fn [{:keys [id turn at model]} action]
      (let [a (get turn action action) gone (double (get out [id at a] 0))]
        (/ (+ gone (* doubt ever)) (+ gone doubt (double (stayed model at a))))))))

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

(defn- follow
  "One step of the hypotheses. The action moved the agent, or it is somewhere
  else now. Without an action only the latter can be."
  [{:keys [hypotheses] :as state} action sensed]
  (let [likely ((:likely state #(likelihoods state %)) sensed) habits (habits state) read (memoize (fn [shown] (reading state (peek habits) likely shown)))
        best (first hypotheses) leaves (memoize (leaving (update state :past into (:ended best))))
        likely-next (following state) new (double (likely-next (:next state)))
        price (memoize (fn [id] (- (cost new) (cost (likely-next id)))))
        here (when action (mapcat (fn [h] (let [stays (cost (- 1.0 (double (leaves h action))))] (mapcat #(let [h (update % :cost + stays)] (if-let [other (when (contains? (:models state) (:id h)) (another state habits read (price (:id h)) h))] [h other] [h])) (moved state habits read h action)))) hypotheses))
        there (elsewhere state read best (if (seq here) (cost (leaves best action)) 0.0) action)
        hs (best-first (concat here there) (:steps state) (when (seq here) (:room config))) least (double (:cost (first hs)))]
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
        again (fn [[known out] {:keys [path] :as h}]
                (let [was (:id h) is (cond (not (contains? models was)) (if (<= (long next) (long was)) (+ (long was) more) was)
                                           (= id was) (or (some (fn [i] (when (some #(contains? (get-in now [:models i :places]) (:at %)) path) i)) (cons id (range next (:next now)))) id)
                                           :else was)
                      base (or (known is) (assoc blank :frame (:frame (:model h)))) h (assoc h :id is :model (drawn base [path]))]
                  [(assoc known is (update (:model h) :visits inc)) (conj out h)]))]
    (assoc now :hypotheses (mapv (fn [h] (let [[_ all] (reduce again [(:models now) []] (conj (:ended h []) h))] (cond-> (peek all) (:ended h) (assoc :ended (pop all))))) (:hypotheses now)))))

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
  [{:keys [models moves turns turned past] :as state} id]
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
            again (fn [h] (let [h (if (mine? h) (there h) h)] (if (= known (:id h)) (assoc h :model (drawn (models known) [(:path h)])) h)))]
        (assoc state :past past :models models :turned (reduce (fn [m v] (update m (:turn (there v)) (fnil inc 0))) turned (remove :known? mine))
               :hypotheses (mapv #(cond-> (again %) (:ended %) (update :ended (partial mapv again))) (:hypotheses state)))))))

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
            again (fn [now] (fn [h] (if (ids (:id h)) (let [h (there h)] (assoc h :model (drawn (now (:id h)) [(:path h)]))) h)))
            now (reduce (fn [m id] (assoc m id (drawn (assoc blank :frame to :visits (get-in models [id :visits])) (map :path (map there (filter #(and (= id (:id %)) (not (:open? %))) all-visits)))))) models ids)]
        (recur (cond-> (assoc state :models now :past (mapv there past)
                              :turned (reduce (fn [m v] (-> m (update (:turn v) dec) (update (:turn (there v)) (fnil inc 0)))) turned (filter #(and (ids (:id %)) (:known? %)) past))
                              :hypotheses (mapv #(cond-> ((again now) %) (:ended %) (update :ended (partial mapv (again now)))) (:hypotheses state)))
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
        ;; What is taken for one thing at first may be two, so how actions move
        ;; is only judged once the visits are sorted out as well
        best (least (for [moves (distinct (if moves (cons moves found) found))
                          :let [firm (:firm (least (map #(view moves %) [[n n] [0 0]])))]]
                      (sorted-out (in-one-frame (least (map #(view moves %) (if (= [0 0] firm) [[n n] [n 0] [0 0]] [[n n] [n 0]])))))))]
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
  [{:keys [hypotheses moves looks models past] :as state} action]
  (let [habits (habits state) {:keys [change changes] :as sure} (peek habits) change (double change) changes (double changes) best (first hypotheses)
        leaves (leaving (update state :past into (:ended best)))
        shows (fn [votes [names was came told object] w]
                (let [w (double w) n (double (reduce + 0 (vals names))) times (double (reduce + 0 (vals came))) of (fn [votes counts n w] (reduce (fn [v [look c]] (update v look (fnil + 0.0) (* (double w) (/ (double c) (double n))))) votes counts))]
                  (cond (zero? n) (reduce (fn [v [look p]] (update v look (fnil + 0.0) (* w (double p)))) (update votes :unseen + (* w (- 1.0 (double (reduce + 0.0 (vals told)))))) told)
                        was (let [usual (/ changes (+ times changes))]
                              (let [unlike (* usual (- 1.0 (double (reduce + 0.0 (vals object)))))] (-> (reduce-kv (fn [v look p] (update v look (fnil + 0.0) (* w usual (double p)))) votes object) (of came (+ times changes) w) (update was (fnil + 0.0) (* w unlike (- 1.0 change))) (of names n (* w unlike change)))))
                        :else (of votes names (inc n) w))))
        votes (reduce (fn [votes {:keys [turn at look model cost] :as h}]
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

(defn outline [{:keys [models next hypotheses moves turns log]}]
  {:things (count models) :places (sort (map (comp count :places) (vals models))) :moves moves :turns (count turns) :steps (count log)})
