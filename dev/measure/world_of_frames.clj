;; signs|doors SEED EPISODES : the world as nothing but frames, in the small (#166).
;; A frame is a table: what came at a place, {row {outcome times}}. What was lived is cut into pieces, each a table as
;; well: a visit to a room, or all that a place showed while the agent stayed. The same function files both.
;; One question for each piece: in which frame is it least surprising, or in a new one? So frames are made, joined, split
;; and forgotten by the same comparison. Looks and moves are given here.
(require '[holon.rng :as rng] '[holon.bench.learning :as l])
(let [[what seed episodes] *command-line-args* seed (parse-long seed) episodes (parse-long episodes) r (rng/make-rng (+ 7 seed))
      ;; ---------------------------------------------------------------- the one mechanism
      add (fn [m rows sign] (reduce-kv (fn [m row outs] (let [now (reduce-kv (fn [o k n] (let [c (+ (long (get o k 0)) (* (long sign) (long n)))] (if (zero? c) (dissoc o k) (assoc o k c)))) (get m row {}) outs)] (if (empty? now) (dissoc m row) (assoc m row now)))) m rows))
      moved-by (fn [rows shift] (if shift (update-keys rows (fn [[at & more]] (into [(mapv + at shift)] more))) rows))
      ;; surprise of the piece, coming of the frame. `doubt` is how much a first time still leaves open
      surprise (fn [frame rows kinds doubt]
                 (reduce-kv (fn [sum row outs]
                              (let [known (get frame row {}) base (/ (double doubt) (double (kinds row)))
                                    [sum n] (reduce-kv (fn [[sum n] k times]
                                                         (loop [i 0 sum (double sum) n (long n)] (if (= i times) [sum n] (recur (inc i) (- sum (Math/log (/ (+ (double (get known k 0)) i base) (+ n (double doubt))))) (inc n)))))
                                                       [sum (reduce + 0 (vals known))] outs)] sum)) 0.0 rows))
      ;; ways to lay a piece on a frame: where what it shows fits
      ways (fn [frame rows] (if (some (fn [[_ s]] (= s :shows)) (keys rows))
                              (let [show (fn [m] (for [[[at s] outs] m :when (= s :shows)] [at (key (apply max-key val outs))])) there (group-by second (show frame))]
                                (map first (take 4 (sort-by (comp - val) (frequencies (for [[at look] (show rows) [to _] (there look)] (mapv - to at)))))))
                              ;; without coordinates they have to share a place, as what no way connects is not one frame
                              (let [on (fn [m] (into #{} (mapcat (fn [[[look _] outs]] (cons look (keys outs)))) m)) mine (on rows)] (when (some mine (on frame)) [nil]))))
      file (fn [pieces kinds]
             (let [best (fn [frames rows doubt all]
                          (apply min-key first
                                 (cons [(+ (double (surprise {} rows kinds doubt)) (Math/log (inc (double all)))) :new nil]
                                       (for [[id {:keys [table size]}] frames w (ways table rows)]
                                         [(+ (double (surprise table (moved-by rows w) kinds doubt)) (Math/log (/ (inc (double all)) (double size))) (if w (Math/log (count (into #{} (map first) (keys table)))) 0.0)) id w]))))
                   put (fn [[frames where next] i rows doubt]
                         (let [[_ id w] (best frames rows doubt (reduce + 0 (map :size (vals frames)))) id' (if (= id :new) next id)]
                           [(-> frames (update-in [id' :table] add (moved-by rows w) 1) (update-in [id' :size] (fnil inc 0))) (assoc where i [id' w]) (if (= id :new) (inc next) next)]))
                   take-out (fn [[frames where next] i rows] (let [[id w] (where i)] [(if (= 1 (get-in frames [id :size])) (dissoc frames id) (-> frames (update-in [id :table] add (moved-by rows w) -1) (update-in [id :size] dec))) (dissoc where i) next]))
                   total (fn [[frames where _] doubt] (+ (reduce + 0.0 (map (fn [{:keys [table]}] (surprise {} table kinds doubt)) (vals frames)))
                                                         (first (reduce (fn [[sum n seen] i] (let [id (first (where i)) c (get seen id 0)] [(+ (double sum) (Math/log (/ (inc (double n)) (if (zero? c) 1.0 (double c))))) (inc n) (assoc seen id (inc c))])) [0.0 0 {}] (range (count pieces))))))
                   once (fn [state doubt] (reduce (fn [state i] (let [rows (pieces i)] (put (take-out state i rows) i rows doubt))) state (range (count pieces))))
                   ;; a whole frame is a piece as well: laid on another one if that is less surprising
                   joined (fn [state doubt]
                            (let [[frames where next] state now (total state doubt)
                                  tries (for [[a {:keys [table]}] frames [b fb] frames :when (not= a b) w (ways (:table fb) table)
                                              :let [s [(-> frames (dissoc a) (update-in [b :table] add (moved-by table w) 1) (update-in [b :size] + (get-in frames [a :size])))
                                                       (update-vals where (fn [[id v]] (if (= id a) [b (if v (mapv + v w) v)] [id v]))) next]]] [(total s doubt) s])]
                              (if-let [[c s] (when (seq tries) (apply min-key first tries))] (if (< (double c) (- (double now) 1.0e-9)) (recur s doubt) state) state)))
                   doubts [1.0 0.3 0.1 0.03 0.01] start (reduce (fn [state i] (put state i (pieces i) 1.0)) [{} {} 0] (range (count pieces)))]
               (loop [state start doubt 1.0 cost (total start 1.0) n 0]
                 (let [s (joined (once state doubt) doubt) d (apply min-key #(total s %) doubts) c (total s d)]
                   (if (or (= n 12) (>= (double c) (- (double cost) 1.0e-9))) [state doubt cost] (recur s d c (inc n)))))))
      tally (fn [entries] (reduce (fn [m [row out]] (update-in m [row out] (fnil inc 0))) {} entries))
      ;; ---------------------------------------------------------------- lived in a world: [[place look signal place look] ...] per episode
      doors? (= what "doors") world (when-not doors? ((get l/seeded-worlds :signpost) seed :mixed? true)) draw @(ns-resolve 'holon.bench.learning 'draw)
      walk {0 [1 0] 1 [-1 0] 2 [0 1] 3 [0 -1]} door {[2 0] [0 :left] [3 0] [0 :right] [2 2] [1 :left] [3 2] [1 :right]}
      see (if doors? (fn [{:keys [at open on?]}] (cond (door at) (let [[d side] (door at)] [side (if (open d) :open :shut)]) (= at [0 3]) [:switch on?] (= at [5 3]) [:left :shut] :else [:plain at])) (:picture world))
      go (if doors? (fn [{:keys [at open] :as w} s]
                      (if (= s 4) (cond (door at) (update w :open #(let [d (first (door at))] (if (% d) (disj % d) (conj % d)))) (= at [0 3]) (update w :on? not) :else w)
                          (let [to (mapv + at (walk s)) across? (not= (< (first at) 3) (< (first to) 3))]
                            (if (and (<= 0 (first to) 5) (<= 0 (second to) 3) (or (not across?) (and (door at) (door to) (open (first (door at)))))) (assoc w :at to) w))))
             (fn [w s] (:state ((:move world) w s))))
      spot (if doors? :at second) signals (if doors? 5 4)
      begin (fn [k] (if doors? {:at [(rng/next-int! r 6) (rng/next-int! r 4)] :open (into #{} (filter (fn [_] (zero? (rng/next-int! r 2)))) [0 1]) :on? false} ((:start world) (draw seed k 1024))))
      lived (vec (for [k (range episodes)] (loop [n 0 w (begin k) out []] (if (= n 21) out (let [s (rng/next-int! r signals) w' (go w s)] (recur (inc n) w' (conj out [(spot w) (see w) s (spot w') (see w')])))))))
      looks (count (into #{} (mapcat (fn [e] (cons (second (first e)) (map peek e)))) lived))
      visit (fn [e] (let [o (first (first e)) rel #(mapv - % o)] (tally (cons [[(rel o) :shows] (second (first e))] (mapcat (fn [[from _ s to shown]] (cond-> [[[(rel from) s] (= from to)]] (not= from to) (conj [[(rel to) :shows] shown]))) e)))))
      kinds (fn [[_ s]] (if (= s :shows) looks 2))
      [[rooms where _] doubt cost] (file (mapv visit lived) kinds)
      say (fn [& xs] (apply println "WF" what seed episodes xs))]
  (say "visits filed in" (count rooms) "frames" (sort (map :size (vals rooms))) "doubt" doubt "nats" (Math/round (double cost)))
  ;; the next level by the same function: a piece is what a place showed while the agent stayed there
  (let [at-frame (fn [k p] (let [[id w] (where k)] [id (mapv + (mapv - p (first (first (lived k)))) (or w (mapv (constantly 0) p)))]))
        stays (reduce (fn [m [k e]] (reduce (fn [m [from look s to shown]] (if (= from to) (update m (at-frame k to) (fnil conj []) [to [[look s] shown]]) m)) m e)) {} (map-indexed vector lived))
        places (vec (keys stays)) pieces (mapv (fn [p] (tally (map second (stays p)))) places) [[frames at _] doubt cost] (file pieces (constantly looks))
        name-of (fn [i] (first (first (stays (places i))))) found (group-by #(first (at %)) (range (count places)))]
    (say "what stands at places:" (count places) "places," (count frames) "frames, doubt" doubt)
    (doseq [[id is] found :let [table (:table (frames id)) shows (into #{} (mapcat (fn [[[look _] outs]] (cons look (keys outs)))) table)] :when (or (< 1 (count shows)) (< 1 (count is)))] (say "  frame with places" shows "stands at" (sort (map name-of is))))
    ;; one frame may be seen from several places: then what was last seen of it, from any of them, tells what will be seen
    (let [came (mapv (fn [k] (let [e (lived k)] (into [[(at-frame k (first (first e))) (second (first e)) nil]] (map (fn [[from look s to shown]] [(at-frame k to) shown (when (= from to) s)])) e))) (range episodes))
          all (vec (distinct (map first (apply concat came))))
          cost (fn [one doubt] (let [sum (volatile! 0.0) rows (volatile! {})]
                                 (doseq [e came] (loop [[[at look s] & more] e last {}]
                                                   (when at (let [k [at (get last (one at)) s] row (get @rows k {}) n (reduce + 0 (vals row))]
                                                              (vswap! sum - (Math/log (/ (+ (double (get row look 0)) (/ doubt looks)) (+ n doubt)))) (vswap! rows assoc-in [k look] (inc (long (get row look 0))))
                                                              (recur more (assoc last (one at) [at look])))))) @sum))
          showed (reduce (fn [m [at look]] (update m at (fnil conj #{}) look)) {} (apply concat came)) may (filter #(< 1 (count (showed %))) all)
          paid (fn [one doubt] (+ (double (cost one doubt)) (* (Math/log (count all)) (count (remove (fn [[a b]] (= a b)) one)))))
          apart (zipmap all all) best (fn [one] (apply min-key first (map (fn [d] [(paid one d) d]) [1.0 0.3 0.1 0.03 0.01])))
          [one [c d]] (loop [one apart [c d] (best apart)]
                        (let [tries (for [a may b may :when (neg? (compare (one a) (one b)))] (update-vals one #(if (= % (one b)) (one a) %))) more (when (seq tries) (apply min-key #(first (second %)) (map (fn [o] [o (best o)]) tries)))]
                          (if (and more (< (first (second more)) (- c 1.0e-9))) (recur (first more) (second more)) [one [c d]])))]
      (say "seen from several places: nats" (Math/round (first (best apart))) "->" (Math/round c) (map (fn [[_ ps]] (map (fn [p] [(second p) (showed p)]) ps)) (filter #(< 1 (count (val %))) (group-by one all)))))))
