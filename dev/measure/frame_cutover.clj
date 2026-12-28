;; WORLD SEED [MOMENTS] : the planner on the old map (frame_plan) against the one on places (place_plan), a line of EDN for
;; each run. Others are `check`, which holds the measures against numbers worked out by hand, `summary FILE ..`, a table of
;; such lines, `compare FILE FILE`, what differs between those of two versions, `why WORLD SEED MOMENTS TOUR`, what both
;; think at each place of a tour, and `worlds`, which lists them.
;;
;; Both learn from the same walk and set out from the same places for the same goal, and both are asked the same. At each
;; moment of the walk: what comes of the signal that is given next. At each place of a shortest way to the goal, on which
;; they are led: which signal to give. After that each goes its own way from where the tour begins.
;;
;; `frames` goes through all again whenever it has twice as much, at 16, 32, 64 and 128 moments. There are 128 if not told
;; otherwise, so both are asked right after that. With 96 it was done at 64 for the last time.
;;
;; arrived     tours that end at the goal, within four times the shortest way and four steps
;; steps       taken on those, to what the shortest ways take
;; right       choices that lead nearer to the goal, of those that were asked for. `lost`: what a choice costs more than the
;;             best one, in nats, for who knows all. `off`: how far the scores of all signals are from the true ones
;; evidence    log probability of what came, nats a moment. What a path leaves open is spread evenly over all looks there
;;             are, and one time in a hundred anything may come. `ruled out`: what came was given no chance at all
;; gap         how much of what was said was said with the wrong certainty: of all that was said to come with some
;;             probability, by tenths, how much more or less often it came, summed up, a moment. Also as a table
;; terms       of the expected free energy, means over all signals at all places where both were asked and had an answer.
;;             `follows` is what comes after the first step, discounted
;; left out    how much of what may come the new one says it did not look at or was not told of, at the most
;; counted     transitions that are held as evidence, of those that were given
;; silent      moments of the walk at which nothing was foretold. `blind`: steps of a tour that were taken at random, as
;;             there was no map to go by
;; twice       whether all of it comes out the same if it is done again
;; ms          of the processor, not by the clock, for a moment to learn from and for a decision, the mean and the longest
;;
;; Neither explores: what is left to learn has no weight, as the engine does not tell it yet. It does not tell outcomes
;; either, see `with-outcomes`. So places that look the same but do something else are not among the worlds.
;;
;; EXPECTED, written after runs with the seeds 1 to 3, before the first with 31 to 35, for 128 moments:
;; 1 the new one arrives on all tours, and by the shortest way where nothing slips. The old one arrives on nine of ten, with
;;   ways that are longer by less than a tenth in rooms and by a fifth or more in algebra.
;; 2 what comes is more likely by the new one in all eight worlds, by most in the first quarter, where the old one has no map
;;   yet. On a grid the two are within 0.1 nats a moment in the last quarter.
;; 3 of what the old one says to come with 0.9 or more, less than 0.9 comes in algebra. By the new one it is within 0.05.
;; 4 the new one counts each transition once. The old one loses some, less than one in twenty.
;; 5 the scores of both are too high by more than a nat, as what is open to them is open for ever. The choice hardly
;;   depends on that. In algebra the old one is further off.
;; 6 the new one takes two to five times as long to learn from a moment and ten times as long to decide.
;;
;; WHAT CAME OF IT with the seeds 31 to 35 and the engine at ad3c1c1, 200 tours, with 128 moments if not told otherwise. With the
;; engine at 038e6ed all tours were the same, and so were all but two of the 1050 choices. Only the times were others:
;; 1 the new one arrived on all 200, the old one on 192. Without slips the ways of the new one are longer than the shortest ones
;;   by 2 in a hundred in rooms and by 3 in algebra, and those of the old one by 6 and by 23. With 96 moments the new one arrived
;;   on 199 and the old one on 174. There the ways of the new one are longer by 22 and by 25, those of the old one by 11 and 52.
;; 2 so it is in 38 of 40 runs, and in 39 with 96. On `tiles` the old one is ahead in the last quarter, by 0.26 nats a moment.
;; 3 so it is. Of what was said to come with 0.98 on average, 0.80 came by the old one in algebra and 0.95 by the new one. In
;;   rooms it was 0.88 and 0.97.
;; 4 so it is.
;; 5 not for the new one where each place has a look of its own, there its scores are off by 0.1 to 0.2. Else they are by 0.8 to
;;   5.8, and those of the old one by 1.8 to 9.4.
;; 6 two to ten times as long to learn, and three to fifteen times to decide, 0.12 s for 0.02. The longest moment takes 8 to 57
;;   seconds. That is when it goes through all again.
;; Left out was 0.0 to 0.2 on `ring`, `slip-ring` and `residues`, and 0.5 to 0.8 on the others.
;; That was the planner that looked at 64 situations, however many it took. Since fe2e644 it stops by itself, with 128 at the
;; most. The runs with the seeds 31 to 33 and 128 moments were done again with that one and the engine at 102013d. All 120 tours
;; were the same, and in each run as many of the 315 choices were right. The scores of the new one are off by 1.4 for 1.1, as it
;; goes no further once the choice is settled. A decision takes 0.11 s for 0.13: 0.03 to 0.08 on `ring`, `slip-ring` and `tiles`,
;; and 0.28 for 0.12 on `slip-residues`, where it uses up the budget.
;; Where one of them does badly:
;; - `why tiles 31 96 0`: four looks for eleven places. The new one has held 2 or 3 places for the 12 since it went through all
;;   again at 64, and expects the goal next to [0 1] with 0.78. It takes 14 steps for 4. At 128 it holds all 12. A wrong map stays
;;   that long, however often something else comes than was foretold. The old one takes the shortest way here.
;; - `why squares 31 128 3`: nobody gave :before at 1 on the walk, which leads to 0, the goal. The new one leaves open what
;;   comes of it, with 0.89, and goes 2, 4, 5, 10, 0 by steps that it knows. The old one holds that signal for the same shift
;;   everywhere and is sure.
;; - `why hall 33 128 2`: nobody went from [1 2] to [0 2], the goal. The old one expects that with 0.77, and else to be at an
;;   average place for good, which is nearly as bad as never to get there. So it goes round, 5 steps for 3. The new one expects
;;   it with 0.66, and else mostly to stay where it is, which costs a step.
;; - `why residues 31 128 0`: doubling is no shift. The old one mixes up 3 and 8, and never gets to 3 from there.
;; - `why squares 34 128 0`: on the map of the old one no way leads to 0. All that it may do comes to 33.6, and it never arrives.
(require '[clojure.edn :as edn] '[clojure.java.shell :as shell] '[clojure.string :as str] '[clojure.test :as t :refer [deftest is testing]]
         '[holon.agent.efe :as efe] '[holon.agent.efe-math :as efe-math] '[holon.agent.frame-plan :as frame-plan] '[holon.agent.place-plan :as place-plan]
         '[holon.columns.atlas :as atlas] '[holon.columns.frame-api :as frames] '[holon.columns.looks :as looks] '[holon.columns.models :as models]
         '[holon.columns.walks :as walks] '[holon.region.belief :as belief] '[holon.rng :as rng])

(def preferences [0.0 1.5])
(def options (merge {:preferences preferences} efe-math/no-parameter-learning))

(defn sum [xs] (reduce + 0.0 xs))
(defn mean [xs] (when (seq xs) (/ (sum xs) (count xs))))

;; ------------------------------------------------------------------- worlds

(defn cells [w h] (set (for [x (range w) y (range h)] [x y])))
(defn within "Steps between open cells. All others are walls." [open]
  (fn [at signal] (let [to (mapv + at ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} signal))] (if (open to) to at))))
(defn modulo [n] (fn [x signal] (mod (case signal :next (inc x) :double (* 2 x) :before (dec x)) n)))
(defn dividing "Between the divisors of n." [n]
  (fn [x signal] (let [to (case signal :double (* 2 x) :halve (/ x 2) :triple (* 3 x) :third (/ x 3))] (if (and (integer? to) (zero? (mod n to))) to x))))

(def worlds
  "Each kind in rooms and in algebra. What is seen of a place is the place itself if `:see` does not tell. `:slips` is how
  often a signal does nothing."
  (let [ring {:domain "rooms" :from [0 0] :signals [:a :b :c :d] :leads (within (disj (cells 3 3) [1 1]))}
        residues {:domain "algebra" :from 1 :signals [:next :double :before] :leads (modulo 9)}]
    {"ring" (assoc ring :kind "own looks") "residues" (assoc residues :kind "own looks")
     "hall" {:kind "grid" :domain "rooms" :from [0 0] :signals [:a :b :c :d] :leads (within (cells 4 4))}
     "divisors" {:kind "grid" :domain "algebra" :from 1 :signals [:double :halve :triple :third] :leads (dividing 72)}
     "tiles" {:kind "shared looks" :domain "rooms" :from [0 0] :signals [:a :b :c :d] :leads (within (cells 4 3))
              :see (fn [[x y :as at]] (if (= [3 2] at) :lamp (mod (+ x (* 2 y)) 4)))}
     "squares" {:kind "shared looks" :domain "algebra" :from 1 :signals [:next :double :before] :leads (modulo 11) :see #(mod (* % %) 11)}
     "slip-ring" (assoc ring :kind "slips" :slips 0.1) "slip-residues" (assoc residues :kind "slips" :slips 0.1)}))

(def held-out "Seeds that nobody looks at before the end." #{21 22 23})

(defn sensed "What is sensed at a place." [{:keys [see] :or {see identity}} at] (walks/pattern (see at)))

(defn places "All that can be reached, in the order in which it is found." [{:keys [from signals leads]}]
  (loop [front [from] found [from]]
    (if (empty? front) found
        (let [on (vec (distinct (remove (set found) (for [at front signal signals] (leads at signal)))))] (recur on (into found on))))))

(defn far "How many steps it is at least to the goal, {place steps}." [{:keys [signals leads] :as world} goal]
  (let [all (places world)]
    (loop [n 1 found {goal 0}]
      (let [more (filterv (fn [at] (and (not (found at)) (some #(= (dec n) (found (leads at %))) signals))) all)]
        (if (empty? more) found (recur (inc n) (into found (map #(vector % n)) more)))))))

(defn shortest "The signals of a shortest way." [{:keys [signals leads] :as world} from to]
  (let [to-go (far world to)]
    (loop [at from way []]
      (if (= at to) way
          (let [signal (first (filter #(= (dec (to-go at)) (to-go (leads at %))) signals))] (recur (leads at signal) (conj way signal)))))))

(defn along "What one meets if signals are given one after the other, [[signal place] ..]." [{:keys [leads]} from signals]
  (rest (reductions (fn [[_ at] signal] [signal (leads at signal)]) [nil from] signals)))

(def gamma efe-math/default-gamma)
(def costs "What it costs to come to any place and to the goal, by the preferences." (let [all (Math/log (sum (map #(Math/exp %) preferences)))] (mapv #(- all %) preferences)))

(defn truth
  "What each signal comes to at each place for who knows all, {[place signal] nats}: what coming there costs and all that
  follows, if the best is done from then on."
  [{:keys [signals leads slips] :or {slips 0.0} :as world} goal]
  (let [all (places world)
        comes (fn [value at signal]
                (let [worth (fn [to] (+ (nth costs (if (= goal to) 1 0)) (* gamma (value to))))] (+ (* (- 1.0 slips) (worth (leads at signal))) (* slips (worth at)))))]
    (loop [value (zipmap all (repeat 0.0)) n 0]
      (if (= n 1000)
        (into {} (for [at all signal signals] [[at signal] (comes value at signal)]))
        (recur (into {} (map (fn [at] [at (reduce min (map #(comes value at %) signals))])) all) (inc n))))))

(defn given
  "What both are asked in a world by a seed: the walk to learn from, a goal that the agent was at and that looks like
  nothing else, and five tours to it from places that are not next to it. What slips on a tour and what one does who has
  nothing to go by is settled before, step by step, so it is the same for both."
  [{:keys [signals leads slips see] :or {see identity} :as world} seed moments]
  (when (held-out seed) (throw (ex-info "This seed is held out" {:seed seed})))
  (let [r (rng/make-rng (+ 5000 seed)) pick (fn [xs] (nth (vec xs) (rng/next-int! r (count xs)))) slip? (fn [] (< (rng/next-double! r) (or slips 0.0)))
        walk (walks/wandered (cond-> world slips (assoc :leads (fn [at signal] (if (slip?) at (leads at signal))))) seed moments)
        looks (frequencies (map see (places world))) met (vec (distinct (map second walk)))
        goal (pick (filter #(= 1 (looks (see %))) met)) to-go (far world goal) starts (filterv #(<= 2 (to-go %)) met)]
    {:walk walk :goal goal
     :tours (vec (for [from (take 5 (cycle (map starts (rng/permutation r (count starts))))) :let [limit (+ 4 (* 4 (to-go from)))]]
                   {:from from :approach (vec (along world (second (peek walk)) (shortest world (second (peek walk)) from))) :limit limit
                    :slips (vec (repeatedly limit slip?)) :blind (vec (repeatedly limit #(pick signals)))}))}))

;; ----------------------------------------------------------------- the paths

;; A path is what it knows at first, `:nothing`, how it learns, `:observe`, what it says comes of a signal, `:foretell`
;; {:told {sensed p} :unknown p}, what it does, `:decide` {:chosen signal :efes {signal nats} :terms {signal {term nats}}},
;; both nil as long as it has no map, and what it holds as evidence, `:counted`

(defn on-the-map
  "What the old map tells of a signal, as its planner takes it. What was never tried and what leads off the map is open."
  [{:keys [here places sensed] :as chart} signal]
  (when chart
    (let [groups (update-vals (#'frame-plan/split {:places places :look-at #(:sensed (places %))} here sensed signal true) (comp sum vals))]
      {:told (into {} (remove (comp keyword? key)) groups) :unknown (sum (map val (filter (comp keyword? key) groups)))})))

(defn- transitions
  "How many transitions the old map counts, within the things it knows and from one to another."
  [{:keys [hypotheses models moves] :as known}]
  (let [here (first hypotheses) things (cond-> models here (assoc (:id here) (:model here)))]
    (+ (reduce + (for [{:keys [links]} (vals things) [[_ _ signal] outs] links :when signal n (vals outs)] n))
       (reduce + (for [outs (vals (when moves (:ways (models/known known)))) n (vals outs)] n)))))

(defn old-path
  "`models` finds out where the agent is, `atlas` makes a map of that, and `frame_plan` counts what came with each look and
  looks ahead on the map."
  [{:keys [signals]}]
  (let [model (belief/make-action-model {:actions (count signals) :states 1 :outcomes (count preferences)})]
    {:nothing {:known models/nothing :outcomes (frame-plan/make-outcomes)}
     :observe (fn [state {:keys [signal sensed outcome]}]
                (cond-> (update state :known models/observe signal sensed true) signal (update :outcomes frame-plan/observe sensed outcome)))
     :foretell (fn [{:keys [known]} signal] (on-the-map (atlas/chart known) signal))
     :decide (fn [{:keys [known outcomes]}]
               (when-let [outlook (frame-plan/outlook outcomes (atlas/chart known) model options (zipmap signals (range)))]
                 (let [{:keys [chosen efes candidate-scores]} (efe/select-action model (assoc options :state 0 :outlook outlook))]
                   {:chosen (nth signals chosen) :efes (update-keys efes signals) :terms (update-vals (update-keys candidate-scores signals) :terms)})))
     :counted (fn [{:keys [known]}] {:kept (dec (count (:log known))) :counted (transitions known)})}))

(defn with-outcomes
  "The step of the engine, telling what comes of it: `wanted` tells of a hypothesis how likely that is what is wanted. The
  engine does not tell outcomes yet. Once it does, this can be taken out."
  [wanted step]
  (fn [state belief signal budget]
    (update (step state belief signal budget) :hypotheses
            (partial mapv (fn [{:keys [place] :as hypothesis}]
                            (cond-> hypothesis place (assoc :outcome-dist (let [p (wanted hypothesis)] {:outcome {0 (- 1.0 p) 1 p}}))))))))

(defn by-looks
  "What hypotheses tell of what is shown, `pattern` being what each look is like. What was never met and what nothing is
  known of is open."
  [hypotheses pattern]
  (let [all (reduce (fn [all [look p]] (update all look (fnil + 0.0) p)) {} (for [{:keys [weight features]} hypotheses [look p] (:look features {:other 1.0})] [look (* weight p)]))]
    {:told (update-keys (dissoc all :other) pattern) :unknown (get all :other 0.0)}))

(defn- filed
  "How many transitions the engine has filed by its likeliest reading, and of how many changes more than one rule tells."
  [known]
  (let [{:keys [reading]} (apply max-key :weight (filter :place (frames/place-belief known))) steps (frames/steps known reading (range 1 (count (:log known))))
        told (frequencies (for [place (distinct (map :from steps)) rules [frames/feature-rules frames/guarded-links] {:keys [readings]} (rules known place) moment (:provenance (readings reading))] moment))]
    {:kept (dec (count (:log known))) :counted (count steps) :changes (count told) :twice (count (filter #(< 1 (val %)) told))}))

(defn- wanted-look
  "The look by which the engine goes for what was sensed where it is good to be. It is asked each time, as the engine numbers
  the looks anew when it goes through all again."
  [{:keys [known wanted]}]
  (when wanted (looks/recognize (get-in known [:senses :look]) wanted)))

(defn- wanted-there
  "How likely what is wanted comes with a hypothesis: at a place where it came before, as likely as that shows what was
  shown with it. It takes both, as there may be one place for all if the look alone tells what a signal does. Places have
  other names by each reading, so where the agent was at the moments when it `came` is asked by that of the hypothesis."
  [{:keys [known came] :as state}]
  (let [look (wanted-look state) places (memoize (fn [reading] (into #{} (map #(frames/place-ref known reading %)) came)))]
    (fn [{:keys [place reading features]}] (if (contains? (places (subvec reading 0 3)) place) (get-in features [:look look] 0.0) 0.0))))

(defn new-path
  "`frames` learns and foretells, and `place_plan` looks ahead on that. What may have changed out of sight is weighed once
  for all that is asked at a moment."
  [{:keys [signals]}]
  {:nothing {:known frames/nothing}
   :observe (fn [state {:keys [signal sensed outcome]}]
              (let [{:keys [known] :as state} (assoc state :known (:state (frames/observe-transition (:known state) {:signal signal :shows {:look sensed}} {})))]
                (cond-> state (= 1 outcome) (-> (assoc :wanted sensed) (update :came (fnil conj []) (dec (count (:log known))))))))
   :foretell (fn [{:keys [known]} signal]
               (let [known (frames/in-thought known)] (by-looks (:hypotheses (frames/generative-step known (frames/place-belief known) signal {})) #(looks/pattern (get-in known [:senses :look]) %))))
   :decide (fn [state]
             (let [{:keys [known] :as state} (update state :known frames/in-thought)
                   {:keys [chosen efes candidate-scores left-out]} (place-plan/rollout known (frames/place-belief known) signals (assoc options :step (with-outcomes (wanted-there state) frames/generative-step)))]
               {:chosen chosen :efes efes :terms (update-vals candidate-scores :terms) :left-out left-out}))
   :counted (fn [{:keys [known]}] (filed known))})

;; -------------------------------------------------------------- the measures

(defn noted
  "What is kept of something foretold once it came: how likely it was taken to be, `:p`, and all that was said with whether
  it was so, `:claims`. That it is none of those told of was said as well. Who told nothing claims nothing."
  [{:keys [told unknown] :or {unknown 1.0}} came looks]
  (let [all (+ (sum (vals told)) unknown)]
    (when-not (< (abs (- 1.0 all)) 1.0e-6) (throw (ex-info "What is foretold does not add up to one" {:all all})))
    {:p (+ (get told came 0.0) (/ unknown looks))
     :claims (when (seq told) (cond-> (mapv (fn [[look p]] [p (= look came)]) told) (pos? unknown) (conj [unknown (not (contains? told came))])))}))

(defn- worked "What this thread has worked by now, in ns. Neither path has others." [] (.getCurrentThreadCpuTime (java.lang.management.ManagementFactory/getThreadMXBean)))
(defn- timed "A path that notes how long it works, {what [ns ..]}." [path clock]
  (let [on (fn [what f] (fn [& more] (let [began (worked) result (apply f more)] (swap! clock update what (fnil conj []) (- (worked) began)) result)))]
    (-> path (update :observe #(on :step %)) (update :decide #(on :decision %)))))

(defn told-of "What a path is told once it is somewhere." [world goal [signal at]] {:signal signal :sensed (sensed world at) :outcome (if (= goal at) 1 0)})

(defn- answers
  "All that a path says and does: what it `:foretold` on the walk, what it would do at each place of the shortest ways,
  `:asked`, and how it went on its own `:tours`."
  [{:keys [nothing observe foretell decide counted]} {:keys [leads] :as world} {:keys [walk goal tours]}]
  (let [looks (count (distinct (map #(sensed world %) (places world)))) moment (partial told-of world goal) led (fn [state way] (reduce observe state (map moment way)))
        [state foretold] (reduce (fn [[state foretold] [signal at :as came]] [(observe state (moment came)) (cond-> foretold signal (conj (noted (foretell state signal) (sensed world at) looks)))]) [nothing []] walk)
        begun (mapv #(led state (:approach %)) tours)]
    {:foretold foretold :counted (counted state)
     :asked (vec (mapcat (fn [state {:keys [from]}]
                           (loop [state state at from way (along world from (shortest world from goal)) asked []]
                             (if (empty? way) asked (recur (led state (take 1 way)) (second (first way)) (rest way) (conj asked [at (decide state)])))))
                         begun tours))
     :tours (mapv (fn [state {:keys [from limit slips blind]}]
                    (loop [state state at from n 0 blindly 0]
                      (cond (= at goal) [n blindly]
                            (= n limit) [nil blindly]
                            :else (let [{:keys [chosen]} (decide state) signal (or chosen (nth blind n)) to (if (nth slips n) at (leads at signal))]
                                    (recur (led state [[signal to]]) to (inc n) (cond-> blindly (nil? chosen) inc))))))
                  begun tours)}))

(def slack "How often anything may come, whatever is said." 0.01)
(defn- nats [looks p] (Math/log (+ (* (- 1.0 slack) p) (/ slack looks))))

(defn- by-tenths "[how many were said, how likely, how many came] for each tenth." [claims]
  (reduce (fn [bins [p came?]] (update bins (min 9 (int (* 10 p))) (fn [[n said came]] [(inc n) (+ said p) (cond-> came came? inc)]))) (vec (repeat 10 [0 0.0 0])) claims))

(defn- scored
  "One path by what came and by what is true. The terms are told for the questions that both had an answer to."
  [{:keys [foretold asked counted]} both {:keys [leads signals]} looks to-go true-ones clock]
  (let [answered (filterv peek asked) n (count foretold)
        best (fn [at] (reduce min (map #(true-ones [at %]) signals)))
        long-or-short (fn [what] (let [ms (map #(/ % 1.0e6) (what clock))] [(mean ms) (reduce max 0.0 ms)]))
        terms (for [i both :let [[_ {:keys [efes terms]}] (nth asked i)] signal signals :let [{:keys [total-efe] :as told} (terms signal)]] (assoc told :follows (- (efes signal) total-efe)))]
    {:answered (count answered) :right (count (filter (fn [[at {:keys [chosen]}]] (< (to-go (leads at chosen)) (to-go at))) answered))
     :lost (mean (for [[at {:keys [chosen]}] answered] (- (true-ones [at chosen]) (best at))))
     :off (mean (for [[at {:keys [efes]}] answered signal signals] (abs (- (efes signal) (true-ones [at signal])))))
     :left-out (mean (keep (comp :left-out peek) answered))
     :terms (when (seq terms) (into {} (for [term [:total-efe :follows :pragmatic-cost :risk :ambiguity :info-gain :map-term :cost] :when (some term terms)] [term (mean (map #(get % term 0.0) terms))])))
     :evidence (mapv (fn [quarter] (sum (keep-indexed (fn [i {:keys [p]}] (when (= quarter (quot (* 4 i) n)) (nats looks p))) foretold))) (range 4))
     :ruled-out (count (filter #(zero? (:p %)) foretold)) :silent (count (filter #(empty? (:claims %)) foretold))
     :calibration (by-tenths (mapcat :claims foretold)) :counted counted
     :ms (zipmap [:step :longest-step :decision :longest-decision] (mapcat long-or-short [:step :decision]))}))

(defn paired
  "What two paths make of a world by the same questions, each done twice."
  [{:keys [leads] :as world} {:keys [walk goal tours] :as given} {:keys [old new]}]
  (let [clocks (repeatedly 2 #(atom {})) [old-ones new-ones :as first-time] (mapv #(answers (timed %1 %2) world given) [old new] clocks)
        looks (count (distinct (map #(sensed world %) (places world)))) to-go (far world goal) true-ones (truth world goal)
        choices (map (fn [ones] (mapv (comp :chosen peek) (:asked ones))) first-time) both (filterv (fn [i] (every? #(nth % i) choices)) (range (count (:asked old-ones))))
        score (fn [ones clock] (scored ones both world looks to-go true-ones @clock))]
    {:moments (count (filter first walk)) :places (count (places world)) :looks looks :goal goal
     :tours (mapv (fn [{:keys [from]} [old old-blind] [new new-blind]] {:from from :shortest (to-go from) :old old :new new :old-blind old-blind :new-blind new-blind}) tours (:tours old-ones) (:tours new-ones))
     :questions {:asked (count (:asked old-ones)) :both (count both) :same-choice (count (filter (fn [i] (apply = (map #(nth % i) choices))) both))}
     :same-twice? (= first-time (mapv #(answers % world given) [old new]))
     :old (score old-ones (first clocks)) :new (score new-ones (second clocks))}))

(defn- version "The commit, with a + if something else than that is measured." []
  (let [git (fn [& args] (str/trim (:out (apply shell/sh "git" args))))]
    (cond-> (git "rev-parse" "--short" "HEAD") (seq (git "status" "--porcelain" "--" "src" "test" "dev/measure/frame_cutover.clj")) (str "+"))))

(defn run "One line." [name seed moments]
  (let [{:keys [kind domain] :as world} (or (worlds name) (throw (ex-info "There is no such world" {:world name})))]
    (merge {:world name :kind kind :domain domain :seed seed :version (version)} (paired world (given world seed moments) {:old (old-path world) :new (new-path world)}))))

;; ------------------------------------------------------------- what came of it

(defn- added-up "What one path did in several runs." [lines path]
  (let [ones (map path lines) all (fn [f] (reduce + (map f ones))) moments (reduce + (map :moments lines)) over (fn [x n] (when (pos? n) (/ (double x) n)))
        tours (mapcat :tours lines) arrived (filter path tours) spoken (- moments (all :silent)) bins (apply mapv (fn [& bins] (apply mapv + bins)) (map :calibration ones))
        weighted (fn [k] (when (some k ones) (over (sum (keep #(when (k %) (* (k %) (:answered %))) ones)) (all :answered))))]
    {:tours (count tours) :arrived (count arrived) :steps (over (reduce + (map path arrived)) (reduce + (map :shortest arrived)))
     :blind (reduce + (map #(get % ({:old :old-blind :new :new-blind} path) 0) tours))
     :answered (all :answered) :right (over (all :right) (all :answered)) :lost (weighted :lost) :off (weighted :off) :left-out (weighted :left-out)
     :evidence (over (all #(sum (:evidence %))) moments) :late (over (all #(peek (:evidence %))) (/ moments 4))
     :ruled-out (all :ruled-out) :silent (over (all :silent) moments)
     :calibration bins :gap (over (sum (map (fn [[_ said came]] (abs (- said came))) bins)) spoken)
     :counted (over (all #(:counted (:counted %))) moments)
     :ms (into {} (for [[what how] [[:step mean] [:longest-step #(reduce max %)] [:decision mean] [:longest-decision #(reduce max %)]]] [what (how (map (comp what :ms) ones))]))
     :terms (let [told (keep :terms ones)] (into {} (for [term (distinct (mapcat keys told))] [term (mean (map #(get % term 0.0) told))])))}))

(defn- ahead "In how many runs what came was more likely by this path." [lines path other]
  (count (filter (fn [line] (< (sum (get-in line [other :evidence])) (sum (get-in line [path :evidence])))) lines)))

(defn table "Lines by kind and domain, {kind {domain {:runs :twice :old :new}}}." [lines]
  (update-vals (group-by :kind lines)
               (fn [lines] (update-vals (group-by :domain lines)
                                        (fn [lines] {:runs (count lines) :twice (count (filter :same-twice? lines)) :asked (reduce + (map (comp :asked :questions) lines))
                                                     :same-choice [(reduce + (map (comp :same-choice :questions) lines)) (reduce + (map (comp :both :questions) lines))]
                                                     :old (assoc (added-up lines :old) :ahead (ahead lines :old :new)) :new (assoc (added-up lines :new) :ahead (ahead lines :new :old))})))))

(defn differing
  "What differs between the lines of two versions but for the time and the version itself, [{:world :seed :moments :at path
  :was :is} ..], or `:only` before or after if the other one has no such run."
  [before after]
  (let [key-of (juxt :world :seed :moments) named (fn [k more] (merge (zipmap [:world :seed :moments] k) more)) [before after] (map #(into {} (map (juxt key-of (fn [line] (dissoc line :version)))) %) [before after])
        leaves (fn leaves [path x] (cond (= :ms (peek path)) nil
                                         (and (map? x) (seq x)) (mapcat (fn [[k v]] (leaves (conj path k) v)) x)
                                         (and (vector? x) (seq x)) (mapcat (fn [i v] (leaves (conj path i) v)) (range) x)
                                         :else [[path x]]))]
    (vec (for [k (sort (distinct (concat (keys before) (keys after)))) :let [was (before k) is (after k)]
               found (cond (nil? is) [{:only :before}] (nil? was) [{:only :after}]
                           :else (let [[was is] (map #(into {} (leaves [] %)) [was is])] (for [at (sort-by str (distinct (concat (keys was) (keys is)))) :when (not= (was at) (is at))] {:at at :was (was at) :is (is at)})))]
           (named k found)))))

(defn- shown [x] (cond (nil? x) "-" (integer? x) (str x) (float? x) (format (if (< (abs x) 10) "%.2f" "%.1f") x) :else (str x)))

(defn- summary
  "The table in words: a block for each kind, with both paths in rooms and in algebra, and then how often what was said to
  come with some probability came."
  [lines]
  (println (count lines) "runs, seeds" (str/join " " (sort (distinct (map :seed lines)))) "with" (str/join ", " (sort (distinct (map :moments lines)))) "moments, version" (str/join ", " (distinct (map :version lines))))
  (let [by-kind (table lines) row (fn [title cells] (println (str (format "%-34s" title) (str/join (map #(format "%13s" (shown %)) cells)))))
        kinds (distinct (map :kind lines)) domains ["rooms" "algebra"]]
    (doseq [kind kinds :let [parts (map #(get-in by-kind [kind %]) domains) each (fn [f] (for [part parts path [:old :new]] (some-> (path part) f))) both (fn [f] (mapcat (fn [part] ["" (some-> part f)]) parts))]]
      (println) (row (str kind ", " (str/join " and " (distinct (map :world (filter #(= kind (:kind %)) lines))))) ["rooms old" "new" "algebra old" "new"])
      (row "arrived" (each #(str (:arrived %) "/" (:tours %)))) (row "steps to the shortest" (each :steps)) (row "steps taken blindly" (each :blind))
      (row "right choices" (each :right)) (row "of so many asked" (each :answered)) (row "nats lost by a choice" (each :lost)) (row "scores off by, nats" (each :off)) (row "left out, at the most" (each :left-out))
      (row "log evidence, nats a moment" (each :evidence)) (row "  in the last quarter" (each :late)) (row "  more than the other, runs" (each :ahead)) (row "ruled out what came" (each :ruled-out)) (row "said nothing, share of moments" (each :silent))
      (row "gap between said and came" (each :gap)) (row "transitions counted, share" (each :counted))
      (row "ms to learn from a moment" (each (comp :step :ms))) (row "  the longest" (each (comp :longest-step :ms))) (row "ms a decision" (each (comp :decision :ms))) (row "  the longest" (each (comp :longest-decision :ms)))
      (row "the same choice" (both (fn [{[same of] :same-choice}] (str same "/" of)))) (row "the same if done twice" (both #(str (:twice %) "/" (:runs %))))
      (println "  terms, where both had an answer")
      (doseq [term [:total-efe :follows :pragmatic-cost :risk :ambiguity :info-gain :map-term :cost] :let [cells (each #(get-in % [:terms term]))] :when (some #(and % (not (zero? %))) cells)] (row (str "  " (name term)) cells)))
    (println) (row "said to come with, came" (for [domain domains path ["old" "new"]] (str domain " " path)))
    (doseq [tenth (range 10)]
      (row (str "  " (/ tenth 10.0) " to " (/ (inc tenth) 10.0))
           (for [domain domains path [:old :new] :let [[n said came] (apply mapv + [0 0.0 0] (for [kind kinds :let [bins (get-in by-kind [kind domain path :calibration])] :when bins] (nth bins tenth)))]]
             (if (zero? n) "-" (format "%.2f %.2f" (/ said n) (/ (double came) n))))))))

;; -------------------------------------------------------------------- check

(def small
  "Four places in a row, the second signal leads back. What one is taken for if it is confused is the next one of them."
  {"rooms" {:from [0] :signals [:on :back] :leads (fn [[x] signal] [(case signal :on (min 3 (inc x)) :back (max 0 (dec x)))]) :row [[0] [1] [2] [3]]}
   "algebra" {:from 1 :signals [:double :halve] :leads (fn [x signal] (case signal :double (min 8 (* 2 x)) :halve (max 1 (quot x 2)))) :row [1 2 4 8]}})

(defn by-hand
  "A walk on, on, back, back, back against the wall, and on to the last place, that is the goal. The tours begin at the
  first place and at the second."
  [{:keys [row signals]} & [slips]]
  (let [[on back] signals [a b c d] row at (fn [& ats] (mapv vector (repeat back) ats))]
    {:goal d :walk [[nil a] [on b] [on c] [back b] [back a] [back a] [on b] [on c] [on d]]
     :tours [{:from a :approach (at c b a) :limit 16 :slips (or slips (repeat false)) :blind (repeat on)} {:from b :approach (at c b) :limit 12 :slips (repeat false) :blind (repeat back)}]}))

;; the goal costs ln (1 + e^-1.5) = 0.2014132780 and any other place 1.5 more. Later steps count 0.95 times as much.
;; From the third place on it is the goal in every step: 0.2014132780 / 0.05 = 4.0282655597
;; the second: 1.7014132780 + 0.95 * 4.0282655597 = 5.5282655597, the first: 1.7014132780 + 0.95 * 5.5282655597 = 6.9532655597
(def true-values [6.9532655597 5.5282655597 4.0282655597 4.0282655597])

(defn close? [a b] (and (number? a) (number? b) (< (abs (- a b)) 1.0e-7)))

(defn stub
  "A path that knows the world. `says` tells what it foretells by the place where a signal leads and the one it is confused
  with, and `turns-back?` whether it goes back at some moment."
  [{:keys [row signals leads]} & [{:keys [says turns-back? told] :or {says (fn [right _] {:told {right 1.0} :unknown 0.0}) turns-back? (constantly false) told (atom [])}}]]
  (let [place-of (into {} (map (juxt walks/pattern identity)) row) next-one (zipmap row (rest (cycle row)))]
    {:nothing {:n 0}
     :observe (fn [state {:keys [signal sensed outcome]}] (swap! told conj [signal (place-of sensed) outcome]) {:n (inc (:n state)) :at (place-of sensed)})
     :foretell (fn [{:keys [at]} signal] (let [to (leads at signal)] (says (walks/pattern to) (walks/pattern (next-one to)))))
     :decide (fn [{:keys [at n]}]
               (let [value (zipmap row true-values) of (fn [signal] (+ (if (= (peek row) (leads at signal)) 0.2014132780 1.7014132780) (* 0.95 (value (leads at signal)))))]
                 {:chosen (if (turns-back? n) (second signals) (first signals)) :left-out (/ n 100.0) :efes {(first signals) (+ 0.25 (of (first signals))) (second signals) (- (of (second signals)) 0.75)}
                  :terms {(first signals) {:pragmatic-cost 2.0 :info-gain 0.5 :total-efe 2.0} (second signals) {:pragmatic-cost 1.0 :info-gain 0.0 :total-efe 1.0}}}))
     :counted (fn [{:keys [n]}] {:kept (dec n) :counted (dec n)})}))

(defn silent "A path that never has a map." [] {:nothing 0 :observe (fn [n _] (inc n)) :foretell (constantly nil) :decide (constantly nil) :counted (fn [n] {:kept (dec n) :counted 0})})

(deftest what-is-true-of-a-world
  (doseq [[domain {:keys [row signals] :as world}] small :let [[on back] signals [a b c d] row q (truth world d)]]
    (testing domain
      (is (= row (places world)))
      (is (= (zipmap row [3 2 1 0]) (far world d)))
      (is (= [[on on on] [back back] []] [(shortest world a d) (shortest world c a) (shortest world b b)]))
      (is (every? true? (map #(close? %1 (min (get q [%2 on] 0.0) (get q [%2 back] 0.0))) true-values row)) q)
      (is (close? 8.3070155597 (get q [a back])) "1.7014132780 + 0.95 * 6.9532655597")
      (testing "if one signal in ten does nothing"
        ;; at the goal nothing changes. Before it: v = 0.9 * 4.0282655597 + 0.1 * (1.7014132780 + 0.95 v), so v = 3.7955803315 / 0.905
        (is (close? 4.1940114160 (get (truth (assoc world :slips 0.1) d) [c on])))))))

(deftest what-was-foretold-is-held-against-what-came
  (doseq [[domain {:keys [row]}] small :let [[a b c d] (map walks/pattern row)]]
    (testing domain
      (testing "what is open may be any of the four"
        (is (close? 0.6825 (:p (noted {:told {a 0.62 b 0.13} :unknown 0.25} a 4))) "0.62 + 0.25 / 4")
        (is (close? 0.0625 (:p (noted {:told {a 0.62 b 0.13} :unknown 0.25} c 4))))
        (is (close? 0.25 (:p (noted nil c 4))) "nothing was foretold"))
      (testing "and that it is none of those told of was said as well"
        (is (= #{[0.62 true] [0.13 false] [0.25 false]} (set (:claims (noted {:told {a 0.62 b 0.13} :unknown 0.25} a 4)))))
        (is (= #{[0.62 false] [0.13 false] [0.25 true]} (set (:claims (noted {:told {a 0.62 b 0.13} :unknown 0.25} d 4)))))
        (is (empty? (:claims (noted {:told {} :unknown 1.0} d 4))) "who says nothing is not right")
        (is (empty? (:claims (noted nil d 4)))))
      (is (= {:all 0.75} (try (noted {:told {a 0.5} :unknown 0.25} a 4) (catch Exception e (ex-data e)))) "it has to add up"))))

(deftest what-each-path-tells-is-read-right
  (let [[a b c] (map walks/pattern [:one :two :three]) tells (fn [{:keys [told unknown]} expected open] (and (= (set (keys expected)) (set (keys told))) (every? (fn [[look p]] (close? p (told look))) expected) (close? open unknown)))
        ;; it is at 0 with 0.8, or at 1. Back from 0 is a wall with 0.75, or else 2 is there. On from 0 was never tried, and leads off the map with 0.1
        chart {:here {0 0.8 1 0.2} :sensed a
               :places {0 {:sensed a :next {:on 1 :back 0} :perhaps {:back [2 0.25]} :untried {:on 0.1}} 1 {:sensed b :next {:on :unmapped :back 0}} 2 {:sensed c :next {:on 2 :back 2}}}}]
    (is (tells (on-the-map chart :back) {a 0.8 c 0.2} 0.0) "a: 0.8 * 0.75 + 0.2, c: 0.8 * 0.25")
    (is (tells (on-the-map chart :on) {b 0.72} 0.28) "b: 0.8 * 0.9, open: 0.8 * 0.1 + 0.2")
    (is (nil? (on-the-map nil :on)))
    (is (tells (by-looks [{:place :here :weight 0.5 :features {:look {3 0.9 :other 0.1}}} {:place :there :weight 0.3 :features {:look {4 0.5 3 0.5}}} {:place nil :weight 0.2 :features {}}] {3 a 4 b}) {a 0.6 b 0.15} 0.25)
        "a: 0.45 + 0.15, b: 0.15, open: 0.05 + 0.2")
    (is (tells (by-looks [{:place nil :weight 1.0 :features {}}] {}) {} 1.0))))

(deftest what-is-wanted-is-told-with-what-comes
  (let [step (with-outcomes (comp {:here 0.25 :there 0.0} :place) (fn [_ _ _ _] {:hypotheses [{:place :here} {:place :there} {:place nil}] :complete? false}))]
    (is (= {:hypotheses [{0 0.75 1 0.25} {0 1.0 1 0.0} nil] :complete? false} (update (step nil nil nil nil) :hypotheses (partial mapv (comp :outcome :outcome-dist)))))))

(deftest what-is-wanted-comes-at-the-goal-and-nowhere-else
  ;; In the first two the goal has many names, one by each reading. In the last two one place stands for others as well, so
  ;; most of the belief is where it came though the agent is not at the goal. What is hardly believed may say something else:
  ;; the map keeps readings that are nearly ruled out
  (doseq [[name hard?] [["hall" (fn [{:keys [goal? names]}] (and goal? (< 5 names)))] ["divisors" (fn [{:keys [goal? names]}] (and goal? (< 5 names)))]
                        ["ring" (fn [{:keys [goal? where-it-came]}] (and (not goal?) (< 0.5 where-it-came)))] ["slip-residues" (fn [{:keys [goal? where-it-came]}] (and (not goal?) (< 0.5 where-it-came)))]]
          :let [world (worlds name) {:keys [walk goal]} (given world 1 40) {:keys [nothing observe]} (new-path world)
                asked (for [[{:keys [came] :as state} [_ at]] (map vector (rest (reductions observe nothing (map (partial told-of world goal) walk))) walk) :when came
                            :let [{:keys [known] :as state} (update state :known frames/in-thought) belief (filter :place (frames/place-belief known))]]
                        {:goal? (= goal at) :right (/ (sum (for [h belief :when (= (if (= goal at) 1.0 0.0) ((wanted-there state) h))] (:weight h))) (sum (map :weight belief))) :names (count (distinct (map :place belief)))
                         :where-it-came (sum (for [{:keys [place reading weight]} belief :when (some #(= place (frames/place-ref known reading %)) came)] weight))})]]
    (testing name
      (is (every? (fn [{:keys [right]}] (< 0.98 right)) asked) [(reduce min (map :right asked)) "whatever the readings call it"])
      (is (some hard? asked)))))

(deftest both-are-told-and-asked-the-same
  (doseq [[domain {:keys [row signals] :as world}] small :let [[on back] signals [a b c d] row told (repeatedly 2 #(atom [])) {:keys [tours] :as line} (paired world (by-hand world) (zipmap [:old :new] (map #(stub world {:told %}) told)))]]
    (testing domain
      (is (= (take 9 @(first told)) [[nil a 0] [on b 0] [on c 0] [back b 0] [back a 0] [back a 0] [on b 0] [on c 0] [on d 1]]))
      (is (= @(first told) @(second told)))
      (is (= [{:from a :shortest 3 :old 3 :new 3} {:from b :shortest 2 :old 2 :new 2}] (map #(select-keys % [:from :shortest :old :new]) tours)))
      (is (= [8 4 4 d] ((juxt :moments :places :looks :goal) line)))
      (is (= {:asked 5 :both 5 :same-choice 5} (:questions line)))
      (is (true? (:same-twice? line))))))

(deftest a-path-is-scored-by-what-it-says
  (doseq [[domain world] small
          :let [says (fn [right wrong] {:told {right 0.62 wrong 0.13} :unknown 0.25}) line (paired world (by-hand world) {:old (stub world {:says says}) :new (stub world)}) {:keys [old new]} line]]
    (testing domain
      (testing "in nats, one time in a hundred anything may come"
        (is (= [4 4] [(count (:evidence old)) (count (:evidence new))]))
        (is (every? #(close? -0.7766998245 %) (:evidence old)) "each quarter 2 ln (0.99 * 0.6825 + 0.01 / 4)")
        (is (every? #(close? -0.0150565328 %) (:evidence new)) "2 ln 0.9925"))
      (testing "by tenths: how many were said, how likely, and how many came"
        (is (= [[0 0.0 0] [8 8.0 8] 0] [(first (:calibration new)) (peek (:calibration new)) (:ruled-out new)]))
        (is (= [1 2 6] (keep-indexed (fn [i [n]] (when (pos? n) i)) (:calibration old))))
        (is (every? true? (map (fn [[n said came] [n' said' came']] (and (= [n came] [n' came']) (close? said said'))) (map #(nth (:calibration old) % nil) [1 2 6]) [[8 1.04 0] [8 2.0 0] [8 4.96 8]]))))
      (testing "and its scores by the true ones"
        (is (close? 0.5 (:off new)) "0.25 more and 0.75 less")
        (is (close? 0.124 (:left-out new)) "it was told of 12, 13, 14, 11 and 12 moments")
        (is (= [5 5] [(:right old) (:right new)]))
        (is (= {:pragmatic-cost 1.5 :info-gain 0.25 :total-efe 1.5} (select-keys (:terms new) [:pragmatic-cost :info-gain :total-efe])))
        ;; What follows is the score less the first step. On: true 6.9532655597, 5.5282655597, 4.0282655597, as said 0.25 more, less 2.
        ;; Back: true 8.3070155597, 8.3070155597, 6.9532655597, as said 0.75 less, less 1. It is asked at the first place once, at the
        ;; others twice: 5.2032655597 + 2 * 3.7782655597 + 2 * 2.2782655597 + 6.5570155597 + 2 * 6.5570155597 + 2 * 5.2032655597, over 10
        (is (close? 4.7393905597 (:follows (:terms new))))))))

(deftest a-path-that-goes-back-takes-longer
  ;; it goes back at every fourth moment it was told of. The walk has 9, so to the first place it comes with 12, and to the second with 11
  (doseq [[domain world] small :let [{:keys [old new tours questions]} (paired world (by-hand world) {:old (stub world {:turns-back? #(zero? (mod % 4))}) :new (stub world)})]]
    (testing domain
      (is (= [[3 4 3] [2 4 2]] (map (juxt :shortest :old :new) tours)) "against the wall and then on, and on, back, on and on")
      (is (= [3 5] [(:right old) (:right new)]) "of the five on the way it goes back at the first place and at the third")
      (is (= 3 (:same-choice questions)))
      (is (close? 0.85575 (:lost old)) "(1.35375 + 2.925) / 5")
      (is (close? 0.0 (:lost new))))))

(deftest who-does-not-arrive-does-not-arrive
  (doseq [[domain world] small :let [{:keys [old tours]} (paired world (by-hand world) {:old (stub world {:turns-back? (constantly true)}) :new (stub world)})]]
    (testing domain
      (is (= [nil nil] (map :old tours)))
      (is (= 0 (:right old))))))

(deftest what-is-ruled-out-is-told
  (doseq [[domain world] small :let [{:keys [old new]} (paired world (by-hand world) {:old (stub world {:says (fn [_ wrong] {:told {wrong 1.0} :unknown 0.0})}) :new (stub world)})]]
    (testing domain
      (is (= [8 0] [(:ruled-out old) (:ruled-out new)]))
      (is (every? #(close? -11.9829290942 %) (:evidence old)) "each quarter 2 ln 0.0025"))))

(deftest who-has-no-map-goes-blind
  (doseq [[domain world] small :let [{:keys [old new tours questions]} (paired world (by-hand world) {:old (silent) :new (stub world)})]]
    (testing domain
      (is (= [8 0] [(:silent old) (:silent new)]))
      (is (every? #(close? -2.7725887222 %) (:evidence old)) "each quarter 2 ln 1/4")
      (is (every? #(= 0 (first %)) (:calibration old)))
      (is (= [[3 3] [nil 12]] (map (juxt :old :old-blind) tours)) "it happens to be led on in the first tour, and back in the second")
      (is (= [0 0] (map :new-blind tours)))
      (is (= {:asked 5 :both 0 :same-choice 0} questions) "it was not asked what it can not answer")
      (is (= [0 0 5 nil] [(:answered old) (:right old) (:answered new) (:terms new)])))))

(deftest a-slip-is-the-same-for-both
  (doseq [[domain world] small :let [{:keys [tours]} (paired world (by-hand world [true false true false false false]) {:old (stub world) :new (stub world)})]]
    (testing domain
      (is (= [[5 5] [2 2]] (map (juxt :old :new) tours)) "two of the first five steps do nothing"))))

(deftest what-is-waited-for-is-not-worked
  (doseq [[domain world] small
          :let [first-does (fn [f] (update (stub world) :decide (fn [decide] (fn [state] (f) (decide state)))))
                {:keys [old new]} (paired world (by-hand world) {:old (first-does #(Thread/sleep 10)) :new (first-does #(reduce + (range 200000)))})]]
    (testing domain
      (is (< (:decision (:ms old)) 5.0) "each waits for 10 ms, as it would if others are at work on the machine")
      (is (< 1.0 (:decision (:ms new)))))))

(deftest what-does-not-come-out-the-same-is-told
  (doseq [[domain world] small :let [n (atom 0) unsteady (assoc (stub world) :foretell (fn [_ _] (let [p (/ 1.0 (swap! n inc))] {:told {(walks/pattern (:from world)) p} :unknown (- 1.0 p)})))]]
    (testing domain
      (is (= [false true] [(:same-twice? (paired world (by-hand world) {:old unsteady :new (stub world)})) (:same-twice? (paired world (by-hand world) {:old (stub world) :new (stub world)}))])))))

(deftest a-seed-tells-what-is-asked
  (is (= {"rooms" 4 "algebra" 4} (frequencies (map :domain (vals worlds)))))
  (is (every? #{#{"rooms" "algebra"}} (map #(set (map :domain %)) (vals (group-by :kind (vals worlds))))) "each kind in both")
  (doseq [[name {:keys [see leads slips] :or {see identity} :as world}] worlds seed [1 2] :let [{:keys [walk goal tours] :as asked} (given world seed 60) all (places world) to-go (far world goal)]]
    (testing [name seed]
      (is (= 61 (count walk)))
      (is (= asked (given world seed 60)))
      (is (some #{goal} (map second walk)) "it was there")
      (is (= 1 (count (filter #(= (see goal) (see %)) all))) "nothing else looks like that")
      (is (= 5 (count tours)))
      (is (every? #(<= 2 (to-go (:from %))) tours))
      (is (every? (fn [{:keys [from limit slips blind]}] (= (* 4 (inc (to-go from))) limit (count slips) (count blind))) tours))
      (is (every? (fn [{:keys [from approach]}] (= from (second (or (peek approach) (peek walk))))) tours))
      (is (= (boolean slips) (boolean (some (fn [[[_ from] [signal to]]] (not= to (leads from signal))) (partition 2 1 walk)))))
      (is (= (boolean slips) (boolean (some true? (mapcat :slips tours)))))))
  (doseq [seed [21 22 23]] (is (= {:seed seed} (try (given (worlds "ring") seed 60) (catch Exception e (ex-data e)))) "these are not to be looked at"))
  (is (map? (given (worlds "ring") 24 60))))

(deftest both-can-be-driven-without-the-runtime
  (doseq [[domain {:keys [row signals] :as world}] small
          :let [[on back] signals [_ b c d] row more (mapcat identity (repeat 4 [[back c] [on d] [on d] [back c] [back b] [on c] [on d]]))
                {:keys [old new same-twice?] :as line} (paired world (update (by-hand world) :walk into more) {:old (old-path world) :new (new-path world)})]]
    (testing domain
      (is same-twice?)
      (is (= 36 (:moments line) (:kept (:counted old)) (:kept (:counted new)) (:counted (:counted new))) "8 + 4 * 7")
      (is (= 0 (:twice (:counted new))) "no change is told of by two rules")
      (is (= #{4} (set (map count [(:evidence old) (:evidence new) (filter number? (vals (:ms old))) (filter number? (vals (:ms new)))]))))
      (is (= line (edn/read-string (pr-str line))) "a line can be read again")
      (is (not (str/includes? (pr-str line) "\n"))))))

(deftest what-is-wanted-is-known-when-looks-go-by-other-numbers
  (doseq [name ["hall" "divisors"]
          :let [world (worlds name)
                asked (for [seed [1 2 3] :let [{:keys [walk goal]} (given world seed 34) {:keys [nothing observe]} (new-path world)]
                            {:keys [known] :as state} (rest (reductions observe nothing (map (partial told-of world goal) walk))) :let [look (wanted-look state)] :when look]
                        [seed look (= (sensed world goal) (looks/pattern (get-in known [:senses :look]) look))])]]
    (testing name
      (is (some #(< 1 (count %)) (vals (update-vals (group-by first asked) (comp distinct (partial map second))))) "the engine numbers them anew when it goes through all again")
      (is (every? peek asked) "and it is still the goal that is wanted"))))

(deftest both-go-to-what-is-wanted
  ;; it was at the goal at moment 22 for the last time, and is next to it after 34
  (doseq [[domain {:keys [row signals] :as world}] small
          :let [[on back] signals [a b c d] row {:keys [walk goal]} (by-hand world)
                walk (reduce into walk [[[back c] [on d] [on d] [back c] [back b] [on c] [on d]] [[back c] [on d] [on d] [back c] [back b] [on c] [on d]]
                                        [[back c] [back b] [back a] [back a] [on b] [on c] [back b] [back a] [on b] [on c] [back b] [on c]]])]
          [path {:keys [nothing observe decide]}] {"old" (old-path world) "new" (new-path world)}
          :let [{:keys [chosen terms]} (decide (reduce observe nothing (map (partial told-of world goal) walk)))]]
    (testing [domain path]
      (is (= on chosen))
      (is (< 1.0 (- (get-in terms [back :total-efe]) (get-in terms [on :total-efe]))) "the goal costs 1.5 less than any other place"))))

(deftest a-run-is-told-in-a-line
  (doseq [[name domain] {"ring" "rooms" "residues" "algebra"} :let [{:keys [old new version] :as line} (run name 1 24)]]
    (testing name
      (is (= [name "own looks" domain 1 24 5] [(:world line) (:kind line) (:domain line) (:seed line) (:moments line) (count (:tours line))]))
      (is (= [nil 0] (map (comp :twice :counted) [old new])) "only the new path has rules")
      (is (re-matches #"[0-9a-f]{7,}\+?" version)))))

(def two-lines
  "Of the first one half of the moments are silent."
  (let [bins (fn [n] (assoc (vec (repeat 10 [0 0.0 0])) 6 [n (* n 0.62) n] 1 [n (* n 0.13) 0] 2 [n (* n 0.25) 0]))
        path (fn [more] (merge {:answered 5 :right 3 :lost 0.5 :off 1.0 :evidence [-8.0 -4.0 -2.0 -2.0] :ruled-out 1 :silent 4 :calibration (bins 4) :counted {:kept 8 :counted 6}
                                :terms {:risk 1.0} :ms {:step 10.0 :longest-step 50.0 :decision 100.0 :longest-decision 200.0}} more))
        line {:world "ring" :kind "own looks" :domain "rooms" :moments 8 :version "abc1234" :questions {:asked 5 :both 5 :same-choice 3}}]
    [(merge line {:seed 1 :same-twice? true :tours [{:shortest 3 :old 4 :new 3 :old-blind 1 :new-blind 0} {:shortest 2 :old nil :new 2 :old-blind 12 :new-blind 0}] :old (path {}) :new (path {:right 5 :lost 0.0 :left-out 0.5})})
     (merge line {:seed 2 :same-twice? false :tours [{:shortest 1 :old 2 :new 1 :old-blind 0 :new-blind 0} {:shortest 4 :old 4 :new 4 :old-blind 0 :new-blind 0}]
                  :old (path {:lost 1.0 :terms {:risk 2.0} :evidence [-2.0 -2.0 -2.0 -2.0] :silent 0 :calibration (bins 8)}) :new (path {:right 4 :lost 0.0 :left-out 0.25 :ms {:step 30.0 :longest-step 60.0 :decision 300.0 :longest-decision 900.0}})})]))

(deftest a-table-adds-up-what-the-lines-tell
  (let [{:keys [old new runs twice]} (get-in (table two-lines) ["own looks" "rooms"])]
    (is (= [2 1] [runs twice]) "one of the two did not come out the same")
    (is (= [3 4 4] [(:arrived old) (:arrived new) (:tours old)]))
    (is (close? 1.25 (:steps old)) "4 + 2 + 4 steps where 3 + 1 + 4 are the shortest")
    (is (close? 1.0 (:steps new)))
    (is (close? 0.6 (:right old)) "3 + 3 of 10")
    (is (close? 0.9 (:right new)))
    (is (close? 0.75 (:lost old)))
    (is (= [nil 0.375] (map :left-out [old new])))
    (is (close? -1.5 (:evidence old)) "(16 + 8) / 16 nats a moment")
    (is (close? -1.0 (:late old)) "the last quarter: (2 + 2) / 4")
    (is (= [1 0] [(:ahead old) (:ahead new)]) "the same in the first, and 8 against 16 in the second")
    (is (close? 0.76 (:gap old)) "12 times 0.13 + 0.25 + 1 - 0.62, over 12 moments")
    (is (close? 0.75 (:counted old)))
    (is (close? 0.25 (:silent old)) "4 of 16")
    (is (= [2 2] [(:ruled-out old) (:ruled-out new)]))
    (is (= [13 0] [(:blind old) (:blind new)]))
    (is (= [{:risk 1.5} {:risk 1.0}] [(:terms old) (:terms new)]))
    (is (= [20.0 60.0 200.0 900.0] ((juxt :step :longest-step :decision :longest-decision) (:ms new))))))

(deftest a-summary-tells-each-in-its-column
  (let [cut (fn [line] (split-at (min 34 (count line)) line)) words (fn [cs] (vec (re-seq #"\S+" (apply str cs))))
        [runs & lines] (str/split-lines (with-out-str (summary two-lines))) rows (into {} (map (fn [line] (let [[title cells] (cut line)] [(str/trim (apply str title)) (words cells)]))) lines)]
    (is (= "2 runs, seeds 1 2 with 8 moments, version abc1234" runs))
    (is (= ["rooms" "old" "new" "algebra" "old" "new"] (rows "own looks, ring")))
    (is (= [["3/4" "4/4" "-" "-"] ["1.25" "1.00" "-" "-"] ["13" "0" "-" "-"]] (map rows ["arrived" "steps to the shortest" "steps taken blindly"])))
    (is (= [["0.60" "0.90" "-" "-"] ["-1.50" "-2.00" "-" "-"] ["1.50" "1.00" "-" "-"]] (map rows ["right choices" "log evidence, nats a moment" "risk"])) "new: 32 / 16 nats a moment")
    (is (= [["6/10" "-"] ["1/2" "-"]] (map rows ["the same choice" "the same if done twice"])))
    (is (= ["0.62" "1.00" "0.62" "1.00" "-" "-"] (rows "0.6 to 0.7")) "said with 0.62, and always so")
    (is (= ["-" "-" "-" "-"] (rows "0.9 to 1.0")))))

(deftest two-versions-are-told-apart-but-for-the-time
  (let [[one other] two-lines later (-> one (assoc :version "later") (assoc-in [:new :ms :decision] 7.0) (assoc-in [:old :ms :step] 7.0))]
    (is (= [] (differing [one other] [other later])) "in whatever order")
    (is (= [{:world "ring" :seed 1 :moments 8 :at [:new :lost] :was 0.0 :is 0.25}] (differing [one other] [(assoc-in later [:new :lost] 0.25) other])))
    (is (= [{:world "ring" :seed 1 :moments 8 :at [:tours 1 :old] :was nil :is 9}] (differing [one] [(assoc-in one [:tours 1 :old] 9)])))
    (is (= [{:world "ring" :seed 2 :moments 8 :only :before}] (differing two-lines [one])))
    (is (= [{:world "ring" :seed 2 :moments 8 :only :after}] (differing [one] two-lines)))))

;; --------------------------------------------------------------- looking closer

(defn- why
  "What both think on a tour, at each place of the shortest way: what they say comes of each signal, and what they and
  who knows all make of it."
  [name seed moments tour]
  (let [{:keys [leads signals see] :or {see identity} :as world} (worlds name) {:keys [walk goal tours]} (given world seed moments) {:keys [from approach]} (nth tours tour) true-ones (truth world goal) to-go (far world goal)
        alike (update-vals (group-by #(sensed world %) (places world)) vec) moment (partial told-of world goal)]
    (println name seed "goal" goal "from" from "the way" (shortest world from goal))
    (doseq [[path {:keys [nothing observe foretell decide]}] [["old" (old-path world)] ["new" (new-path world)]]]
      (loop [state (reduce observe nothing (map moment (into walk approach))) at from way (along world from (shortest world from goal))]
        (let [{:keys [chosen efes terms]} (decide state)]
          (println path "at" at "goes" chosen (if chosen (if (< (to-go (leads at chosen)) (to-go at)) "right" "WRONG") "blindly"))
          (doseq [signal signals :let [{:keys [told unknown]} (foretell state signal)]]
            (println (format "   %-8s leads to %-7s" (str signal) (str (leads at signal))) "says" (into {} (for [[look p] (sort-by (comp - val) told) :when (< 0.005 p)] [(mapv see (take 1 (alike look))) (shown (double p))])) "open" (shown unknown)
                     "| comes to" (shown (get efes signal)) "true" (shown (true-ones [at signal])) "| now" (shown (get-in terms [signal :total-efe])) "map" (shown (get-in terms [signal :map-term])))))
        (when (next way) (recur (observe state (moment (first way))) (second (first way)) (rest way)))))))

(let [[what & more] *command-line-args* lines (fn [file] (mapv edn/read-string (remove str/blank? (str/split-lines (slurp file)))))]
  (case what
    "check" (let [{:keys [pass fail error]} (t/run-tests)] (println "RESULT frame_cutover check" {:pass pass :fail fail :error error}) (System/exit (if (and (pos? pass) (zero? (+ fail error))) 0 1)))
    "worlds" (doseq [[name {:keys [kind domain]}] (sort-by (comp :kind val) worlds)] (println name "|" kind "|" domain))
    "summary" (summary (mapcat lines more))
    "compare" (let [found (differing (lines (first more)) (lines (second more)))] (run! prn found) (println (count found) "differ") (System/exit (if (empty? found) 0 1)))
    "why" (let [[name & numbers] more [seed moments tour] (map parse-long numbers)] (why name seed moments tour))
    nil nil
    (prn (run what (parse-long (first more)) (parse-long (or (second more) "128"))))))
