(ns holon.columns.rules-by-look-test
  "What a walk proposes of signals that lead where they do by what their place shows: that one does as one of the
  others with some looks, and as another one with others, and with which."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.grid-compiler :as compiler]
            [holon.columns.ordered :as ordered]
            [holon.columns.rule-proposals :as proposals]
            [holon.columns.walks :as walks]
            [holon.rng :as rng]))

(def ^:private plenty 3000)
(defn- as-sensed
  "A walk [[signal place] ..] as it was sensed, [[signal look nats] ..], with what each step costs if where signals led is all that is known,
  and the one guess where the agent was. A place is known once it was seen, and before that it may show any look."
  [{:keys [shows]} walk]
  (let [looks (count (distinct (map (comp shows second) walk)))]
    [(first (reduce (fn [[out places came] [[_ was] [signal at]]]
                      [(conj out [signal (shows at) (+ (if (came [was signal]) (Math/log 1.1) (Math/log (inc (count places)))) (if (places at) 0.0 (Math/log (inc looks))))]) (conj places at) (conj came [was signal])])
                    [[[nil (shows (second (first walk))) 0.0]] #{(second (first walk))} #{}] (partition 2 1 walk)))
     [[1.0 (mapv second walk)]]]))
(def ^:private true-by-look
  "What holds in the worlds of `ordered/by-look`: one signal leads as one of the others does, by what its place shows. All else is on a grid."
  (into {} (for [[kind words one leads] [[:places [[:east :west] [:north :south] [:east :north :south :west]] :follow {:east :east :north :north}] [:algebra [[:more :less]] :other-one {:even :more :odd :less}]]
                 :let [{:keys [shows] :as world} (ordered/by-look kind) looks (group-by first (distinct (map shows (ordered/places world))))]]
             [kind (topology/by-rules nil (concat (compiler/in-any-order words) (for [[look signal] leads] (rules/same [one] [signal] (set (looks look))))) plenty)])))
(defn- by-look [known] (remove rules/everywhere? (topology/rules-of known)))
(defn- as-held
  "A walk [[signal place] ..] as it was sensed, [[signal look nats] ..], with what each step costs if some rules are held, by which
  a signal leads `to` a place. If it did, that is as surprising as it is that the signal did not change nothing, and that is known by
  how often it did. If not it is a link, and that one more leads out has to be said as well."
  [{:keys [shows]} walk to]
  (let [looks (count (distinct (map (comp shows second) walk))) costs (fn [p] (- (Math/log p)))]
    (first (reduce (fn [[out places came rates] [[_ was] [signal at]]]
                     (let [[same all] (get rates signal [0 0]) stay (/ (+ 0.5 same) (+ 1.0 all)) new? (not (came [was signal]))
                           went (cond (not new?) (Math/log 1.1) (= at was) (costs stay) (= at (to was signal)) (costs (- 1.0 stay)) :else (+ (costs (- 1.0 stay)) (Math/log (* 20.0 (inc (count places))))))]
                       [(conj out [signal (shows at) (+ went (if (places at) 0.0 (Math/log (inc looks))))]) (conj places at) (conj came [was signal]) (cond-> rates new? (assoc signal [(if (= at was) (inc same) same) (inc all)]))]))
                   [[[nil (shows (second (first walk))) 0.0]] #{(second (first walk))} #{} {}] (partition 2 1 walk)))))

(deftest a-walk-proposes-where-a-signal-leads-as-its-place-shows
  ;; where the arrow on the floor points to the east it is so half of the time, and to say that it does so everywhere costs less. That is not the truth, only half of it
  (doseq [[kind walk] [[:places ordered/explored] [:algebra ordered/explored] [:algebra #(walks/wandered % 2 256)]]
          :let [{:keys [signals] :as world} (ordered/by-look kind) [seen guesses] (as-sensed world (walk world)) looks (count (distinct (map second seen)))
                asked (proposals/proposed seen (count signals) [] guesses looks) everywhere (proposals/proposed seen (count signals) [] guesses)]]
    (testing [kind (count seen)]
      (is (= (topology/says (true-by-look kind)) (topology/says (:rules (first asked)))) "that comes first")
      (is (= [] (mapcat (comp by-look :rules) everywhere)) "it is only asked for if it is told how many looks there may be")
      (is (< (+ 5.0 (:gain (first everywhere))) (:gain (first asked))) "and it tells more than all that holds everywhere"))))

(def ^:private half-by-chance "Which looks are those of the second half, and which signal goes by what is shown." {:places [:follow :north] :algebra [:other-one :odd]})
(defn- walked-by-chance
  "A walk in one of the worlds, [[signal place] ..], but what the signal does that goes by what is shown is a rule with the first half of the looks only.
  With the others it leads anywhere, each time anew."
  [kind seed steps]
  (let [{:keys [from signals leads shows] :as world} (ordered/by-look kind) [one half] (half-by-chance kind) places (vec (ordered/places world)) r (rng/make-rng seed) any (fn [all] (nth all (rng/next-int! r (count all))))]
    (vec (take steps (iterate (fn [[_ at]] (let [signal (any signals)] [signal (if (and (= one signal) (= half (first (shows at)))) (any places) (leads at signal))])) [nil from])))))

(deftest what-chance-does-with-some-looks-is-no-rule
  ;; that the same word was told with other looks before makes it cheaper to tell more of it, but it has to hold
  (doseq [kind [:places :algebra] seed [1 2] :let [{:keys [signals] :as world} (ordered/by-look kind) [_ half] (half-by-chance kind) [seen guesses] (as-sensed world (walked-by-chance kind seed 256))
                                                   asked (proposals/proposed seen (count signals) [] guesses (count (distinct (map second seen))))]]
    (testing [kind seed]
      (is (seq asked))
      (is (= [] (filter (fn [{:keys [guard]}] (some (comp #{half} first) guard)) (by-look (:rules (first asked)))))))))

(deftest what-is-held-with-some-looks-is-no-news
  (let [{:keys [signals] :as world} (:algebra ordered/by-look) truth (true-by-look :algebra) [seen guesses] (as-sensed world (ordered/explored world)) looks (count (distinct (map second seen))) proposed (fn [& held] (proposals/proposed seen (count signals) held guesses looks)) best (comp first proposed) price (fn [& known] (proposals/price (map topology/says known) (count signals) looks))
        half (topology/by-rules nil (remove (fn [{:keys [guard]}] (= guard (:guard (first (by-look truth))))) (topology/rules-of truth)) plenty)]
    (is (not= (:shape truth) (:shape (:rules (best truth)))))
    (is (topology/same? truth (:rules (best half))) "it goes on from a part of it")
    ;; a gain is what the walk takes less, without what it takes more to say the rules. Before there was a half that was to say that there are none, and that is ln 2
    (is (< (abs (- (price) (Math/log 2.0))) 1.0e-9))
    (let [[from-nothing] (filter #(topology/same? truth (:rules %)) (proposed))]
      (is (< (abs (- (+ (:gain from-nothing) (- (price half) (price))) (:gain (best half)))) 1.0e-6) "and what that took to say is not paid once more"))))

(deftest what-holds-with-each-look-takes-the-place-of-what-is-held-everywhere
  ;; that one signal does as another one does everywhere is half of the truth, and once it is held only the other half is a surprise
  (doseq [[kind words one as] [[:places [[:east :west] [:north :south] [:east :north :south :west]] :follow :east] [:places [[:east :west] [:north :south] [:east :north :south :west]] :follow :north] [:algebra [[:more :less]] :other-one :more]]
          :let [{:keys [signals leads] :as world} (ordered/by-look kind) held (topology/by-rules nil (conj (vec (compiler/in-any-order words)) (rules/same [one] [as] :all)) plenty) walk (ordered/explored world) seen (as-held world walk (fn [was signal] (leads was (if (= one signal) as signal))))
                looks (count (distinct (map second seen))) found (proposals/proposed seen (count signals) [held] [[1.0 (mapv second walk)]] looks)]]
    (testing [kind one as]
      (is (= (topology/says (true-by-look kind)) (topology/says (:rules (first found)))))
      (is (< 10.0 (:gain (first found)))))))

(deftest with-which-looks-a-rule-holds-is-asked-again-by-what-was-seen-since
  ;; one look was not known when the rule was taken up, or was taken for one of the others
  (doseq [[kind one] [[:places :follow] [:algebra :other-one]]
          :let [{:keys [signals leads shows] :as world} (ordered/by-look kind) truth (true-by-look kind) guards (map :guard (by-look truth)) look (first (sort-by str (first guards))) walk (ordered/explored world) looks (count (distinct (map (comp shows second) walk)))]
          [what held] {"not known" (proposals/with-looks truth #(disj % look)) "taken for another" (proposals/with-looks truth #(if (contains? % look) (disj % look) (conj % look)))}
          :let [seen (as-held world walk (fn [was signal] (when-not (and (= one signal) (= look (shows was))) (leads was signal))))]]
    (testing [kind what]
      (is (topology/guarded? held))
      (is (not (topology/same? truth held)))
      (is (= (topology/says truth) (topology/says (:rules (first (proposals/proposed seen (count signals) [held] [[1.0 (mapv second walk)]] looks))))))))
  (testing "if it was so with each of them it holds everywhere"
    (let [{:keys [signals shows] :as world} (update (:algebra ordered/by-look) :leads (fn [leads] (fn [at signal] (leads at (if (= :other-one signal) :more signal))))) walk (ordered/explored world) looks (count (distinct (map (comp shows second) walk)))
          free (topology/by-rules nil (conj (vec (compiler/in-any-order [[:more :less]])) (rules/same [:other-one] [:more] :all)) plenty) held (topology/by-rules nil (conj (vec (compiler/in-any-order [[:more :less]])) (rules/same [:other-one] [:more] #{[:even 0] [:odd 1]})) plenty)
          seen (as-held world walk (fn [was signal] (when (or (not= :other-one signal) (#{[:even 0] [:odd 1]} (shows was))) ((:leads world) was signal))))]
      (is (= (topology/says free) (topology/says (:rules (first (proposals/proposed seen (count signals) [held] [[1.0 (mapv second walk)]] looks)))))))))

(deftest where-the-agent-was-is-told-by-the-rules-themselves
  ;; by the guesses it was nowhere twice, or at one place all the time. So nobody saw two ways meet with these looks. If one goes by the rules that hold with the others they did
  (doseq [[kind one] [[:places :follow] [:algebra :other-one]]
          :let [{:keys [signals shows] :as world} (ordered/by-look kind) truth (true-by-look kind) guards (map :guard (by-look truth)) some-looks (into #{} (mapcat (comp butlast (partial sort-by str))) guards) half (proposals/with-looks truth #(into #{} (filter some-looks) %))
                walk (ordered/explored world) [seen] (as-sensed world walk) looks (count (distinct (map second seen))) best (fn [places] (first (proposals/proposed seen (count signals) [half] [[1.0 places]] looks)))]]
    (testing kind
      (is (= (topology/says truth) (topology/says (:rules (best (vec (range (count walk))))))) "each moment is a place of its own")
      (is (= (topology/says truth) (topology/says (:rules (best (mapv (constantly :here) walk))))) "all is at one place"))))

(deftest two-ways-meet-with-a-look-if-they-did-more-often-than-not
  (let [table (fn [ends] (into {} (for [[at look x y] ends] [[at look] {:x [[x 0] 1] :y [[y 0] 2]}]))) told (fn [& tables] (@#'proposals/where-shown (mapv vector (repeat (/ 1.0 (count tables))) (map table tables)) {:u [:x] :v [:y]}))
        sure [[1 :red 10 10] [2 :red 11 11] [3 :blue 12 13] [4 :green 14 14]] elsewhere [[1 :red 10 10] [2 :red 11 15] [3 :blue 12 13] [4 :green 14 16]]]
    (is (= [#{:red :green} 3.0 0.0] ((juxt :where :same :other) (told sure))))
    (is (= [#{:red} 1.5 0.5] ((juxt :where :same :other) (told sure elsewhere))) "one guess had the agent elsewhere once, and of green it is not known")
    (is (= [#{:red} 1.5 0.5] ((juxt :where :same :other) (told elsewhere sure))) "in whichever order they come")
    (is (nil? (told [[1 :red 10 10] [2 :blue 11 11]])) "nothing is told by it if they always did")
    (is (nil? (told [[1 :red 10 12] [2 :blue 11 13]])) "nor if they never did")))

(deftest what-holds-with-some-looks-has-to-be-seen-more-often
  ;; which looks that are has to be said as well. a and b led to one place wherever 1 was shown, and where 2 was they did not
  (let [table (fn [same] (merge (into {} (for [i (range same)] [[i 1] {:a [[(+ 50 i) 1] i] :b [[(+ 50 i) 1] i]}])) {[90 2] {:a [[91 1] 90] :b [[92 1] 90]}}))
        asked? (fn [same] (boolean (some (fn [{:keys [u v where]}] (and (= [[:b] [:a]] [u v]) (= #{1} where))) (first (@#'proposals/ways-alike [[1.0 (table same)]] [:a :b] 4 30 30)))))
        so-many (fn [& looks] (first (filter #(< (- (@#'proposals/at-least 2 4 (when looks (@#'proposals/as-rare-with 30 1))) 5.0) (* % (Math/log 31))) (range))))]
    (is (= 5.0 (double @#'proposals/near)))
    (is (< (so-many) (so-many :with-one)))
    (is (= [false true] (map asked? [(dec (so-many :with-one)) (so-many :with-one)])))))

(deftest rules-are-said-of-other-looks
  (doseq [[kind known] true-by-look :let [guards (fn [known] (into {} (map (fn [{:keys [left right guard]}] [#{left right} guard])) (by-look known))) free (topology/by-rules nil (filter rules/everywhere? (topology/rules-of known)) plenty) named (fn [looks] (into #{} (map pr-str) looks))]]
    (testing kind
      (is (= (topology/says known) (topology/says (proposals/with-looks known identity))))
      (is (= (update-vals (guards known) named) (guards (proposals/with-looks known named))) "called otherwise")
      (is (= (topology/says free) (topology/says (proposals/with-looks known (constantly #{})))) "with none that is left it is no rule")
      (is (identical? free (proposals/with-looks free (constantly #{}))) "what holds everywhere stays"))))

(deftest what-takes-the-place-of-what-is-held-has-to-tell-what-that-told
  ;; that east and north lead to one place takes less to say than a plane, and all that holds on a plane holds then as well. But the walk is told by the plane, and not by that
  (let [words [[:east :west] [:north :south]] {:keys [signals leads] :as world} (update (:places ordered/by-look) :signals pop) walk (ordered/explored world) seen (as-held world walk leads) looks (count (distinct (map second seen))) places (mapv second walk)
        of (fn [words] (topology/by-rules nil (compiler/in-any-order words) plenty)) plane (of (conj words [:east :north :south :west])) line (of (conj words [:east :south])) saves (fn [known owed?] (@#'proposals/saved (reduce @#'proposals/read-on (@#'proposals/begun known owed?) (@#'proposals/in-steps seen places))))]
    (is (topology/adds-to? line plane))
    (is (< -1.0e-9 (saves line false)) "where it does not hold all is as surprising as it was")
    (is (< (saves line true) -100.0) "but not if the plane is not held any more")
    (is (< (abs (- (saves plane false) (saves plane true))) 5.0) "that itself tells it all along")
    (is (= [] (filter #(topology/adds-to? (:rules %) plane) (proposals/proposed seen (count signals) [plane] [[1.0 places]] looks))) "so nothing is proposed in its place")))

(deftest nothing-is-proposed-twice
  (doseq [[kind words one as] [[:places [[:east :west] [:north :south] [:east :north :south :west]] :follow :east] [:algebra [[:more :less]] :other-one :more]]
          :let [{:keys [signals leads] :as world} (ordered/by-look kind) held (topology/by-rules nil (conj (vec (compiler/in-any-order words)) (rules/same [one] [as] :all)) plenty) walk (ordered/explored world) seen (as-held world walk (fn [was signal] (leads was (if (= one signal) as signal))))
                found (proposals/proposed seen (count signals) [held] [[1.0 (mapv second walk)]] (count (distinct (map second seen))))]]
    (is (next found) kind)
    (is (apply distinct? (map (comp topology/says :rules) found)) kind)))

(defn- that-none-goes-by-a-look
  "What it takes to say of one frame that no rule holds with some looks only, worked out from all such rules there are of `n` signals. One whose words
  have `size` signals together holds as seldom as 1 in 1 + 2^(3 + size) n^size. If that counts as `weight` tries, and none of those before it held that
  are the same but for the names of the signals, it does not hold by (weight (1 - rare) + before) / (weight + before). The longer ones are
  no more than 9/2 of 1/8 of 1/64. Which weight it is goes by how likely each makes the rules `said`."
  [said n]
  (let [words (fn [size] (reduce (fn [words _] (for [word words signal (range n)] (conj word signal))) [[]] (range size)))
        shape (fn [pair] (let [[u v] (vec pair) called (fn [u v] (let [names (zipmap (distinct (concat u v)) (range))] [(mapv names u) (mapv names v)]))] (first (sort-by pr-str [(called u v) (called v u)]))))
        alike (vec (for [size (range 1 7) [_ many] (frequencies (map shape (into #{} (for [all (words size) i (range (inc size)) :let [u (subvec all 0 i) v (subvec all i)] :when (not= u v)] #{u v}))))] [size many]))
        none (fn [weight] (reduce + (/ 9.0 (* 2.0 8.0 64.0)) (for [[size many] alike :let [rare (/ 1.0 (+ 1.0 (* (Math/pow 2.0 (+ 3.0 size)) (Math/pow n size))))] before (range many)] (- (Math/log (/ (+ (* weight (- 1.0 rare)) before) (+ weight before)))))))
        tries @#'proposals/tries of-each (@#'proposals/none-at-all n 1 false) each (mapv (fn [weight others] (with-redefs [proposals/tries [weight] proposals/none-at-all (constantly [others])] (proposals/price [said] n))) tries of-each)
        likely (map #(Math/exp (- (reduce min each) %)) each)]
    (- (Math/log (/ (reduce + (map (fn [p weight] (* p (Math/exp (- (none weight))))) likely tries)) (reduce + likely))))))

(deftest what-a-place-shows-is-not-held-to-matter-if-it-does-not
  ;; the same places without the signal that goes by what is shown there
  (doseq [[kind world] ordered/by-look :let [{:keys [signals] :as world} (update world :signals pop) grid (topology/by-rules nil (filter rules/everywhere? (topology/rules-of (true-by-look kind))) plenty)] walk [(ordered/explored world) (walks/wandered world 1 256)]
          :let [[seen guesses] (as-sensed world walk) best (fn [& looks] (first (apply proposals/proposed seen (count signals) [] guesses looks)))]]
    (testing kind
      (is (topology/same? grid (:rules (best 8))))
      (is (= (topology/says (:rules (best))) (topology/says (:rules (best 8)))))
      ;; that there are looks, and none of them matters, is said as well
      (let [more (that-none-goes-by-a-look (topology/says (:rules (best 8))) (count signals))]
        (is (< 0.1 more 0.2))
        (is (< (abs (- (:gain (best)) (:gain (best 8)) more)) 1.0e-6))))))

(deftest with-which-looks-two-ways-lead-to-one-place-is-told-by-those-with-which-they-were-seen-to
  (doseq [[kind {:keys [signals leads shows] :as world}] ordered/by-look
          :let [at-look (fn [at] [at (shows at)]) n (count signals) tables [[1.0 (into {} (map-indexed (fn [i at] [(at-look at) (into {} (map-indexed (fn [k signal] [signal [(at-look (leads at signal)) (+ 1 k (* n i))]])) signals)])) (ordered/places world))]]
                looks (count (distinct (map shows (ordered/places world)))) [found left] (@#'proposals/ways-alike tables signals n looks looks)
                come (fn [u v] (for [at (ordered/places world) :let [ends (map (partial ordered/gone world at) [u v])] :when (every? some? ends)] [(shows at) (apply = ends)]))]]
    (testing kind
      (is (= 0 left))
      (is (seq (filter :where found)))
      (doseq [{:keys [u v where same other]} (filter :where found) :let [all (come u v)]]
        (is (= [where [(long same) (long other)]] [(set (remove (into #{} (comp (remove peek) (map first)) all) (map first all))) [(count (filter (comp where first) all)) 0]]) [u v]))
      (is (= [] (mapcat (comp by-look #(hash-map :rules %) :rules) (first (@#'proposals/ways-alike tables signals n looks)))) "not if nobody tells how many there may be"))))

(deftest what-a-signal-does-is-told-by-what-is-shown-where-others-lead
  (let [known (topology/by-rules nil (compiler/in-any-order [[:a :b]]) plenty) at (fn [k] [1 (reduce (partial topology/leads known) (topology/origin known) (repeat (abs k) (if (neg? k) :b :a)))]) look (fn [k] (nth [:red :blue :green :white :black] (mod (* k k k) 5)))
        ;; the agent is at some place, and then a signal is given and it sees a look
        told (fn [& came] (map (partial map (juxt :left :right :guard))
                               (@#'proposals/as-it-leads {:known known :leads (@#'proposals/as-shown known) :readings [{:nats -1.0} {:nats 0.0 :been (vec (mapcat (fn [[k]] [(when k (at k)) nil]) came)) :shows (into {} (map (juxt at look)) (range -3 9))}]}
                                                         (mapcat (fn [[k seen signal]] [{:signal nil :look (when k (look k))} {:signal (or signal :x) :was (when k (look k)) :look seen}]) came) :x)))]
    (is (= [:red :blue :white :green :black] (map look (range 5))))
    (is (= [[[[:x] [:a] :all]]] (told [0 :blue] [1 :white] [2 :green])) "with each look that was seen it leads where another one does")
    (is (= [[[[:x] [:a] #{:red :blue}]] [[[:x] [:a] #{:red :blue}] [[:x] [:b] #{:white}]]] (told [0 :blue] [1 :white] [2 :blue])) "the one that tells most comes first")
    (is (= [[[[:x] [:a :a] #{:red :blue}]] [[[:x] [:a :a] #{:red :blue}] [[:x] [:b :b] #{:white}]]] (told [0 :white] [1 :green] [2 :red])) "by words of others, however few there are to tell it")
    (is (= [[[[:x] [:a] #{:red}]]] (told [0 :blue] [0 :blue] [5 :black] [3 :yellow])) "more often than not is enough, and with one look it leads nowhere that is known")
    (is (= [] (told [0 :blue] [5 :black]) (told) (told [nil :blue] [0 :red])) "as often as not is not, and nothing is told if it is not known where the agent was, or if nothing changed")
    (is (= [] (told [0 :blue :a] [1 :white :b])) "of others nothing is asked")
    (is (= [] (told [8 (look 9)] [-3 (look -4)])) "what is shown there has to be known")))

(deftest what-a-signal-does-is-told-by-what-the-others-do
  ;; the others lead as on a grid, and nothing is said of the one by which a place is left as it shows. Where that led is told by what was seen then
  (doseq [[kind one] [[:places :follow] [:algebra :other-one]]
          :let [world (ordered/by-look kind) truth (true-by-look kind) free (topology/by-rules nil (filter rules/everywhere? (topology/rules-of truth)) plenty) walk (ordered/explored world) [seen] (as-sensed world walk) steps (@#'proposals/in-steps seen nil)
                told (fn [known] (@#'proposals/as-it-leads (reduce @#'proposals/read-on (@#'proposals/begun known) steps) steps one)) by (fn [some] (into {} (map (juxt (comp set (juxt :left :right)) :guard)) some)) all (by (by-look truth))]]
    (testing kind
      (is (= all (by (peek (told truth)))) "if the rules are known the same are told again")
      (is (every? (fn [some] (= (count some) (count (by some)))) (told free)))
      (is (every? (fn [[one more]] (= one (pop more))) (partition 2 1 (told free))) "each time with one more"))))

(deftest what-is-found-with-some-looks-tells-with-which-others
  ;; no place is known to be one that was there before, so all is told by the rules, those that were found first and then by these the others
  (doseq [[kind {:keys [signals] :as world}] ordered/by-look :let [walk (ordered/explored world) [seen] (as-sensed world walk) looks (count (distinct (map second seen)))] [what places] {"each moment is a place of its own" (range) "nobody knows" (repeat nil)}]
    (is (= (topology/says (true-by-look kind)) (topology/says (:rules (first (proposals/proposed seen (count signals) [] [[1.0 (vec (take (count walk) places))]] looks))))) [kind what])))

(deftest a-signal-of-which-no-rule-tells-is-read-as-a-link
  ;; it is said where the arrow leads if it points to the east. That it leads elsewhere if not is no surprise, and what is said of the others stays as good
  (doseq [[kind {:keys [signals] :as world}] ordered/by-look
          :let [[seen] (as-sensed world (ordered/explored world)) rules (topology/rules-of (true-by-look kind)) saves (fn [rules] (@#'proposals/saved (reduce @#'proposals/read-on (@#'proposals/begun (topology/by-rules nil rules plenty)) (@#'proposals/in-steps seen nil))))
                everywhere (filter rules/everywhere? rules) guarded (remove rules/everywhere? rules) alone (saves everywhere) each (map (fn [rule] (- (saves (conj everywhere rule)) alone)) guarded)]]
    (testing [kind (count signals)]
      (is (every? #(< 10.0 %) each) each)
      (is (< (reduce max each) (- (saves rules) alone)) "and both tell more than one"))))

(deftest where-a-signal-leads-is-remembered-by-what-was-shown
  (doseq [[kind world] ordered/by-look [what known] [["on a grid" (true-by-look kind)] ["by words" (topology/by-rules nil (conj (vec (topology/rules-of (true-by-look kind))) (rules/same [:turn :turn] [] :all)) plenty)]]
          :let [leads (@#'proposals/as-shown known) signals (:signals world) looks (distinct (map (:shows world) (ordered/places world))) places (distinct (reductions (partial topology/leads known) (topology/origin known) (butlast signals)))]]
    (testing [kind what]
      (doseq [_ [:first :again] at places signal signals look (cons nil looks) :let [shows (when look {[0 at] look [1 at] (first looks)})]]
        (is (= (topology/leads (topology/showing known (fn [place] (when (and look (= at place)) #{look}))) at signal) (leads shows [0 at] signal)) [at signal look])))))
