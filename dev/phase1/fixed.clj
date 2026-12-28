;; one chance target for each place, for good. Usage: fixed.clj KIND
(def api (if (.exists (java.io.File. "src/holon/columns/frame_api.clj")) 'holon.columns.frame-api 'holon.columns.frames))
(def fil (if (= api 'holon.columns.frames) api 'holon.columns.frame-filing))
(require api fil '[holon.columns.guarded-test :as g] '[holon.columns.ordered :as ordered] '[holon.columns.walks :as walks] '[holon.columns.frame-topology :as topology] '[holon.columns.frame-rules :as rules] '[holon.columns.grid-compiler :as compiler] '[holon.rng :as rng] '[holon.columns.rule-proposals :as p])
(def F (fn [ns n] @(ns-resolve ns n)))
(def kind (keyword (first *command-line-args*)))
(def one ({:places :follow :algebra :other-one} kind)) (def half ({:places :north :algebra :odd} kind))
(def world (let [{:keys [shows leads] :as world} (ordered/by-look kind) places (ordered/places world) r (rng/make-rng 11) to (into {} (map (fn [at] [at (nth places (rng/next-int! r (count places)))])) places)]
             (assoc world :leads (fn [at signal] (if (and (= one signal) (= half (first (shows at)))) (to at) (leads at signal))))))
(def shows (:shows world)) (def all (ordered/places world)) (def walk (walks/wandered world 2 256)) (def steps (partition 2 1 walk))
(defn go [at word] (reduce (:leads world) at word))
(println "==" kind "walk" (hash walk) (count walk)) (flush)
(def state (@#'g/through (assoc (F api 'nothing) :next-fit (count walk)) world walk))
(def looks (@#'g/looks-of state world walk)) (def looks-named (fn [f] (into #{} (keep (fn [[shown look]] (when (f shown) look))) looks)))
(defn price [what some] (let [[nats now] ((F fil 'with-rules) (assoc state :others []) nil some nil) say ((F fil 'to-say) state some)] (println "  " what "all" nats "say" say "walk" (when nats (- nats say)) "outline" (when now ((F api 'outline) now))) (flush)))
(defn of [rs] (topology/by-rules nil rs 3000))
(println "held" (count (:held state)))
(doseq [k (:held state) {:keys [left right guard]} (topology/rules-of k)]
  (println "     " left "=" right (if (= :all guard) "everywhere" (for [[shown look] looks :when (contains? guard look)] (let [ats (filter #(= shown (shows %)) all)] [shown "true at" (count (filter #(= (go % left) (go % right)) ats)) "of" (count ats) "visited" (count (filter (set (map second walk)) ats)) "given there" (count (filter (fn [[[_ from] [s _]]] (and (= s one) (= shown (shows from)))) steps))])))) (flush))
(price "links only" []) (price "held" (:held state))
(def plain (if (= kind :places) (compiler/in-any-order [[:east :west] [:north :south] [:east :north :south :west]]) (rules/back [:more :less])))
(def true-half (looks-named #(not= half (first %))))
(def was (if (= kind :places)
  {"273e208's" [(rules/same [:follow] [:east] true-half) (rules/same [:east :north] [:follow] (looks-named #{[:north 3]})) (rules/same [:east :east :north] [:follow] (looks-named #{[:north 0]}))]
   "273e208's without the rule for north 3" [(rules/same [:follow] [:east] true-half) (rules/same [:east :east :north] [:follow] (looks-named #{[:north 0]}))]
   "273e208's without the rule for north 0" [(rules/same [:follow] [:east] true-half) (rules/same [:east :north] [:follow] (looks-named #{[:north 3]}))]
   "273e208's with follow = east everywhere too" [(rules/same [:follow] [:east] (looks-named (constantly true)))]
   "without both false rules" [(rules/same [:follow] [:east] true-half)]}
  {"273e208's" [(rules/same [:other-one] [:more] (into true-half (looks-named #{[:odd 0]})))]
   "without the odd look" [(rules/same [:other-one] [:more] true-half)]}))
(price "plain rules only" [(of plain)])
(doseq [[what more] was] (price what [(of (concat plain more))]))
(shutdown-agents) (System/exit 0)
