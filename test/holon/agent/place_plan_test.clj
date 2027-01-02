(ns holon.agent.place-plan-test
  "What a planner has to make of what `frames/generative-step` foretells: in small
  worlds worked out by hand, in others against going through all that may come,
  and on maps that were learned. Every world has a twin that is not space."
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.cutover-planning :as cutover]
            [holon.agent.decision :as decision]
            [holon.agent.efe :as efe]
            [holon.agent.efe-math :as efe-math]
            [holon.agent.place-plan :as plan]
            [holon.agent.table-world :as table]
            [holon.columns.elsewhere-test :as elsewhere]
            [holon.columns.frame-api :as frames]
            [holon.columns.generative-test :as generative]
            [holon.columns.looks :as looks]
            [holon.columns.walks :as walks]
            [holon.region.belief :as belief]
            [holon.rng :as rng]))

(defn- close?
  ([a b] (close? 1.0e-6 a b))
  ([off a b] (and (number? a) (number? b) (< (abs (- (double a) (double b))) (double off)))))

(defn- rollout [world belief signals opts]
  (plan/rollout world belief signals (merge {:step table/step} opts)))

(defn- all-of-it "A budget for exactly so many, if there are." [nodes] {:nodes nodes :least nodes})

;; ---- the cases that any planner over frames has to meet ----

(defn- as-written [more]
  (fn [world belief actions opts]
    (let [world (table/written world)]
      (rollout world (table/belief world (for [[place p] belief] [p place])) actions (merge opts more)))))

(defn- in-numbers
  "The same cases as calculations: every place is a power of 3 modulo 101, what is
  sensed of it are numbers as well, and what is done are operations."
  [plan]
  (fn [{:keys [places met] :as world} belief actions opts]
    (let [element (zipmap (keys places) (iterate #(mod (* 3 (long %)) 101) 1))
          operation {:left :double :right :add-one :back :invert}
          times-7 (fn [sensed] (mapv #(mod (* 7 (long %)) 1009) sensed))
          renamed (fn [given] (if (map? given) (update-keys given #(operation % %)) given))
          {:keys [efes chosen]}
          (plan (assoc world
                       :places (into {} (for [[place {:keys [sensed next]}] places]
                                          [(element place)
                                           {:sensed (times-7 sensed)
                                            :next (into {} (for [[action to] next] [(operation action) (element to to)]))}]))
                       :met (for [[place outcome times] met] [(element place) outcome times]))
                (update-keys belief element) (mapv operation actions)
                (reduce (fn [opts k] (cond-> opts (contains? opts k) (update k renamed))) opts
                        [:costs :root-costs :intrinsic-bonus :action-durations :root-action-durations]))
          back (set/map-invert operation)]
      {:efes (update-keys efes back) :chosen (back chosen)})))

(deftest the-cases-of-the-cutover
  (doseq [by [nil :sweep :search] case cutover/cases]
    (testing (or by "as needed")
      (let [plan (as-written (if by {:by by} {}))]
        (testing "as written" (case plan))
        (testing "as calculations" (case (in-numbers plan)))))))

;; ---- small worlds, by hand ----
;; What is wanted comes of one place only, and is preferred by 0.8 to 0.2. So
;; arriving there costs -log 0.8 = 0.2231435513 and elsewhere -log 0.2 =
;; 1.6094379124. What follows counts 0.9, so that staying there for ever comes to
;; 0.2231435513 / 0.1 = 2.2314355131, never getting there to 16.0943791243, and
;; getting there with the n-th step to
;;   1.6094379124 * (1 - 0.9^(n-1)) / 0.1 + 0.9^(n-1) * 2.2314355131

(def ^:private wanted
  "Only what is preferred counts, not what the agent is told of where it is."
  (merge {:gamma 0.9 :preferences [(Math/log 0.2) (Math/log 0.8)] :info-gain-weight 0.0} efe-math/no-parameter-learning))

(def ^:private lost 16.0943791243)
(def ^:private in-steps {1 2.2314355131 2 3.6177298743 3 4.8653947993 4 5.9882932318 5 6.9989018210 6 7.9084495514 7 8.7270425087 12 11.7440405261})

(defn- wanted-at [goal places]
  (into {} (for [place places] [place {:outcome (if (= goal place) {1 1.0} {0 1.0})}])))

(defn- rooms
  "Five rooms in a row, and what is wanted is in the last. The door to it is
  opened in the first one, by a lever or with a key that is found there."
  [by before]
  {nil (merge {:shows (into {} (for [i (range 5)] [i {:look i}]))
               :leads (into {} (for [i (range 5)] [i {:on (min 4 (inc i)) :back (max 0 (dec i)) :use i}]))
               :outcomes (wanted-at 4 (range 5))}
              (if (= :agent by)
                {:agent {:held ({:closed :none :open :key} before)}
                 :needs {3 {:on {:agent {:held #{:key}}}}}
                 :changes [{:by :use :at 0 :then {:agent {:held :key}}}]}
                {:shows (assoc (into {} (for [i (range 5)] [i {:look i}])) 0
                               {:look ({:closed :up :open :down :unknown {:up 0.5 :down 0.5}} before)})
                 :needs {3 {:on {:there {0 {:look #{:down}}}}}}
                 :changes [{:by :use :at 0 :then {:here {:look :down}}}]}))})

(defn- numbers
  "Counting and doubling modulo 4 or 5. It can be changed at 0, and is written
  there or kept in a register. What is wanted is 4, which is only there modulo 5."
  [by before]
  (let [modulo (fn [n] (into {} (for [x (range 5)] [x {:next (mod (inc x) n) :double (mod (* 2 x) n) :swap x}])))
        modulus ({:closed :four :open :five :unknown {:four 0.5 :five 0.5}} before)
        five (if (= :agent by) {:agent {:register #{:five}}} {:there {0 {:look #{:five}}}})]
    {nil (merge {:shows (cond-> (into {} (for [x (range 5)] [x {:look x}])) (= :there by) (assoc 0 {:look modulus}))
                 :leads (modulo 5) :else (modulo 4)
                 :needs (into {} (for [x (range 5)] [x {:next five :double five}]))
                 :outcomes (wanted-at 4 (range 5))
                 :changes [{:by :swap :at 0 :then (if (= :agent by) {:agent {:register :five}} {:here {:look :five}})}]}
                (when (= :agent by) {:agent {:register modulus}}))}))

(def ^:private signals {"rooms" [:on :back :use] "numbers" [:next :double :swap]})

(defn- followed
  "The places on the way of an agent that acts on its plans, in a world that it knows."
  [world signals from steps]
  (loop [now (table/belief world [[1.0 from]]) path [from]]
    (if (= steps (dec (count path))) path
        (let [{:keys [chosen]} (rollout world now signals wanted)
              [to] (:hypotheses (table/step world now chosen {}))]
          (recur [to] (conj path (:place to)))))))

(deftest what-has-to-be-done-elsewhere-first-is-done-first
  (doseq [by [:there :agent]
          [name world [closed-signal closed-steps closed-path] [open-signal open-steps open-path]]
          [["rooms" rooms [:back 7 [2 1 0 0 1 2 3 4]] [:on 2 [2 3 4]]]
           ;; 2 * 2 = 0 modulo 4, and there it is changed. Then 1, 2, and 2 * 2 = 4
           ["numbers" numbers [:double 5 [2 0 0 1 2 4]] [:double 1 [2 4]]]]
          [before signal n path] [[:closed closed-signal closed-steps closed-path] [:open open-signal open-steps open-path]]]
    (testing [name by before]
      (let [world (world by before)
            {:keys [efes chosen complete? left-out]} (rollout world (table/belief world [[1.0 2]]) (signals name) wanted)]
        (is (= signal chosen) efes)
        (is (close? (in-steps n) (get efes signal)) efes)
        (is (= [true 0.0] [complete? left-out]))
        (is (= path (followed world (signals name) 2 n)))))))

(deftest what-was-changed-is-still-so-on-coming-back
  ;; The way on is open only if what is changed at :a shows there, and changing it
  ;; leads away from :a. In the rooms it is one step back, for the numbers there
  ;; are two, 3 + 1 = 0 and 0 + 1 = 1, modulo 4
  (let [stay (fn [place signals] (zipmap signals (repeat place)))]
    (doseq [[name world from change signals n]
            [["rooms" (fn [look]
                        {:shows {:a {:look look} :b {:look 1} :c {:look 2}}
                         :leads {:a {:use :b :back :a :up :c} :b {:use :b :back :a :up :b} :c (stay :c [:use :back :up])}
                         :needs {:a {:up {:shows {:look #{:changed}}}}}
                         :changes [{:by :use :at :a :then {:here {:look :changed}}}]
                         :outcomes (wanted-at :c [:a :b :c])})
              :a :use [:use :back :up] 3]
             ["numbers" (fn [look]
                          {:shows {0 {:look 0} 1 {:look look} 2 {:look 2} 3 {:look 3} :i {:look :i}}
                           :leads (assoc (into {} (for [x (range 4)] [x {:next (mod (inc x) 4) :rewrite (if (= x 1) 3 x) :root (if (= x 1) :i x)}]))
                                         :i (stay :i [:next :rewrite :root]))
                           :needs {1 {:root {:shows {:look #{:changed}}}}}
                           :changes [{:by :rewrite :at 1 :then {:here {:look :changed}}}]
                           :outcomes (wanted-at :i [0 1 2 3 :i])})
              1 :rewrite [:next :rewrite :root] 4]]]
      (testing name
        (let [efes (fn [look] (let [world {nil (world look)}] (:efes (rollout world (table/belief world [[1.0 from]]) signals wanted))))]
          (is (close? (in-steps n) (get (efes :as-it-was) change)) (efes :as-it-was))
          (is (close? (in-steps 1) (get (efes :changed) (peek signals))) "no need to change it"))))))

(deftest what-the-agent-has-and-what-others-show-counts-from-the-start
  ;; A way is open at the start and closed by a signal, for good in the rooms. The
  ;; numbers are counted, and only an even count can be halved
  (doseq [[name signals from way close n leads changes]
          [["rooms" [:on :drop] 0 :on :drop nil {0 {:on 1 :drop 0} 1 {:on 1 :drop 1}}
            (fn [where channel] [{:by :drop :then {where {channel :no}}}])]
           ["numbers" [:half :count] 4 :half :count 3 {4 {:half 2 :count 4} 2 {:half 2 :count 2}}
            (fn [where channel] (for [[is then] [[:yes :no] [:no :yes]]
                                      :let [guard (if (= :agent where) {:agent {channel #{is}}} {:there {where {channel #{is}}}})]]
                                  {:by :count :if guard :then {where {channel then}}}))]]
          [where channel] [[:agent :held] [:elsewhere :look]]]
    (testing [name where]
      (let [goal (get-in leads [from way])
            world (fn [is] {nil (merge {:shows {from {:look 0} goal {:look 1} :elsewhere {:look (if (= :agent where) 0 is)}}
                                        :leads (assoc leads :elsewhere {way :elsewhere close :elsewhere})
                                        :needs {from {way (if (= :agent where) {:agent {channel #{:yes}}} {:there {where {channel #{:yes}}}})}}
                                        :changes (vec (changes where channel))
                                        :outcomes (wanted-at goal [from goal :elsewhere])}
                                       (when (= :agent where) {:agent {channel is}}))})
            efes (fn [is] (let [world (world is)] (:efes (rollout world (table/belief world [[1.0 from]]) signals wanted))))]
        (is (close? (in-steps 1) (get (efes :yes) way)) (efes :yes))
        (is (close? (in-steps n lost) (get (efes :yes) close)) (efes :yes))
        (when n (is (close? (in-steps 2) (get (efes :no) close)) (efes :no)))))))

(defn- unknown [weight] {:place nil :weight weight :features {} :overlay {}})

(defn- teaching
  "A `step` that tells something else of what so many tries teach, `(as tries lessons)` for each list of these."
  [step as]
  (fn [world belief signal {:keys [tries] :as budget}]
    (-> (step world belief signal budget) (update :transition-novelty (partial as tries))
        (update :hypotheses (partial mapv (fn [h] (cond-> h (:parameter-novelty h) (update :parameter-novelty update-vals (partial as tries)))))))))
(defn- told-of-the-unknown "`table/step`, but it tells that the unknown `teaches` so much, if that is not nil." [teaches]
  (fn [& given] (update (apply table/step given) :hypotheses (partial mapv #(cond-> % (and teaches (nil? (:place %))) (assoc :parameter-novelty {:outcome [teaches]}))))))
(defn- nothing-cut [steps] {:certain 1.0 :budget (merge (all-of-it 100000) {:beam 1000 :steps steps :tries steps :histories 100000 :apart 100000})})
(defn- nothing-at-all [_ _] [])
(defn- each-as-the-first [tries lessons] (vec (repeat tries (first lessons))))

(deftest what-was-changed-before-is-so-from-the-start
  ;; What a place shows is changed at another one, and opens the way on from there. If
  ;; that was done, and the agent was not there since, only the overlay tells of it
  (doseq [[name world [change there :as signals] from place open back]
          [["rooms" {:shows {:hall {:look 0} :yard {:look :shut} :garden {:look 1}} :outcomes (wanted-at :garden [:hall :yard :garden])
                     :leads {:hall {:pull :hall :go :yard :through :hall} :yard {:pull :yard :go :hall :through :garden} :garden {:pull :garden :go :garden :through :garden}}
                     :needs {:yard {:through {:shows {:look #{:open}}}}}
                     :changes [{:by :pull :at :hall :then {:yard {:look :open}}}]}
            [:pull :go :through] :hall :yard :open 4]
           ;; the modulus is written at 2 here, and changed at 1. As long as it is 4, 2 * 2 = 0
           ;; and 0 + 1 = 1, so to change it and to come to 2 * 2 = 4 takes 5 from there
           ["numbers" (let [five {:there {2 {:look #{:five}}}}]
                        (assoc (get (numbers :there :closed) nil) :shows {0 {:look 0} 1 {:look 1} 2 {:look :four} 3 {:look 3} 4 {:look 4}}
                               :needs (into {} (for [x (range 5)] [x {:next five :double five}]))
                               :changes [{:by :swap :at 1 :then {2 {:look :five}}}]))
            [:swap :double :next] 1 2 :five 5]]]
    (testing name
      (let [world {nil world} [now] (table/belief world [[1.0 from]]) done (assoc now :overlay {:places {place {:look open}}})
            plan (fn [belief] (rollout world belief signals (assoc wanted :budget (all-of-it 64))))]
        (testing "what is so at a place where the agent is not"
          (let [{:keys [efes chosen]} (plan [now])]
            (is (= change chosen) efes)
            (is (close? (in-steps 3) (efes change)) efes))
          (let [{:keys [efes chosen complete?]} (plan [done])]
            (is (= [there true] [chosen complete?]) efes)
            (is (close? (in-steps 2) (efes there)) efes)
            (is (close? (in-steps 3) (efes change)) "to do it again changes nothing")))
        (testing "and may be so or not, next to what was too unlikely to be asked for"
          ;; it finds out there, and has to go back if it is not. What it is not known of,
          ;; 0.2, comes to 9.1629073187 for ever
          (doseq [[so not-so best] [[0.6 0.2 there] [0.2 0.6 change]]
                  :let [{:keys [efes chosen left-out]} (plan [(assoc done :weight so) (assoc now :weight not-so) (unknown 0.2)])]]
            (is (= best chosen) efes)
            (is (close? (+ (* 0.8 (in-steps 3)) (* 0.2 9.1629073187)) (efes change)) efes)
            (is (close? (+ (* 0.8 1.6094379124) (* 0.9 (+ (* so (in-steps 1)) (* not-so (in-steps back)))) (* 0.2 9.1629073187)) (efes there)) efes)
            (is (close? 0.2 left-out) left-out)))))))

(deftest what-is-not-known-is-tried-once
  ;; It is even whether the way is open. If it is not, the agent knows from then
  ;; on, and goes to open it. In the rooms that takes 8 steps, 9.4637761702, for
  ;; the numbers 4 from 3 + 1 = 0 on, 5.9882932318. So it comes to
  ;;   0.5 * 2.2314355131 + 0.5 * (1.6094379124 + 0.9 * 9.4637761702) = 6.1791359894
  ;;   0.5 * 2.2314355131 + 0.5 * (1.6094379124 + 0.9 * 5.9882932318) = 4.6151686671
  ;; Who expected it to be even again would try for ever, for 3.4917031142
  (doseq [[name world way expected next-one] [["rooms" rooms :on 6.1791359894 :back] ["numbers" numbers :next 4.6151686671 :swap]]]
    (testing name
      (let [world (world :there :unknown) now (table/belief world [[1.0 3]])
            {:keys [efes chosen complete?]} (rollout world now (signals name) wanted)
            closed (filterv #(and (:place %) (not= 4 (:place %))) (:hypotheses (table/step world now way {})))]
        (is (= [way true] [chosen complete?]) efes)
        (is (close? expected (get efes way)) efes)
        (is (= next-one (:chosen (rollout world closed (signals name) wanted))))))))

(deftest in-thought-nothing-is-learned
  ;; The same ways, and as likely to be open, by a step that does not tell what is found
  ;; out by trying. Then the agent is where it was after a try that failed, the next one
  ;; is as likely to work, and it expects to try until it does:
  ;;   V = 0.5 * 2.2314355131 + 0.5 * (1.6094379124 + 0.9 * V) = 1.9204367128 / 0.55 = 3.4917031142
  ;; instead of 6.1791359894 and 4.6151686671. That is as far as it goes, and no mistake
  (doseq [[name world way] [["rooms" rooms :on] ["numbers" numbers :next]]]
    (testing name
      (let [world (assoc-in (world :there :open) [nil :leads 3 way] [[0.5 4] [0.5 3]])
            now (table/belief world [[1.0 3]]) {:keys [efes chosen]} (rollout world now (signals name) wanted)
            failed (filterv #(= 3 (:place %)) (:hypotheses (table/step world now way {})))]
        (is (= way chosen) efes)
        (is (close? 3.4917031142 (get efes way)) efes)
        (is (= [1 efes] [(count failed) (:efes (rollout world failed (signals name) wanted))]) "as if it had not been tried")))))

(deftest what-comes-of-it-tells-places-apart-that-look-the-same
  ;; Two places look the same, and what is wanted is at one of them. One signal
  ;; leads from each to the other, one leaves the agent where it is
  (doseq [[name a b stay cross] [["rooms" :left-room :right-room :wait :through] ["numbers" -1 1 :keep :negate]]
          alike? [true false]]
    (testing [name (if alike? "alike" "not alike")]
      (let [world {nil {:shows {a {:look 0} b {:look (if alike? 0 1)}} :outcomes (wanted-at b [a b])
                        :leads {a {stay a cross b} b {stay b cross a}}}}
            efes (fn [places opts] (:efes (rollout world (table/belief world places) [stay cross] (merge wanted opts))))
            unsure [[0.5 a] [0.5 b]]]
        (is (every? true? (map close? [(in-steps 2) (in-steps 1)] (map (efes [[1.0 a]] {}) [stay cross]))) "it is known what comes of each")
        ;; (1.6094379124 + 0.2231435513) / 2 + 0.9 * 2.2314355131, as it is known from then on
        (is (every? #(close? 2.9245826937 %) (vals (efes unsure {}))) (efes unsure {}))
        (testing "which is worth log 2 = 0.6931471806 to who learns, once, however it is told"
          (is (every? #(close? 2.2314355131 %) (vals (efes unsure {:parameter-novelty-weight 1.0 :info-gain-weight 1.0})))
              (efes unsure {:parameter-novelty-weight 1.0 :info-gain-weight 1.0})))))))

(deftest what-is-told-and-what-is-to-be-learned-does-not-hang-on-what-is-preferred
  ;; Two places look the same, and what comes of a signal there tells them apart, which is worth log 2 = 0.6931471806.
  ;; It teaches 0.2 nats of what is heard and 0.1 of the taste. One of these is preferred and hardly counts, the other one counts
  ;; twice, and one is not preferred at all. Whatever tells it, it is as much in nats
  (doseq [[name a b stay] [["rooms" :left-room :right-room :wait] ["numbers" -1 1 :keep]]
          [what tells] [["what is preferred" {:sound true}] ["what counts twice" {:taste true}] ["what nobody prefers" {:smell true}] ["all of them the same" {:sound true :taste true :smell true}]]
          by [nil :sweep :search]]
    (testing [name what (or by "as needed")]
      (let [comes (fn [value] (into {} (for [sense [:sound :taste :smell]] [sense {(if (tells sense) value 0) 1.0}])))
            world {nil {:shows {a {:look 0} b {:look 0}} :leads {a {stay a} b {stay b}} :outcomes {a (comes 0) b (comes 1)}
                        :teaches (zipmap [a b] (repeat {stay {:sound [0.2] :taste [0.1] :smell [0.3]}}))}}
            opts {:gamma 0.0 :preferences {:sound [0.0 1.0] :taste [0.0 0.0]} :modality-weights {:sound 0.25 :taste 2.0} :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :transition-novelty-weight 0.0}
            told (fn [more] (get-in (rollout world (table/belief world [[0.5 a] [0.5 b]]) [stay] (merge opts (when by {:by by}) more)) [:candidate-scores stay :terms]))
            {:keys [info-gain parameter-novelty total-efe modality-terms]} (told {})]
        (is (close? 0.6931471806 info-gain) info-gain)
        (is (close? 0.6 parameter-novelty) "also what there is to learn of the smell")
        (is (close? (- (:total-efe (told (assoc efe-math/no-parameter-learning :info-gain-weight 0.0))) 0.6931471806 0.6) total-efe) total-efe)
        (is (every? true? (map close? [0.2 0.1] (map #(get-in modality-terms [% :parameter-novelty]) [:sound :taste]))) modality-terms)))))

(deftest what-several-things-tell-is-told-once
  ;; What is heard and the taste are right in 8 of 10 cases, each by itself. The first tells log 2 less the entropy of 0.8 and
  ;; 0.2, 0.6931471806 - 0.5004024235 = 0.1927447571. Both agree in 0.34 of all cases on one place, in 0.34 on the other, and
  ;; differ in 0.32, so together they tell 1.3200166381 - 2 * 0.5004024235 = 0.3192117911, and the second one the 0.1264670340 that
  ;; is not told yet. If a third thing says the same as the first it tells nothing
  (doseq [[name a b stay] [["rooms" :left-room :right-room :wait] ["numbers" -1 1 :keep]]]
    (testing name
      (let [right (fn [value] {value 0.8 (- 1 value) 0.2}) version (fn [more] {:shows {a {:look 0} b {:look 0}} :leads {a {stay a} b {stay b}} :outcomes (into {} (for [[place value] {a 0 b 1}] [place (merge {:sound (right value) :taste (right value)} (more value))]))})
            told (fn [more] (let [world {nil (version more)}]
                              (get-in (rollout world (table/belief world [[0.5 a] [0.5 b]]) [stay] {:gamma 0.0 :preferences {:sound [0.0 0.0] :taste [0.0 0.0]} :parameter-novelty-weight 1.0 :info-gain-weight 1.0}) [:candidate-scores stay :terms])))
            {:keys [info-gain modality-terms]} (told (constantly {}))]
        (is (close? 0.3192117911 info-gain) info-gain)
        (is (every? true? (map close? [0.1927447571 0.1264670340] (map #(get-in modality-terms [% :info-gain]) [:sound :taste]))) modality-terms)
        (testing "and never more than there is to know"
          (let [{:keys [info-gain modality-terms]} (told (fn [value] {:smell {value 1.0} :touch {value 1.0}}))]
            (is (close? 0.6931471806 info-gain) info-gain)
            (is (close? 0.1927447571 (get-in modality-terms [:sound :info-gain])) "what comes first is not less for that")))))))

(deftest what-one-does-not-tell-of-may-be-anything
  ;; By one of them the smell is :pine, in all cases, by the other nothing is known of it. Then it may be that or something
  ;; else, as likely as each other. If it is :pine, that is 1 to 0.5, and so the entropy of 2/3 and 1/3 is left in 0.75 of
  ;; all cases: 0.6931471806 - 0.75 * 0.6365141683 = 0.2157615543
  (doseq [[name a b stay] [["rooms" :left-room :right-room :wait] ["numbers" -1 1 :keep]]]
    (testing name
      (let [world {nil {:shows {a {:look 0} b {:look 0}} :leads {a {stay a} b {stay b}} :outcomes {a {:sound {0 1.0} :smell {:pine 1.0}} b {:sound {0 1.0}}}}}
            told (get-in (rollout world (table/belief world [[0.5 a] [0.5 b]]) [stay] {:gamma 0.0 :preferences {:sound [0.0 0.0]} :parameter-novelty-weight 1.0 :info-gain-weight 1.0}) [:candidate-scores stay :terms :info-gain])]
        (is (close? 0.2157615543 told) told)))))

(deftest what-is-told-and-what-is-left-to-learn-is-all-that-a-step-tells
  ;; Of two places that look the same nobody knows how likely it is what comes there. By the first it came 3 to 1, by the
  ;; second 1 to 1, prior included, and it is even which it is. So 0 is expected with 0.625, of which the entropy is 0.6615632382.
  ;; Who knew the place and how likely it is there would be left with psi(5) - 0.75 psi(4) - 0.25 psi(2) = 0.4583333333 at the
  ;; first and psi(3) - psi(2) = 0.5 at the second, 0.4791666667 on average. The rest, 0.1823965715, is all that it can tell of both:
  ;; 0.0338220756 of the place and (0.1040018113 + 0.1931471806) / 2 = 0.1485744960 of how likely it is
  (doseq [[name a b stay] [["rooms" :left-room :right-room :wait] ["numbers" -1 1 :keep]] by [nil :sweep :search]]
    (testing [name (or by "as needed")]
      (let [counts {a [3.0 1.0] b [1.0 1.0]} teaches {a 0.1040018113 b 0.1931471806}
            world {nil {:shows {a {:look 0} b {:look 0}} :leads {a {stay a} b {stay b}}
                        :outcomes (update-vals counts (fn [[x y]] {:outcome {0 (/ x (+ x y)) 1 (/ y (+ x y))}}))
                        :teaches (update-vals teaches (fn [nats] {stay {:outcome [nats]}}))}}
            comes-to (fn [opts] (get-in (rollout world (table/belief world [[0.5 a] [0.5 b]]) [stay] (merge {:gamma 0.0 :preferences [0.0 0.0]} (when by {:by by}) opts)) [:efes stay]))
            nothing (comes-to (assoc efe-math/no-parameter-learning :info-gain-weight 0.0)) less (fn [opts] (- nothing (comes-to opts)))]
        (is (close? 0.1823965715 (less {:parameter-novelty-weight 1.0 :info-gain-weight 1.0})) "both, and nothing twice")
        (testing "without one of them it is the other one"
          (is (close? 0.1485744960 (less {:parameter-novelty-weight 1.0 :info-gain-weight 0.0})))
          (is (close? 0.0338220756 (less {:parameter-novelty-weight 1.0 :info-gain-weight 1.0 :step (teaching table/step nothing-at-all)}))))))))

;; Two that look the same as far as one goes, and a sign a few steps away that tells which of them it is. The other way there is
;; something a little better than usual, which is not worth more than to know
(def ^:private two-alike
  {"rooms" {:signals [:down :up] :from 20 :leads (fn [n i] {:down (max 0 (dec i)) :up (min (dec n) (inc i))})}
   "numbers" {:signals [:halve :double] :from 1024 :leads (fn [n x] {:halve (if (= 0 (mod x 2)) (quot x 2) x) :double (if (< (* 2 x) n) (* 2 x) x)}) :places (take 32 (iterate #(* 2 %) 1))}})
(defn- with-a-sign "Two of these with so many places, and where the sign is, `far` steps up. What comes elsewhere and `near-by` is told." [name far & [elsewhere near-by]]
  (let [{:keys [signals from leads places]} (two-alike name) places (or places (range 60)) n (inc (apply max places)) at (.indexOf (vec places) from) sign (nth places (+ at far)) near (nth places (dec at))
        version (fn [says] {:shows (into {} (for [i places] [i {:look (if (= i sign) says [:usual i])}])) :leads (into {} (for [i places] [i (if (= i near) (zipmap signals (repeat near)) (leads n i))]))
                            :outcomes (into {} (for [i places] [i {:outcome (if (= i near) (or near-by {0 0.49 1 0.51}) (or elsewhere {0 0.5 1 0.5}))}]))})]
    {:world {:a (version :this) :b (version :that)} :signals signals :belief [[0.5 from :a] [0.5 from :b]]}))

(deftest who-learns-nothing-still-finds-out-where-it-is
  ;; P2-1. To be told which of two it is comes to log 2 also if nothing is learned of the world by that
  (doseq [name (keys two-alike) by [nil :search] :let [{:keys [world signals belief]} (with-a-sign name 1) told (fn [more] (rollout world (table/belief world belief) signals (merge wanted {:preferences [0.0 1.0] :info-gain-weight 1.0} (when by {:by by}) more)))
                                                       {:keys [chosen candidate-scores]} (told {}) {:keys [terms]} (candidate-scores (peek signals))]]
    (testing [name by]
      (is (= (peek signals) chosen))
      (is (close? 0.6931471806 (:info-gain terms)))
      (is (close? 0.6931471806 (- (get-in (told {:info-gain-weight 0.0}) [:candidate-scores (peek signals) :terms :total-efe]) (:total-efe terms))) "and it counts")
      (is (= [0.0 0.0] ((juxt :outcome-novelty :transition-novelty) terms)))
      (is (= (first signals) (:chosen (told {:info-gain-weight 0.0}))) "unless nothing is to count but what is preferred"))))

(deftest it-looks-as-far-as-there-may-be-something-to-know
  ;; P2-4.1. What was not looked at yet may tell where it is. So it is not settled that something near is best, though nothing better
  ;; than what comes there can come anywhere, and a little less on the way
  (doseq [name (keys two-alike) learns? [false true] far [5 7 9]
          :let [{:keys [world signals belief]} (with-a-sign name far {0 1.0} {1 1.0})
                told (fn [budget] (rollout world (table/belief world belief) signals (cond-> (merge wanted {:gamma 0.95 :preferences [0.0 0.02] :info-gain-weight 1.0 :budget budget}) learns? (assoc :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :step (told-of-the-unknown 0.0)))))
                all (told {:nodes 1000 :least 1000}) found (told {:nodes 1000 :least 4})]]
    (testing [name learns? far]
      (is (= [(peek signals) :all-seen] ((juxt :chosen :stopped) all)) "the sign is worth it")
      (is (= (:chosen all) (:chosen found)))
      (is (close? (get-in all [:efes (:chosen all)]) (get-in found [:efes (:chosen all)]))))))

;; A long way on which chance decides with each step on which of two sides it is, which look the same. At its end it is told each time
;; which side it was, and then chance decides again. The other way there is what is preferred the most, and nothing to know
(def ^:private two-sides
  {"rooms" [[:down :up] :nook (fn [i side] [(if side :left :right) i])] "numbers" [[:halve :double] 0 (fn [i side] (* (if side 1 -1) (bit-shift-left 1 i)))]})

(deftest what-chance-leaves-open-is-to-be-known-each-time
  ;; P2-4.1. Each step costs 0.15 more than where nothing happens, so 3.0 in all, and to be told log 2 in every second step from the
  ;; 12th on comes to 0.6931471806 * 0.95^12 / (1 - 0.95^2) = 3.84. To be told once is not worth to go on for that long
  ;; It makes no difference whether chance has a say in what it sees first, or only from the 8th step on
  (doseq [[name [[back on :as signals] near at]] two-sides learns? [false true] begins [1 8]]
    (testing [name learns? begins]
      (let [n 12 either (fn [i] (if (< i begins) (at i true) [[0.5 (at i true)] [0.5 (at i false)]])) way (for [i (range 1 (inc n)) side [true false]] [i side (at i side)]) ends {true (at 40 true) false (at 40 false)}
            world {nil {:shows (into {near {:look :near} (ends true) {:look :this} (ends false) {:look :that}} (for [[i _ place] way] [place {:look i}]))
                        :leads (into {near {back near on near}} (concat (for [[i side place] way] [place {back (if (= 1 i) near (either (dec i))) on (if (= n i) (ends side) (either (inc i)))}])
                                                                        (for [side [true false]] [(ends side) {back (either n) on (either n)}])))
                        :outcomes (assoc (into {(ends true) {:outcome {0 1.0}} (ends false) {:outcome {0 1.0}}} (for [[_ _ place] way] [place {:outcome {0 1.0}}])) near {:outcome {1 1.0}})}}
            told (fn [budget] (rollout world (table/belief world [[1.0 (at 1 true)]]) signals (cond-> (merge wanted {:gamma 0.95 :preferences [0.0 0.15] :info-gain-weight 1.0 :budget budget}) learns? (assoc :parameter-novelty-weight 1.0 :step (told-of-the-unknown 0.0)))))
            all (told {:nodes 1000 :least 1000}) found (told {:nodes 1000 :least 4})]
        (is (= [on :all-seen] ((juxt :chosen :stopped) all)) (:efes all))
        (is (= on (:chosen found)) [(:stopped found) (:situations found)])
        (is (close? (get-in all [:efes on]) (get-in found [:efes on])))
        (is (= back (:chosen (told {:nodes 1000 :steps 11}))) "it is not worth it if it never gets there")))))

(deftest what-is-not-known-tells-nothing-of-where-it-was
  ;; P2-2. By one way to see it a signal leads somewhere, by the other nobody knows where. What shows there may be the same.
  ;; If it is left out as only so many are asked for it is no other way. But of the half that is known both tell something
  (doseq [[name from to other signal] [["rooms" :hall :kitchen :cellar :down] ["numbers" 1 2 4 :power]] by [nil :search :sweep]
          [what ways expected budget] [["one of them" [[[1.0 to]] [[1.0 nil]]] 0.0 {}] ["a part" [[[1.0 to]] [[0.3 to] [0.7 nil]]] 0.0 {}] ["both in part" [[[0.5 to] [0.5 nil]] [[0.5 other] [0.5 nil]]] (* 0.5 0.6931471806) {}]
                                       ["left out" [[[1.0 to]] [[0.6 to] [0.4 other]]] 0.0 {:hypotheses 1}]]]
    (testing [name what by]
      (let [version (fn [ways] {:shows {from {:look 0} to {:look 1} other {:look 2}} :outcomes (wanted-at to [from to other nil]) :leads {from {signal ways} to {signal to} other {signal other}}})
            world (zipmap [:a :b] (map version ways)) world (update-vals world (fn [version] (assoc version :outcomes (zipmap [from to other nil] (repeat {:outcome {0 0.5 1 0.5}})))))
            told (get-in (rollout world (table/belief world [[0.5 from :a] [0.5 from :b]]) [signal] (merge wanted {:parameter-novelty-weight 1.0 :info-gain-weight 1.0 :budget budget} (when by {:by by}))) [:candidate-scores signal :terms :info-gain])]
        (is (close? expected told) told)))))

(deftest what-many-things-tell-is-told-apart-as-far-as-that-goes
  ;; P2-4.2. Each of these is right in 8 of 10 cases, so with n of them 2^n different things may come. What is not told apart is
  ;; not looked at, and it is told how many nats that may be
  (doseq [[name a b stay] [["rooms" :left-room :right-room :wait] ["numbers" -1 1 :keep]] by [nil :search]
          :let [told (fn [n budget] (let [things (range n) right (fn [value] (zipmap things (repeat {value 0.8 (- 1 value) 0.2})))
                                          world {nil {:shows {a {:look 0} b {:look 0}} :leads {a {stay a} b {stay b}} :outcomes {a (assoc (right 0) :sound {0 0.5 1 0.5}) b (assoc (right 1) :sound {0 0.5 1 0.5})}}}]
                                      (rollout world (table/belief world [[0.5 a] [0.5 b]]) [stay] (merge {:gamma 0.0 :preferences {:sound [0.0 0.0]} :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :budget budget} (when by {:by by})))))
                gains (fn [told] (get-in told [:candidate-scores stay :terms :info-gain])) all (told 7 {:apart 100000})]]
    (testing [name by]
      (is (= [true 0.0 0.0] ((juxt :complete? :uncounted :left-out) all)))
      (doseq [apart [1 2 8 32] :let [{:keys [complete? uncounted left-out efes] :as few} (told 7 {:apart apart})]]
        (is (< (gains few) (- (gains all) 1.0e-3)) "less is told")
        (is (false? complete?))
        (is (<= (- (gains all) (gains few)) (+ uncounted 1.0e-9)) "and no more is missing than it says")
        (is (<= -1.0e-9 (- (efes stay) (get-in all [:efes stay])) (+ uncounted 1.0e-9)))
        (is (< 0.0 left-out 1.0000001)))
      (is (apply < (map (comp gains (partial told 7)) [{:apart 1} {:apart 2} {:apart 8} {:apart 32} {:apart 128}])))
      (testing "without being asked for"
        (let [{:keys [complete? uncounted] :as many} (told 14 {})]
          (is (= [false true] [complete? (< 0.0 uncounted (gains many) 0.6931471806)])))))))

(deftest what-is-tried-anew-if-something-else-comes-of-it
  ;; P2-4.3. What the signal does at one place hangs on what was done at another. Tried before and after that are two things to try,
  ;; and each teaches what it does the first time. If it has nothing to do with it there is one
  (doseq [[name here there way change go] [["rooms" :gate :lever :through :pull :walk] ["numbers" 2 0 :double :swap :minus-2]] [matters? lessons] [[true 2] [false 1]] by [nil :search]]
    (testing [name matters?]
      (let [world {nil {:shows {here {:look 0} there {:look 1}} :leads {here {way here change here go there} there {way there change there go here}} :outcomes (zipmap [here there] (repeat {:outcome {0 0.5 1 0.5} :sound {0 1.0}}))
                        :teaches {here {way {:outcome [0.3]}}}
                        :changes [{:by change :at there :then {there {:look 2}}} {:by way :at here :if {:there {there {:look (if matters? #{2} #{3})}}} :then {:agent {:hand 1}}}]
                        :agent {:hand 0}}}
            opts {:gamma 0.9 :preferences {:outcome [0.0 0.0]} :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :transition-novelty-weight 0.0}
            efe (fn [opts] (get-in (rollout world (table/belief world [[1.0 here]]) [way change go] (merge opts (nothing-cut 5) (when by {:by by}))) [:efes way]))
            ;; it is tried, then done otherwise by going there and back, and tried again: 0.3 now and 0.3 * 0.9^4
            comes-to (- (efe (assoc opts :parameter-novelty-weight 0.0)) (efe opts))]
        (is (close? (if (= 2 lessons) (* 0.3 (+ 1.0 0.6561)) 0.3) comes-to) comes-to)
        ;; if it matters the agent may have something else about it by then, and is in another situation
        (when-not matters?
          (testing "how it looks where it leads to is nothing else to try"
            (let [world (assoc-in world [nil :teaches] {here {go {:outcome [0.3]}}}) efe (fn [weight] (get-in (rollout world (table/belief world [[1.0 here]]) [way change go] (merge opts (nothing-cut 5) {:parameter-novelty-weight weight} (when by {:by by}))) [:efes go]))]
              (is (close? 0.3 (- (efe 0.0) (efe 1.0)))))))))))

(deftest what-the-terms-say-is-what-was-counted
  ;; P2-4.4. If there is no room to tell apart what was tried, it may be better to let the first lesson go for a greater one later.
  ;; Then the first step does not teach anything that counts, and what is to come is what it is with that
  (doseq [[name a b way] [["rooms" :hall :kitchen :through] ["numbers" 1 -1 :negate]]]
    (testing name
      (let [world {nil {:shows {a {:look 0} b {:look 1}} :leads {a {way b} b {way b}} :outcomes (zipmap [a b] (repeat {:outcome {0 0.5 1 0.5}})) :teaches {a {way {:outcome [0.1]}} b {way {:outcome [0.5]}}}}}
            told (fn [histories] (get-in (rollout world (table/belief world [[1.0 a]]) [way] {:gamma 0.9 :preferences [0.0 0.0] :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :transition-novelty-weight 0.0 :budget {:steps 2 :histories histories}}) [:candidate-scores way]))
            later (fn [{:keys [efe terms]}] (- efe (:total-efe terms)))]
        (let [{:keys [terms] :as both} (told 100)]
          (is (close? 0.1 (:parameter-novelty terms)))
          (is (close? (* 0.9 (- 0.6931471806 0.5)) (later both))))
        (let [{:keys [terms efe uncounted] :as one} (told 1)]
          (is (close? (+ 0.6931471806 (* 0.9 (- 0.6931471806 0.5))) efe))
          (is (close? 0.0 (:parameter-novelty terms)) terms)
          (is (close? (* 0.9 (- 0.6931471806 0.5)) (later one)) "and what is to come does not make up for it")
          (is (close? 0.1 uncounted)))))))

;; P2-3. Where nothing is known nobody can be asked how signals lead on, also if it may be over by the next one, so that it is not
;; as good as certain what comes
(deftest a-way-from-where-nothing-is-known-asks-no-links
  (doseq [[name [from to] signal] [["rooms" [:hall :kitchen] :down] ["numbers" [1 2] :double]] belief [[[1.0 nil]] [[0.6 nil] [0.4 from]]] :let [asked (atom [])]]
    (testing [name belief]
      (let [world {nil {:shows {from {:look 0} to {:look 1}} :leads {from {signal to} to {signal to}} :outcomes (zipmap [from to nil] (repeat {:outcome {0 0.5 1 0.5} :over {0 0.7 1 0.3}}))}}
            unknown? (fn [[p place]] (if place (first (table/belief world [[p place]])) (unknown p)))
            {:keys [way]} (:focus (rollout world (mapv unknown? belief) [signal] {:preferences {:outcome [0.0 1.0] :over [0.0 0.0]} :ending {:over #{1}} :links (fn [_ place] (swap! asked conj place) (table/links world place))}))]
        (is (seq (doall way)))
        (is (every? some? @asked) @asked)))))

(def ^:private by-two
  "Two worlds in which two call each place by names of their own: from where a signal leads, and to where. In the last case the
  second does not know where that is."
  [["rooms" :down {:eye :hall :ear :low} {:eye :kitchen :ear :high} {:eye :cellar :ear :deep} {:eye :cellar}]
   ["numbers" :double {:mod-3 1 :mod-4 3} {:mod-3 2 :mod-4 2} {:mod-3 0 :mod-4 1} {:mod-3 0}]])

(deftest what-only-one-knows-tells-nothing-of-the-other
  ;; Two ways to see the world, as likely as each other, lead to places that look otherwise. That tells which it is, if
  ;; both know where that is by either. If one of them does not by one way, nobody can tell what it would sense there
  (doseq [[name signal from to other half-known] by-two]
    (testing name
      (let [told (fn [there] (let [version (fn [to look] {:shows {from {:look 0} to {:look look}} :outcomes (wanted-at to [from to]) :leads {from {signal to} to {signal to}}})
                                   world {:a (version to 1) :b (version there 2)}]
                               (get-in (rollout world (table/belief world [[0.5 from :a] [0.5 from :b]]) [signal] (merge wanted {:info-gain-weight 1.0})) [:candidate-scores signal :terms :info-gain])))]
        (is (close? (Math/log 2.0) (told other)))
        (is (close? 0.0 (told half-known)) (told half-known))))))

(deftest a-way-is-asked-for-by-each-name-of-a-place
  ;; Each tells by its own names how signals lead on and what that asks for. A step asks for all of it
  (doseq [[name signal from to] by-two :let [[[one at] [two at-too]] (seq from) elsewhere [two :elsewhere]]]
    (testing name
      (let [world {nil {:shows {from {[one :look] 0 [two :look] 5} to {[one :look] 1 [two :look] 6}} :outcomes (wanted-at to [from to]) :leads {from {signal to} to {signal to}}}}
            shows (fn [who & looks] {:shows {[who :look] (set looks)}}) asked (atom #{})
            way (fn [links] (reset! asked #{})
                  (let [{:keys [way ended]} (:focus (rollout world (table/belief world [[1.0 from]]) [signal] (assoc wanted :links (fn [_ named] (swap! asked conj named) (for [[on to guard] links :when (= on named)] {:signal signal :to to :guard guard})))))]
                    [ended (mapv (juxt :place :guard :to) way)]))
            on (fn [who] [who (from who)]) to-there (fn [who] [who (to who)])]
        (is (= [:goal [[from (merge-with merge (shows one 0) (shows two 5 7)) to]]]
               (way [[(on one) (to-there one) (shows one 0)] [(on two) (to-there two) (shows two 9)] [(on two) (to-there two) (shows two 5 7)]])))
        (is (contains? @asked (on one)))
        (is (every? (comp some? second) @asked) @asked)
        (is (= [:goal [[from {:at #{from} :there {elsewhere {:look #{1}}}} to]]]
               (way [[(on one) (to-there one) {:at #{(on one)}}] [(on two) (to-there two) {:at #{(on two)} :there {elsewhere {:look #{1}}}}]]))
            "both hold at this place, which is what they ask for together")
        (is (= [:goal [[from nil to]]] (way [[(on one) (to-there one) {:at #{[one :elsewhere]}}] [(on two) (to-there two) {:there {(on two) (:shows (shows two 9))}}]]))
            "what is there goes by each name as well")
        (doseq [[asked against?] [[(on two) true] [elsewhere false]]]
          (is (= against? (boolean (@#'plan/asks-otherwise? [{:place to :guard {:there {asked {:look #{1}}}} :to to :shows {:look 1}}] from {:look 1} {:look 2}))) "and so it is if something else showed there"))))))

(deftest what-differs-only-by-rounding-is-as-good
  ;; Which one is a little less then hangs on the order in which it was summed up. So it is the first, as if they were the same
  (doseq [[name [one other worse]] [["rooms" [:up :down :wait]] ["numbers" [:double :halve :negate]]] off [0.0 1.0e-12 -1.0e-12]
          :let [chosen (fn [efes] (:chosen (@#'plan/selection (mapv (fn [[signal efe]] [signal {:efe efe} 0]) efes) 1.0)))]]
    (testing [name off]
      (is (= one (chosen [[one 1.5] [other (+ 1.5 off)] [worse 1.6]])))
      (is (= one (chosen [[worse 1.6] [one 1.5] [other (+ 1.5 off)]])))
      (is (= other (chosen [[one (+ 1.5 1.0e-6)] [other 1.5]])) "but no more than by that"))))

(deftest what-was-not-looked-for-tells-nothing
  ;; By both ways to see it a signal leads to one place with 0.6. By one nothing is
  ;; known of the rest, by the other that is left out, as only one hypothesis is
  ;; asked for. The agent will not notice a difference, so it learns nothing
  (doseq [[name from to other signal] [["rooms" :hall :kitchen :cellar :down] ["numbers" 1 2 4 :power]]]
    (testing name
      (let [version (fn [rest] {:shows {from {:look 0} to {:look 1} other {:look 2}} :outcomes (wanted-at to [from to other])
                                :leads {from {signal [[0.6 to] [0.4 rest]]} to {signal to} other {signal other}}})
            world {:a (version nil) :b (version other)}
            told (fn [budget] (get-in (rollout world (table/belief world [[0.5 from :a] [0.5 from :b]]) [signal] (merge wanted {:parameter-novelty-weight 1.0 :info-gain-weight 1.0 :budget budget}))
                                      [:candidate-scores signal :terms :info-gain]))]
        (is (close? 0.0 (told {:hypotheses 1})) (told {:hypotheses 1}))
        ;; if it is told where that leads it knows which it was in 0.2 of all cases. Of the 0.2 where nothing is known of nobody can tell
        ;; how it differs, so it counts as if it knew that from the start: 0.8 * 0.6615632382 of 0.3 to 0.5, less 0.6 * log 2
        (is (close? 0.1133622822 (told {})) (told {}))))))

(deftest what-the-agent-has-about-it-tells-where-it-is
  ;; Two ways end somewhere, and it is even which of them where it is wanted. One
  ;; more signal gives the agent something in only one of the two cases. It is there
  ;; in 2 steps by that, 3.6177298743, and 0.5 * 2.2314355131 + 0.5 * 16.0943791243
  ;; = 9.1629073187 is what comes of trying one
  (doseq [[name world places [look-first & others :as signals]]
          [["rooms" (let [version (fn [good bad] {:shows {:hall {:look 0} :left {:look 1} :right {:look 1}} :agent {:held :nothing}
                                                  :leads (assoc (into {} (for [end [:left :right]] [end {:search end :go-left end :go-right end}])) :hall {:search :hall :go-left :left :go-right :right})
                                                  :changes (when (= :left good) [{:by :search :at :hall :then {:agent {:held :key}}}])
                                                  :outcomes (wanted-at good [:hall good bad])})]
                      {:a (version :left :right) :b (version :right :left)})
            [[0.5 :hall :a] [0.5 :hall :b]] [:search :go-left :go-right]]
           ;; 2 and 3 modulo 5 have the same square, but only twice 3 has a carry.
           ;; From 2 it takes 3 more to come to 0, from 3 it is 3 less
           ["numbers" {nil {:shows (into {} (for [x (range 5)] [x {:look (mod (* x x) 5)}])) :agent {:carry 0}
                            :leads (into {} (for [x (range 5)] [x (if (#{2 3} x) {:compare x :add-3 (mod (+ x 3) 5) :subtract-3 (mod (- x 3) 5)} {:compare x :add-3 x :subtract-3 x})]))
                            :changes [{:by :compare :at 3 :then {:agent {:carry 1}}}] :outcomes (wanted-at 0 (range 5))}}
            [[0.5 2] [0.5 3]] [:compare :add-3 :subtract-3]]]]
    (testing name
      (let [{:keys [efes chosen]} (rollout world (table/belief world places) signals wanted)]
        (is (= look-first chosen) efes)
        (is (close? (in-steps 2) (get efes look-first)) efes)
        (is (every? #(close? 9.1629073187 (get efes %)) others) efes)))))

(deftest what-is-left-to-learn-counts-while-the-agent-learns
  ;; Two ways to where all is the same, but that what comes of one of them would
  ;; still teach 0.3 nats
  (doseq [[name from known new signals] [["rooms" :hall :kitchen :attic [:down :up]] ["numbers" 1 2 3 [:double :triple]]]]
    (testing name
      (let [world {nil {:shows {from {:look 0} known {:look 1} new {:look 2}} :outcomes (wanted-at nil [from known new])
                        :leads {from (zipmap signals [known new]) known (zipmap signals (repeat known)) new (zipmap signals (repeat new))}
                        :teaches {from {(peek signals) {:outcome [0.3]}}}}}
            efes (fn [opts] (map (:efes (rollout world (table/belief world [[1.0 from]]) signals (merge wanted {:gamma 0.0} opts))) signals))]
        (is (every? true? (map close? [1.6094379124 1.6094379124] (efes {}))))
        (is (every? true? (map close? [1.6094379124 1.4594379124] (efes {:parameter-novelty-weight 0.5}))) (efes {:parameter-novelty-weight 0.5}))))))

(deftest a-step-counts-the-same-now-and-later
  ;; There is one place, and one signal that stays there. What is preferred counts
  ;; twice, [0 2] for what is heard and [1 0 0] for the taste, of which log (1 + e^2)
  ;; and log (e + 2) are 2.1269280110 and 1.5514447139. So what comes of it costs
  ;;   2.1269280110 - 0.75 * 2 = 0.6269280110 and 0.5 * (1.5514447139 - 0.5 * 1) = 0.5257223570
  ;; and with what it is worth by itself and its price
  ;;   0.7 * 1.1526503680 + 0.5 * 0.6 - 2 * 0.2 = 0.7068552576
  ;; What it teaches is in nats, whatever counts twice. It is less each time that this was tried before,
  ;;   0.3 * (0.2 + 0.1) + 0.25 * 0.4 = 0.19, then 0.3 * 0.05 + 0.25 * 0.1 = 0.04, and then nothing
  ;; So that comes to 0.5168552576, 0.6668552576 and 0.7068552576
  (doseq [[place signal] [[:hall :wait] [0 :square]]]
    (testing place
      (let [world {nil {:shows {place {:look 0}} :leads {place {signal place}}
                        :outcomes {place {:sound {0 0.25 1 0.75} :taste {0 0.5 1 0.5}}} :teaches {place {signal {:sound [0.2 0.05] :taste [0.1]}}} :leaving {place {signal [0.4 0.1]}}}}
            comes-to (fn [steps] (get-in (rollout world (table/belief world [[1.0 place]]) [signal]
                                                  {:preferences {:sound [0.0 1.0] :taste [0.5 0.0 0.0]} :beta 2.0 :modality-weights {:taste 0.5}
                                                   :risk-weight 0.7 :parameter-novelty-weight 0.3 :transition-novelty-weight 0.25
                                                   :costs {signal 0.6} :cost-weight 0.5 :intrinsic-bonus {signal 0.2} :intrinsic-weight 2.0
                                                   :gamma 0.5 :budget {:steps steps}}) [:efes signal]))]
        (is (close? 0.5168552576 (comes-to 1)) (comes-to 1))
        (is (close? (+ 0.5168552576 (* 0.5 0.6668552576)) (comes-to 2)) (comes-to 2))
        (is (close? (+ 0.5168552576 (* 0.5 0.6668552576) (* 0.25 0.7068552576)) (comes-to 3)) (comes-to 3))
        (is (close? (+ 0.5168552576 (* 0.5 0.6668552576) (* 0.5 0.7068552576)) (comes-to nil)) (comes-to nil))))))

(deftest what-is-recalled-is-nothing-to-learn
  ;; To give a signal is not worth more as it is recalled where that led, or what a place showed. On maps that were learned
  (doseq [name ["rooms" "algebra"]]
    (testing name
      (let [{:keys [state here looks world]} (@#'generative/back-again name) {:keys [signals]} world {:keys [place features] :as h} (assoc (apply max-key :weight (filter :place (frames/place-belief state))) :weight 1.0)
            ;; to be sure of the way to where there is something to learn is worth more, but no more than that itself
            sure (fn [signal to] (max 1.0e-9 (reduce + 0.0 (map :weight (filter #(= to (:place %)) (:hypotheses (frames/generative-step state [h] signal {})))))))
            efes (fn [h weight] (:efes (plan/rollout state [h] signals {:preferences {} :parameter-novelty-weight weight :transition-novelty-weight weight :budget {:steps 1}})))
            worth (fn [recalled] (let [h (cond-> h recalled (assoc :recalled recalled))] (merge-with - (efes h 0.0) (efes h 1.0)))) plain (worth nil) places (distinct (keep #(frames/place-ref state %) (range 200)))]
        (is (some #(< 0.1 %) (vals plain)) "there is something to learn")
        (doseq [signal signals to places p [0.5 1.0] :let [recalled (worth {:links {[place (update-vals features (comp key first)) signal to] p}})]]
          (is (<= (recalled signal) (+ (if (< (sure signal to) 0.01) (plain signal) (/ (plain signal) (sure signal to))) 1.0e-9)) [signal to p])
          (is (every? (fn [other] (close? 1.0e-9 (plain other) (recalled other))) (remove #{signal} signals))))
        (doseq [look looks :let [recalled (worth {:places {here look}})]] (is (every? #(<= (recalled %) (+ (plain %) 1.0e-9)) signals)))))))

(deftest to-try-the-same-again-teaches-less
  ;; All that may come is as good, which is log 2 = 0.6931471806 for each step, 6.9314718056 for ever.
  ;; One of the signals leads from one place to the other and back, and from the first that teaches 0.3 nats and
  ;; 0.1 more the second time. That is all there is to learn, 0.3 + 0.81 * 0.1 = 0.381. Who takes it for as
  ;; much on every visit goes to and fro for ever, for 0.3 / (1 - 0.81) = 1.5789473684
  (doseq [[name a b stay cross] [["rooms" :hall :kitchen :wait :through] ["numbers" 1 -1 :keep :negate]]
          [what teaches weights] [["what comes of it" {:teaches {a {cross {:outcome [0.3 0.1]}}}} {:parameter-novelty-weight 1.0 :info-gain-weight 1.0}]
                                  ["where it leads" {:leaving {a {cross [0.6 0.2]}}} {:parameter-novelty-weight 0.0 :transition-novelty-weight 0.5}]]
          by [nil :sweep :search]]
    (testing [name what (or by "as needed")]
      (let [world {nil (merge {:shows {a {:look 0} b {:look 1}} :leads {a {stay a cross b} b {stay b cross a}} :outcomes (wanted-at nil [a b])} teaches)}
            told (fn [at opts] (rollout world (table/belief world [[1.0 at]]) [stay cross] (merge wanted {:preferences [0.0 0.0]} weights (when by {:by by}) opts)))
            {:keys [efes chosen complete? uncounted]} (told a {})]
        (is (= [cross true 0.0] [chosen complete? uncounted]))
        (is (every? true? (map close? [(- 6.9314718056 (* 0.9 0.381)) (- 6.9314718056 0.381)] (map efes [stay cross]))) efes)
        (is (close? (- 6.9314718056 (* 0.9 0.381)) (get-in (told b {}) [:efes cross])))
        (testing "for as long as it looks ahead"
          ;; 0.6931471806 * (1 + 0.9 + 0.81) = 1.8784288594
          (is (close? (- 1.8784288594 0.381) (get-in (told a {:budget {:steps 3}}) [:efes cross])))
          (testing "and if it is only told how much one try teaches, that is all that counts"
            ;; the second one may teach as much, for all that is told, 0.81 * 0.3
            (let [{:keys [efes complete? uncounted]} (told a {:budget {:steps 3 :tries 1}})]
              (is (close? (- 1.8784288594 0.3) (efes cross)) efes)
              (is (close? 0.243 uncounted) uncounted)
              (is (false? complete?)))))))))

(def ^:private two-or-one
  "Where one way leads to two places where something was never tried, and the other one to a single
  one where there is a little more to learn. That is as far for each of them, and it takes five steps to try
  that and one of the others."
  [["rooms" [:left :right :look] 0 [:left :right]
    {0 {:left 1 :right 3 :look 0} 1 {:left 2 :right 0 :look 1} 2 {:left 2 :right 1 :look 2} 3 {:left 0 :right 3 :look 3}}
    {1 {:look {:outcome [0.5]}} 2 {:look {:outcome [0.5]}} 3 {:look {:outcome [0.52]}}} (+ 0.9 0.729)]
   ;; modulo 7 the inverse of 2 is 4, and that of 3 is 5, where there is nothing to learn. 5 * 3 = 1 leads back
   ["numbers" [:double :triple :invert] 1 [:double :triple]
    (into {} (for [x (range 1 7)] [x {:double (mod (* 2 x) 7) :triple (mod (* 3 x) 7) :invert (first (filter #(= 1 (mod (* x %) 7)) (range 1 7)))}]))
    {2 {:invert {:outcome [0.5]}} 4 {:invert {:outcome [0.5]}} 3 {:invert {:outcome [0.52]}}} (+ 0.9 0.81)]])

(deftest two-places-that-nobody-knows-count-for-more-than-one
  ;; Each step costs log 2, five of them 0.6931471806 * 4.0951 = 2.8385070189. By the first way both are tried,
  ;; which is 0.5 * (0.9 + 0.729) = 0.8145 in the rooms and 0.5 * (0.9 + 0.81) = 0.855 for the numbers. By the other
  ;; one it is 0.52 * 0.9, and with the fifth step 0.5 * 0.6561 as well, 0.79605. If a way could only bring one of
  ;; these in all, or each on every visit, the other way would be the better one in the rooms
  (doseq [[name signals from [both one] leads teaches tried] two-or-one by [nil :sweep :search]]
    (testing [name (or by "as needed")]
      (let [places (keys leads) world {nil {:shows (into {} (for [place places] [place {:look place}])) :leads leads :outcomes (wanted-at nil places) :teaches teaches}}
            {:keys [efes chosen complete? uncounted]} (rollout world (table/belief world [[1.0 from]]) signals (merge wanted {:preferences [0.0 0.0] :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :budget {:steps 5}} (when by {:by by})))]
        (is (= [both true 0.0] [chosen complete? uncounted]) efes)
        (is (close? (- 2.8385070189 (* 0.5 tried)) (efes both)) efes)
        (is (close? (- 2.8385070189 (* 0.52 0.9) (* 0.5 0.6561)) (efes one)) efes)))))

(deftest who-knows-nothing-goes-by-the-prices
  ;; Any outcome is as likely as any other, (1.6094379124 + 0.2231435513) / 2 =
  ;; 0.9162907319 for each step, 9.1629073187 for ever, and 0.1 more if the first
  ;; signal is the dear one
  (doseq [[dear cheap :as signals] [[:on :back] [:next :double]]
          [who belief opts] [["the engine" (frames/place-belief frames/nothing) {}]
                             ["a table" [{:place nil :weight 1.0 :features {} :overlay {}}] {:step table/step}]]]
    (testing [who signals]
      (let [{:keys [efes chosen fallback? complete?] :as result} (plan/rollout (when-not (:step opts) frames/nothing) belief signals (merge wanted {:costs {dear 0.1}} opts))]
        (is (every? true? (map close? [9.2629073187 9.1629073187] (map efes signals))) efes)
        (is (= [cheap true true] [chosen fallback? complete?]))
        (is (= belief (:state-belief result) (get-in result [:candidate-scores cheap :trace 0 :next-state-belief])))
        (doseq [order [signals (vec (reverse signals))]]
          (is (= (first order) (:chosen (plan/rollout (when-not (:step opts) frames/nothing) belief order (merge wanted opts)))) "the first if they cost the same")))))
  (testing "or by what is usual, if the step tells that"
    ;; 0.9 * 1.6094379124 + 0.1 * 0.2231435513 = 1.4708084763 for each step
    (let [usual (fn [_ _ _ _] {:hypotheses [{:place nil :weight 1.0 :features {} :overlay {} :outcome-dist {:outcome {0 0.9 1 0.1}}}] :complete? true})]
      (is (close? 14.7080847630 (get-in (plan/rollout nil [{:place nil :weight 1.0 :features {} :overlay {}}] [:a] (merge wanted {:step usual})) [:efes :a])))))
  (testing "but not who knows a little"
    (let [world {nil {:shows {0 {:look 0}} :leads {0 {:a 0}} :outcomes (wanted-at 0 [0])}}
          {:keys [efes fallback?]} (rollout world (into (table/belief world [[0.25 0]]) [{:place nil :weight 0.75 :features {} :overlay {}}]) [:a] wanted)]
      (is (false? fallback?))
      ;; 0.25 * 2.2314355131 + 0.75 * 9.1629073187
      (is (close? 7.4300393673 (:a efes)) efes))))

(deftest what-was-too-unlikely-to-be-asked-for-is-not-known
  ;; An agent may take a quarter for something that it does not tell of. One signal
  ;; can be given where it is otherwise, and stays there
  (doseq [[name place elsewhere stay other] [["rooms" :hall :cellar :wait :climb] ["numbers" 1 0 :square :before]]]
    (testing name
      (let [world {nil {:shows {place {:look 0}} :leads {place {stay place}} :outcomes (wanted-at place [place])}}
            [now] (table/belief world [[0.75 place]])
            ;; 0.9 * 1.6094379124 + 0.1 * 0.2231435513 = 1.4708084763 for each step, 14.7080847630 for ever
            usual (fn [& given] (update (apply table/step given) :hypotheses (partial mapv #(cond-> % (nil? (:place %)) (assoc :outcome-dist {:outcome {0 0.9 1 0.1}})))))]
        (doseq [[expected step] [[(+ (* 0.75 2.2314355131) (* 0.25 9.1629073187)) table/step] [(+ (* 0.75 2.2314355131) (* 0.25 14.7080847630)) usual]]
                :let [{:keys [efes complete? left-out fallback?]} (rollout world [now (unknown 0.25)] [other stay] (merge wanted {:step step}))]]
          (is (= [stay] (keys efes)) "what can not be given there is not offered for that")
          (is (close? expected (efes stay)) efes)
          (is (= [false false] [complete? fallback?]))
          (is (close? 0.25 left-out) left-out))
        (testing "but if that is all, nothing was left out"
          (is (= [true 0.0 #{other stay}] ((juxt :complete? :left-out (comp set keys :efes)) (rollout world [(unknown 1.0)] [other stay] wanted)))))
        (testing "a place that the budget did not reach is taken for that as well"
          ;; 0.6 * 0.2231435513 + 0.4 * 0.9162907319 or 1.4708084763
          (let [world (update world nil merge {:shows {place {:look 0} elsewhere {:look 0}} :leads {place {stay place} elsewhere {stay elsewhere}} :outcomes (wanted-at place [place elsewhere])})]
            (doseq [[expected step] [[0.5004024235 table/step] [0.7222095213 usual]]
                    :let [{:keys [efes left-out]} (rollout world (table/belief world [[0.6 place] [0.4 elsewhere]]) [stay] (merge wanted {:step step :budget {:nodes 1 :steps 1}}))]]
              (is (close? expected (efes stay)) efes)
              (is (close? 0.4 left-out) left-out))))))))

(deftest what-a-hypothesis-has-to-keep-is-handed-back
  ;; The engine tells by its `belief-keys` what that is, here with one more that the planner has
  ;; never heard of. What it tells besides only says how it came about, and does not make another
  ;; situation of it
  (doseq [[name here there signal] [["rooms" :hall :yard :on] ["numbers" 3 6 :double]]
          [kept belief-keys] [[:recalled frames/belief-keys] [:carried (conj frames/belief-keys :carried)]]]
    (testing [name kept]
      (let [asked (atom []) as-told (fn [place what] {:place place :weight 1.0 :reading [0 0] :features {:look {place 1.0}} :overlay {} kept what})
            step (fn [_ [{:keys [place]} :as belief] _ _]
                   (swap! asked into belief)
                   {:hypotheses (for [[what p] {:one 0.25 :other 0.75}]
                                  (assoc (as-told there what) :weight (if (= here place) p (- 1.0 p)) :applied-rules #{(count @asked)} :outcome-dist (get (wanted-at there [there]) there)))
                    :complete? true})]
        (with-redefs [frames/belief-keys belief-keys]
          (rollout {} [(as-told here :nothing)] [signal] (merge wanted {:step step})))
        (is (= #{(as-told here :nothing) (as-told there :one) (as-told there :other)} (set (filter :place @asked))))
        (is (= 4 (count @asked)) "each of them once, and what nothing is known of")))))

(deftest what-is-preferred-is-asked-for-once
  ;; It wants what comes of the other of two places than the one where it is. That is
  ;; asked for at the start and holds from then on, so it goes there and stays, for
  ;; 2.2314355131. Who asked again on the way would never have what it wants
  (doseq [[name a b stay cross] [["rooms" :hall :kitchen :wait :through] ["numbers" 1 -1 :keep :negate]]]
    (testing name
      (let [world {nil {:shows {a {:look 0} b {:look 1}} :leads {a {stay a cross b} b {stay b cross a}} :outcomes (wanted-at b [a b])}}
            [low high] [(Math/log 0.2) (Math/log 0.8)] asked (atom [])
            of-the-other (fn [{:keys [state-belief] :as given}] (swap! asked conj given) (if (= a (:place (first state-belief))) [low high] [high low]))
            go (fn [world at opts] (try (rollout world (table/belief world [[1.0 at]]) [stay cross] (merge (dissoc wanted :preferences) opts)) (catch Exception e (ex-data e))))]
        (doseq [[at preferred] [[a [low high]] [b [high low]]] :let [{:keys [efes chosen preferences] :as result} (go world at {:preferences-fn of-the-other :budget {:steps 200}})]]
          (is (= [cross preferred] [chosen preferences]) efes)
          (is (every? true? (map close? [(in-steps 2) (in-steps 1)] (map #(get efes %) [stay cross]))) efes)
          (is (= (go world at {:preferences preferred :budget {:steps 200}}) result) "as if that had been given"))
        (is (= (for [at [a b]] {:depth 0 :state-belief (table/belief world [[1.0 at]]) :gamma 0.9 :horizon 200}) @asked))
        (testing "for one of several modalities"
          (let [world (assoc-in world [nil :outcomes] {a {:sound {0 1.0} :taste {0 1.0}} b {:sound {0 1.0} :taste {1 1.0}}}) loud [0.0 0.0]
                told (fn [opts] (select-keys (go world a opts) [:efes :preferences]))
                expected (told {:preferences {:sound loud :taste [low high]} :budget {:steps 200}}) told (fn [opts] (told (assoc opts :budget {:steps 200})))]
            (is (= {:sound loud :taste [low high]} (:preferences expected)))
            ;; what is heard is always as good, which is log 2 on every step
            (is (every? true? (map close? (map #(+ (* 10.0 (Math/log 2.0)) (double (in-steps %))) [2 1]) (map (:efes expected) [stay cross]))) expected)
            (is (= expected (told {:preferences {:sound loud :taste [high low]} :modality-preferences-fns {:taste of-the-other}})))
            (is (= expected (told {:modality-preferences-fns {:taste of-the-other :sound (constantly loud)}})))
            (is (= expected (told {:preferences-fn (constantly {:sound loud :taste [0.0 0.0]}) :modality-preferences-fns {:taste of-the-other}})))))
        (testing "what goes wrong in it is not hidden"
          (is (= {:lost :thread} (go world a {:preferences-fn (fn [_] (throw (ex-info "no idea" {:lost :thread})))}))))))))

;; ---- what ends it all ----
;; Something good is four steps away, and at every step it can end badly at once. By 0 for nothing, 1 for what is good and -1
;; for the bad end, log (1 + e + e^-1) = 1.4076059644 is what a step costs that brings nothing, 0.4076059644 one that brings what
;; is good, and 2.4076059644 the bad end. What follows counts 0.95. If what the end brought counts for each step after it as
;; well, that comes to 2.4076059644 / 0.05 = 48.1521192880 for the bad one, and
;;   1.4076059644 * (1 + 0.95 + 0.9025) + 0.857375 * 0.4076059644 / 0.05 = 11.0046192880
;; for the way on. If nothing counted after it, it would be 4.3646 against 2.4076, and so best to end it as soon as possible

(def ^:private ends-badly 48.1521192880)
(def ^:private ends-well 11.0046192880)

(def ^:private to-the-end
  "Worlds where a signal ends it badly, from everywhere, and four steps lead to what is good."
  {"rooms" {:signals [:on :jump] :from 0 :goal 4 :pit :pit :leads (into {} (for [i (range 4)] [i {:on (inc i) :jump :pit}]))}
   ;; 3^4 = 81 = 4 modulo 7 is what it wants from 1 on, and no number can be divided by 0
   "numbers" {:signals [:triple :by-zero] :from 1 :goal 4 :pit :undefined :leads (into {} (for [x [1 3 2 6]] [x {:triple (mod (* 3 x) 7) :by-zero :undefined}]))}})

(def ^:private valued {:gamma 0.95 :preferences {:outcome [0.0 1.0 -1.0]} :parameter-novelty-weight 0.0 :transition-novelty-weight 0.0 :ending {:over #{true}}})

(defn- ending-world
  "Such a world. What comes of its end is told with `:over`, and more by `with`."
  [{:keys [leads goal pit]} with]
  (let [places (conj (vec (keys leads)) goal pit)]
    (merge-with merge {:shows (into {} (for [place places] [place {:look place}])) :leads leads
                       :outcomes (merge (into {} (for [place places] [place {:outcome {0 1.0}}])) {goal {:outcome {1 1.0} :over {true 1.0}} pit {:outcome {2 1.0} :over {true 1.0}}})}
                with)))

(deftest it-does-not-end-it-to-be-spared-what-follows
  (doseq [[name {:keys [signals from pit] :as kind}] to-the-end by [nil :sweep :search]
          [what with] [["with a last look" {}]
                       ["without one" {:leads (update-vals (:leads kind) (fn [ways] (update-vals ways #(if (= pit %) [[1.0 nil]] %))))
                                       :outcomes {nil {:outcome {2 1.0} :over {true 1.0}}}}]
                       ["and nobody says what may be done there" {:untold {(:goal kind) (zipmap signals [1.0 1.0]) pit (zipmap signals [1.0 1.0])}}]]]
    (testing [name what (or by "as needed")]
      (let [asked (atom #{}) world {nil (ending-world kind with)}
            step (fn [world [{:keys [place]} :as belief] signal budget] (swap! asked conj place) (table/step world belief signal budget))
            {:keys [efes chosen complete? left-out focus candidate-scores]} (rollout world (table/belief world [[1.0 from]]) signals (merge valued {:step step :links table/links} (when by {:by by})))]
        (is (= [(first signals) true 0.0] [chosen complete? left-out]))
        (is (every? true? (map close? [ends-well ends-badly] (map efes signals))) efes)
        (is (= 0.0 (get-in candidate-scores [chosen :left-along])))
        (is (not-any? @asked [(:goal kind) pit]) "after the end it asks for nothing")
        (is (= [4 :goal] [(count (:way focus)) (:ended focus)]))
        (testing "for as long as it looks ahead"
          ;; 2.4076059644 * (1 + 0.95 + 0.9025) = 6.8677 for three steps, 1.4076059644 * 2.8525 for the way on
          (is (every? true? (map close? [4.0151960135 6.8676960135] (map (:efes (rollout world (table/belief world [[1.0 from]]) signals (assoc valued :budget {:steps 3}))) signals))))
          (is (every? true? (map close? [1.4076059644 2.4076059644] (map (:efes (rollout world (table/belief world [[1.0 from]]) signals (assoc valued :budget {:steps 1}))) signals)))))
        (testing "nobody but who asks knows what ends it"
          (is (= (second signals) (:chosen (rollout {nil (ending-world kind {:shows {pit {:look 0}} :leads {pit (zipmap signals (repeat pit)) (:goal kind) (zipmap signals (repeat pit))}
                                                                            :outcomes {pit {:outcome {1 1.0} :over {true 1.0}}}})}
                                                    (table/belief world [[1.0 from]]) signals (assoc valued :ending {})))) "what is good for ever if it goes on"))))))

(deftest where-the-end-is-only-likely-it-counts-as-much
  ;; One time in ten it ends badly, else nothing comes of it and it goes on, whatever is done. What is still to come is
  ;;   V = 0.9 * 1.4076059644 + 0.1 * 2.4076059644 + 0.95 * (0.9 V + 0.1 * 48.1521192880) = 6.0820572968 / 0.145 = 41.9452227366
  ;; It is the same if that is one end of two or if one thing tells both what comes and that it is over. But if it is told
  ;; for both by itself, the end is as likely to have brought nothing, and each step costs as much as the others on
  ;; average, 1.5076059644 / 0.05 = 30.1521192880
  (doseq [[name here pit stay] [["rooms" :ledge :pit :wait] ["numbers" 0 :undefined :divide]]
          [what expected version ending]
          [["another place" 41.9452227366 {:leads {here {stay [[0.9 here] [0.1 pit]]}} :outcomes {here {:outcome {0 1.0}} pit {:outcome {2 1.0} :over {true 1.0}}}} {:over #{true}}]
           ["what is known of it is that it is over" 41.9452227366 {:leads {here {stay [[0.9 here] [0.1 nil]]}} :outcomes {here {:outcome {0 1.0}} nil {:outcome {2 1.0} :over {true 1.0}}}} {:over #{true}}]
           ["the outcome says so" 41.9452227366 {:leads {here {stay here}} :outcomes {here {:outcome {0 0.9 2 0.1}}}} {:outcome #{2}}]
           ["one or the other says so" 41.9452227366 {:leads {here {stay [[0.9 here] [0.1 pit]]}} :outcomes {here {:outcome {0 1.0}} pit {:outcome {2 1.0} :over {true 0.5}}}} {:over #{true} :outcome #{2}}]
           ["each by itself" 30.1521192880 {:leads {here {stay here}} :outcomes {here {:outcome {0 0.9 2 0.1} :over {true 0.1 false 0.9}}}} {:over #{true}}]]
          by [nil :sweep :search]]
    (testing [name what (or by "as needed")]
      (let [world {nil (assoc version :shows {here {:look 0} pit {:look 1}})}
            {:keys [efes complete? left-out]} (rollout world (table/belief world [[1.0 here]]) [stay] (merge valued {:ending ending} (when by {:by by})))]
        (is (close? expected (efes stay)) efes)
        (is (= [true 0.0] [complete? left-out]))))))

(deftest what-ends-it-teaches-only-once
  ;; What comes of the last step is still to be learned, 0.4 nats. After it nothing is, though the step
  ;; would tell so, and each step of two after it costs what the last one brought, 2.4076059644 * (1 + 0.95 + 0.9025) - 0.4
  (doseq [[name {:keys [signals from pit] :as kind}] to-the-end by [nil :sweep :search]]
    (testing [name (or by "as needed")]
      (let [[_ last-one] signals world {nil (ending-world kind {:leads {pit (zipmap signals (repeat pit))} :teaches {from {last-one {:over [0.3 0.3] :outcome [0.1 0.1]}} pit (zipmap signals (repeat {:outcome [5.0 5.0]}))}})}
            {:keys [efes complete?]} (rollout world (table/belief world [[1.0 from]]) signals (merge valued {:parameter-novelty-weight 1.0 :info-gain-weight 1.0 :budget {:steps 3}} (when by {:by by})))]
        (is (true? complete?))
        (is (close? (- 6.8676960135 0.4) (efes last-one)) efes)))))

(deftest a-last-look-tells-where-it-was
  ;; It may be at one of two places that look the same, and from each the signal ends it, with looks that differ. That it knows
  ;; then where it was is worth log 2, whether it learns or not, unless that does not count, and makes no other difference
  (doseq [[name a b end-a end-b signal] [["rooms" :left-room :right-room :moat :cellar :jump] ["numbers" 2 5 0 :undefined :divide]] by [nil :sweep :search]]
    (testing [name (or by "as needed")]
      (let [world (fn [looks] {nil {:shows {a {:look 0} b {:look 0} end-a {:look (first looks)} end-b {:look (second looks)}} :leads {a {signal end-a} b {signal end-b}}
                                    :outcomes {end-a {:outcome {2 1.0} :over {true 1.0}} end-b {:outcome {2 1.0} :over {true 1.0}}}}})
            told (fn [looks opts] (rollout (world looks) (table/belief (world looks) [[0.5 a] [0.5 b]]) [signal] (merge valued opts (when by {:by by}))))]
        (doseq [[looks nats] [[[1 2] 0.6931471806] [[1 1] 0.0]] learns [0.0 1.0] [counts worth] [[0.0 0.0] [1.0 nats]]
                :let [{:keys [efes complete? beliefs]} (told looks {:parameter-novelty-weight learns :info-gain-weight counts})]]
          (is (close? (- ends-badly worth) (efes signal)) [looks learns counts efes])
          (is (= [true 0] [complete? beliefs]) "there is nothing to be decided any more"))))))

;; ---- against going through all that may come ----

(defn- what-is-tried
  "A signal where what shows there and about the agent is the same, and the same comes of it, by the same rules. What was changed elsewhere makes it
  something else if that is not so, but not if it only looks otherwise there."
  [world step from signal]
  (let [{:keys [hypotheses transition-novelty]} (step world [(assoc from :weight 1.0)] signal {:tries 1})]
    [(:place from) (:features from) (get-in from [:overlay :agent]) signal
     (set (for [{:keys [weight] :as h} hypotheses] [(/ (Math/round (* 1.0e9 weight)) 1.0e9) (select-keys h [:place :outcome-dist :parameter-novelty :applied-rules])])) transition-novelty]))

(defn- all-that-comes
  "What may come of a signal, one by one: `:from` where, how likely it is, `:p`, what is `:sensed`
  then, where it leads `:to`, and what that `:costs` and `:teaches`, and whether it is all `:over?` then. Who learns
  keeps for each of the places where it may be what was tried on the way there, and the more often it did the less that teaches."
  [{:keys [world step log-p ending learns transitions]} belief signal]
  (let [evenly (update-vals log-p (fn [lps] (zipmap (range) (map (constantly (/ 1.0 (count lps))) lps))))]
    (for [[{:keys [tried] :as from} w] belief
          :let [a-try (what-is-tried world step from signal) before (get tried a-try 0) nats #(nth % before 0.0)
                {:keys [hypotheses transition-novelty]} (step world [(assoc from :weight 1.0)] signal {:tries (inc before)})]
          {:keys [place reading overlay weight features outcome-dist parameter-novelty]} hypotheses
          :when (pos? weight)
          [p shown] (table/every-way features)
          [q came] (table/every-way (merge evenly outcome-dist))]
      {:from from :p (* w weight p q)
       :sensed (if place [shown (:agent overlay) came] [came])
       :to (cond-> {:place place :reading reading :overlay overlay :features (update-vals shown #(hash-map % 1.0))} learns (assoc :tried (assoc tried a-try (inc before))))
       :over? (boolean (some (fn [[what value]] (contains? (get ending what) value)) came))
       :costs (- (reduce + (for [[modality lps] log-p] (nth lps (came modality)))))
       :teaches (if learns (+ (* learns (reduce + (map nats (vals parameter-novelty)))) (* transitions (nats transition-novelty))) 0.0)})))

(defn- chances [k xs] (update-vals (group-by k xs) #(reduce + (map :p %))))

(defn- one-by-one
  "What each signal comes to in so many `steps`, by the definition: all that may be
  sensed is gone through one by one, and what comes to the least then, as `later-on` tells for a
  belief and the steps that are left. Nothing is kept, merged or left out. If it is over, what that step cost
  counts for all that would have followed. A belief is [[hypothesis p] ..] here."
  [{:keys [signals price discount gamma learns told-counts]  :as given} belief steps later-on]
  (into {}
        (for [signal signals
              :let [all (all-that-comes given belief signal)
                    mean (fn [k] (reduce + (map #(* (:p %) (k %)) all)))
                    by-sensed (chances :sensed all)
                    ;; whether it is a place that is known does not tell anything, as nobody knows what shows where nothing is known of
                    told (reduce + (for [all (vals (group-by #(nil? (get-in % [:to :place])) all)) :let [by-from (chances :from all) by-sensed (chances :sensed all) p-all (reduce + (map :p all))]
                                         [[from sensed] p] (chances (juxt :from :sensed) all)]
                                     (* p (Math/log (/ (* p p-all) (by-from from) (by-sensed sensed))))))
                    later (if (= 1 steps) 0.0
                              (reduce + (for [[sensed xs] (group-by :sensed all) :let [p (by-sensed sensed)]]
                                          (if (:over? (first xs))
                                            (* (reduce + (map #(* (:p %) (:costs %)) xs)) (reduce + (take (dec steps) (iterate #(* gamma %) 1.0))))
                                            (* p (reduce min (vals (later-on (update-vals (chances :to xs) #(/ % p)) (dec steps)))))))))]]
          [signal (+ (price signal) (mean :costs) (- (+ (* told-counts told) (if learns (mean :teaches) 0.0))) (* (discount signal) later))])))

(defn- exhaustive "`one-by-one`, and all that could be done later as well." [given belief steps]
  (one-by-one given belief steps (partial exhaustive given)))

(defn- one-lesson-in-all
  "As `exhaustive`, but a way may only bring one lesson: that counts and none does that comes after it, or nobody
  noticed it, and one may later."
  [given belief steps]
  (let [untaught (update given :step teaching nothing-at-all)]
    (merge-with min (one-by-one (update given :step teaching each-as-the-first) belief steps (partial exhaustive untaught))
                (one-by-one untaught belief steps (partial one-lesson-in-all given)))))

(defn- pick [r xs] (nth (vec xs) (rng/next-int! r (count xs))))
(defn- by-chance? [r p] (< (rng/next-double! r) p))

(defn- some-guard [r places channel]
  (let [agent {:agent {channel #{(pick r [0 1])}}} there {:there {(pick r places) {:look #{(pick r [0 1])}}}}]
    (pick r [{} {:shows {:look #{(pick r [0 1])}}} agent there (merge agent there)])))

(defn- some-rooms [r]
  (let [n (+ 3 (rng/next-int! r 2))]
    {:signals [:on :back :use] :places (range n) :channel :held :rules []
     :looks (vec (repeatedly n #(pick r [0 1])))
     :leads (into {} (for [i (range n)] [i {:on (min (dec n) (inc i)) :back (max 0 (dec i)) :use i}]))}))

(defn- some-numbers
  "Residues of which the square is seen, with a sign that goes with the agent."
  [r]
  (let [n (+ 3 (rng/next-int! r 3))]
    {:signals [:next :double :negate] :places (range n) :channel :sign
     :rules (for [[is then] [[0 1] [1 0]]] {:by :negate :if {:agent {:sign #{is}}} :then {:agent {:sign then}}})
     :looks (mapv #(min 1 (mod (* % %) n)) (range n))
     :leads (into {} (for [x (range n)] [x {:next (mod (inc x) n) :double (mod (* 2 x) n) :negate (mod (- x) n)}]))}))

(defn- some-world
  "Two versions of a world with chance in where signals lead, guards, changes here,
  elsewhere and about the agent, and something that is not known. Then where the
  agent may be in it."
  [r {:keys [signals places channel rules looks leads]}]
  (let [spot (fn [] [(pick r places) (pick r signals)])
        [at s] (spot) [at' s'] (spot) [guarded s''] (spot) begin (pick r places) hidden (pick r places)
        version {:shows (into {} (for [i places] [i {:look (if (and (not= i begin) (= i hidden) (by-chance? r 0.6)) {0 0.5 1 0.5} (looks i))}]))
                 :agent {channel (pick r [0 1])}
                 :leads (cond-> (update-in leads [at s] (fn [to] [[0.75 to] [0.25 at]]))
                          (by-chance? r 0.5) (assoc-in [at' s'] [[0.9 (get-in leads [at' s'])] [0.1 nil]]))
                 :needs {guarded {s'' (some-guard r places channel)}}
                 :changes (into (vec rules)
                                (for [_ (range (inc (rng/next-int! r 2)))
                                      :let [[at s] (spot) where (pick r [:here :agent (pick r places)])]]
                                  {:by s :at at :if (some-guard r places channel)
                                   :then {where {(if (= :agent where) channel :look) (pick r [0 1])}}}))
                 :outcomes (into {} (for [i places :let [p (pick r [0.9 0.5 0.2])]] [i {:outcome {0 p 1 (- 1.0 p)}}]))
                 ;; there is something to learn of what comes of each signal, at some places more, and here and there of where it leads
                 :teaches (into {} (for [i places :let [n (pick r [0.1 0.3])]] [i (into {} (for [[k signal] (map-indexed vector signals)] [signal {:outcome (mapv #(* n (inc k) %) [1.0 0.4 0.1])}]))]))
                 :leaving (-> {} (assoc-in [at s] [0.06 0.02]) (assoc-in [at' s'] [0.1]))}
        [x y] (repeatedly #(pick r places))
        other (case (long (rng/next-int! r 3))
                0 (assoc-in version [:needs guarded s''] (some-guard r places channel))
                1 (assoc-in version [:outcomes x] (get-in version [:outcomes y]))
                2 (assoc-in version [:leads x (pick r signals)] y))]
    [{:a version :b other}
     (pick r [[[1.0 begin :a]] [[0.6 begin :a] [0.4 begin :b]] [[0.7 begin :a] [0.3 (first (remove (comp map? :look (:shows version)) places)) :a]]])]))

(defn- with-changes
  "A belief with half of each hypothesis as it is and 0.3 of it with something changed
  that was not sensed yet, at another place or about the agent. The rest has no place."
  [r {:keys [places channel]} world belief]
  (let [changed (fn [{:keys [place reading] :as h}]
                  (let [{:keys [shows agent]} (world reading) other (pick r (remove #{place} places))]
                    (assoc h :overlay (pick r [{:places {other {:look (if (= 0 (get-in shows [other :look])) 1 0)}}} {:agent {channel (- 1 (agent channel))}}]))))]
    (conj (vec (for [h belief [share h] [[0.5 h] [0.3 (changed h)]]] (update h :weight * share))) (unknown 0.2))))

(defn- some-choices [r signals]
  {:gamma (pick r [0.5 0.9 1.0]) :preferences {:outcome [0.0 (pick r [1.5 -1.0])]}
   :costs {(pick r signals) 0.4} :intrinsic-bonus {(pick r signals) 0.2}
   :action-durations {(pick r signals) (pick r [1.0 2.0])}
   :parameter-novelty-weight (pick r [0.0 1.0])})

(defn- who-learns-goes-by-both "The options of who learns, or does not, what comes of a signal, and then also where it leads." [{:keys [parameter-novelty-weight] :as opts}]
  (assoc opts :transition-novelty-weight (* 0.5 parameter-novelty-weight)))

(defn- some-options [r signals] (who-learns-goes-by-both (some-choices r signals)))

(defn- by-definition
  "What `exhaustive` goes by for the options of a rollout."
  [world signals {:keys [gamma preferences costs intrinsic-bonus action-durations parameter-novelty-weight transition-novelty-weight info-gain-weight ending step] :or {step table/step info-gain-weight 1.0}}]
  {:world world :step step :signals signals :gamma gamma :ending ending :told-counts info-gain-weight :learns (when (pos? parameter-novelty-weight) parameter-novelty-weight) :transitions transition-novelty-weight
   :price (fn [s] (- (* (get costs s 0.0) (get action-durations s 1.0)) (get intrinsic-bonus s 0.0)))
   :discount (fn [s] (Math/pow gamma (get action-durations s 1.0)))
   :log-p (update-vals preferences (fn [c] (let [all (Math/log (reduce + (map #(Math/exp %) c)))] (mapv #(- % all) c))))})

(defn- in-pairs [belief] (for [h belief] [(dissoc h :weight) (:weight h)]))

(defn- as-defined
  "`exhaustive` for the options of a rollout."
  [world belief signals opts steps]
  (exhaustive (by-definition world signals opts) (in-pairs belief) steps))

(defn- same-scores? [expected {:keys [efes]}]
  (and (= (set (keys expected)) (set (keys efes))) (every? (fn [[signal g]] (close? 1.0e-9 g (efes signal))) expected)))

(def ^:private kinds {"rooms" some-rooms "numbers" some-numbers})

(def ^:private cases
  "Random worlds with what each signal comes to there in three steps."
  (delay (vec (for [[name kind] kinds seed (range 1 16)
                    :let [r (rng/make-rng seed) {:keys [signals] :as base} (kind r) [world places] (some-world r base)
                          opts (some-options r signals) begin (table/belief world places)]]
                {:name [name seed] :world world :begin begin :changed (with-changes r base world begin) :signals signals :opts opts
                 :expected (as-defined world begin signals opts 3)}))))

(deftest looking-ahead-is-the-same-as-going-through-all-that-may-come
  (doseq [{:keys [name world begin signals opts expected]} @cases by [nil :search]
          :let [{:keys [efes chosen complete? left-out] :as result} (rollout world begin signals (merge opts (nothing-cut 3) (when by {:by by})))]]
    (testing [name (or by "as needed")]
      (is (same-scores? expected result) [expected efes])
      (is (= [true 0.0] [complete? left-out]))
      (is (close? (reduce min (vals expected)) (get expected chosen)) [expected chosen])))
  (testing "they have what makes it hard"
    (let [met (fn [f] (count (filter f @cases)))]
      (is (< 5 (met #(< 1 (count (:begin %))))) "it is not known where the agent is, or in which world")
      (is (< 5 (met #(not (same-scores? (:expected %) (rollout (:world %) (:begin %) (:signals %) (merge (:opts %) (nothing-cut 3) {:by :sweep}))))))
          "a table for who always knows where it is tells something else"))))

(def ^:private who-learns (delay (filterv #(pos? (get-in % [:opts :parameter-novelty-weight])) @cases)))

(deftest what-was-tried-on-the-way-makes-a-difference-there
  ;; If each try taught as much as the first one, the same worlds would come to something else
  (is (< 8 (count (filter (fn [{:keys [world begin signals opts expected]}]
                            (not (same-scores? expected (rollout world begin signals (merge opts (nothing-cut 3) {:step (teaching table/step each-as-the-first)})))))
                          @who-learns)))))

(deftest what-does-not-count-is-told
  ;; If not all can be told apart that was tried on the way, scores are not better than they should be, and worse by no
  ;; more than is told. However few that are, they are no worse than if a way could only bring one lesson
  (let [each (doall (for [{:keys [name world begin signals opts expected]} @who-learns histories [1 2 5 12] by [nil :search]
                          :let [one (one-lesson-in-all (by-definition world signals opts) (in-pairs begin) 3)
                                {:keys [efes complete? left-out uncounted candidate-scores]} (rollout world begin signals (merge (assoc-in (merge opts (nothing-cut 3)) [:budget :histories] histories) (when by {:by by})))
                                nothing (:efes (rollout world begin signals (merge opts (nothing-cut 3) efe-math/no-parameter-learning)))]]
                      (testing [name histories (or by "as needed")]
                        (is (= [(zero? uncounted) 0.0] [complete? left-out]))
                        (is (close? uncounted (reduce max (map :uncounted (vals candidate-scores)))))
                        (doseq [signal signals :let [off (- (efes signal) (expected signal))]]
                          (is (<= -1.0e-9 off (+ 1.0e-9 (get-in candidate-scores [signal :uncounted]))) [signal off uncounted])
                          (is (<= off (+ 1.0e-9 (- (one signal) (expected signal)))) [signal off (one signal) (expected signal)]))
                        {:histories histories :uncounted uncounted :off (reduce max (map #(- (efes %) (expected %)) signals)) :learned (reduce max (map #(- (nothing %) (expected %)) signals))})))
        of (fn [histories k] (map k (filter #(= histories (:histories %)) each)))]
    (is (< 10 (count (filter #(< 1.0e-3 %) (of 1 :off)))) "it does make a difference")
    (is (apply >= (map #(reduce + (of % :off)) [1 2 5 12])) "less if more is told apart")))

(deftest an-end-is-the-same-as-going-through-all-that-may-come
  ;; In the same worlds two places end it all, one for sure and one of them in one of ten cases, or that says one of the outcomes
  (let [each (doall (for [{:keys [name world begin signals opts]} @cases
                          :let [r (rng/make-rng (+ 1000 (peek name))) places (vec (keys (get-in world [:a :shows]))) [sure likely] [(pick r places) (pick r places)]
                                ending (fn [more] (update-vals world (fn [version] (update version :outcomes #(reduce (fn [m [place outcomes]] (update m place merge outcomes)) % more)))))]
                          ;; everywhere else it is told that it is not over
                          [what world ending] [["it is told by itself" (ending (concat (for [place places] [place {:over {false 1.0}}]) [[likely {:over {true 0.1 false 0.9}}] [sure {:over {true 1.0}}]])) {:over #{true}}]
                                               ["the outcome tells it" world {:outcome #{1}}]]
                          :let [opts (assoc opts :ending ending) expected (as-defined world begin signals opts 3)] by [nil :search]]
                      (testing [name what (or by "as needed")]
                        (let [{:keys [efes complete? left-out] :as result} (rollout world begin signals (merge opts (nothing-cut 3) (when by {:by by})))]
                          (is (same-scores? expected result) [expected efes])
                          (is (= [true 0.0] [complete? left-out]))
                          (not (same-scores? expected (rollout world begin signals (merge opts (nothing-cut 3) {:ending {}}))))))))]
    (is (< 60 (count (filter true? each))) "it often makes a difference")))

(deftest what-is-preferred-ends-it-as-likely-as-it-may-come
  ;; Nothing is told of what comes, so one of three outcomes is as likely as each other. If one of these ends it
  ;; all it costs 1.4076059644 on average, as a step does, and 1/3 of what it brings itself counts for ever:
  ;;   V = 1.4076059644 + 0.95 * (2/3 V + 1/3 * 48.1521192880) = 16.6557770722 / (1.1/3) = 45.4248465605
  (doseq [[name here stay] [["rooms" :hall :wait] ["numbers" 0 :divide]] by [nil :sweep :search]
          [what known? step] [["where that is is known" true table/step] ["nothing is known of where that is" false table/step]
                              ["and nothing is told of that" false (fn [& _] {:hypotheses []})]]]
    (testing [name what (or by "as needed")]
      (let [world {nil {:shows {here {:look 0}} :leads {here {stay here}}}}
            told (fn [opts] (rollout world (if known? (table/belief world [[1.0 here]]) [(unknown 1.0)]) [stay] (merge valued {:step step} (when by {:by by}) opts)))]
        (is (close? 45.4248465605 (get-in (told {:ending {:outcome #{2}}}) [:efes stay])) (:efes (told {:ending {:outcome #{2}}})))
        (is (close? 28.1521192880 (get-in (told {:ending {:over #{true}}}) [:efes stay])) "nobody said that it is over")))))

(deftest both-ways-to-plan-take-prices-and-time-alike
  ;; It is always known where it is, so whoever goes by what is believed comes to the same as who goes by places. The signal on
  ;; costs 0.4 for each of two that it takes, so 0.8, and what follows it counts 0.9^2 = 0.81. The other one gets 0.2. By
  ;; 0.2231435513 for what is wanted and 1.6094379124 for all else it is best to go on and then to stay, for ever
  ;; (0.2231435513 - 0.2) / 0.1 = 0.2314355130. That comes to
  ;;   0.2231435513 + 0.8 + 0.81 * 0.2314355130 = 1.2106063168
  ;; and to stay first to 1.4094379124 + 0.9 * 1.2106063168 = 2.4989835975. If nothing counts that follows it is
  ;; what the step costs, 1.0231435513 and 1.4094379124. If the way on costs 0.5 more now and takes 3, it is
  ;;   0.2231435513 + 3 * (0.4 + 0.5) + 0.9^3 * 0.2314355130 = 3.0918600403
  (doseq [[name here goal on stay] [["rooms" :hall :kitchen :through :wait] ["numbers" 3 0 :next :square]]]
    (testing name
      (let [world {nil {:shows {here {:look 0} goal {:look 1}} :leads {here {on goal stay here} goal {on here stay goal}} :outcomes {here {:outcome {0 1.0}} goal {:outcome {1 1.0}}}}}
            opts (merge wanted {:preferences {:outcome [(Math/log 0.2) (Math/log 0.8)]} :costs {on 0.4} :intrinsic-bonus {stay 0.2} :action-durations {on 2.0}})
            told (fn [more by] (let [{:keys [efes candidate-scores]} (rollout world (table/belief world [[1.0 here]]) [on stay] (merge opts more (when by {:by by})))] [(map efes [on stay]) (map #(get-in candidate-scores [% :terms :total-efe]) [on stay])]))]
        (doseq [[what more expected] [["as it is" {} [1.2106063168 2.4989835975]]
                                      ["nothing counts that follows" {:gamma 0.0} [1.0231435513 1.4094379124]]
                                      ["it is dearer and takes longer now" {:root-costs {on 0.5} :root-action-durations {on 3.0}} [3.0918600403 2.4989835975]]]
                by [nil :sweep :search]]
          (testing [what (or by "as needed")]
            (let [[efes now] (told more by)]
              (is (every? true? (map close? expected efes)) efes)
              (when (= 0.0 (:gamma more)) (is (= efes now) "nothing but the step itself")))))
        (testing "as it is by the definition"
          (doseq [gamma [0.0 0.9] by [nil :sweep :search]]
            (is (same-scores? (as-defined world (table/belief world [[1.0 here]]) [on stay] (assoc opts :gamma gamma) 4)
                              (rollout world (table/belief world [[1.0 here]]) [on stay] (merge opts (nothing-cut 4) {:gamma gamma} (when by {:by by})))))))))))

(deftest what-the-unknown-teaches-does-not-count
  ;; One signal leads to where nothing is known of, and all that is done there teaches 0.1 nats, how often ever. Nobody knows
  ;; whether that is new each time, so it does not count: 0.6931471806 / 0.1 less the 0.3 of the first step. But it is told how
  ;; much it would be if it were, 0.9 * 0.1 / 0.1 = 0.9. Who never comes there has nothing to be told
  (doseq [[name here stay away] [["rooms" :hall :wait :out] ["numbers" 5 :keep :divide]] by [nil :sweep :search]]
    (testing [name (or by "as needed")]
      (let [step (fn [world [{:keys [place]} :as belief] signal {:keys [tries] :or {tries 1} :as budget}]
                   (cond-> (table/step world belief signal budget) (nil? place) (update :hypotheses (partial mapv #(assoc % :parameter-novelty {:outcome (repeat tries 0.1)})))))
            told (fn [ways] (let [world {nil {:shows {here {:look 0}} :leads {here ways} :outcomes (wanted-at nil [here]) :teaches {here {away {:outcome [0.3]}}}}}]
                              (rollout world (table/belief world [[1.0 here]]) (keys ways) (merge wanted {:preferences [0.0 0.0] :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :step step} (when by {:by by})))))
            {:keys [efes complete? uncounted left-out candidate-scores]} (told {stay here away [[1.0 nil]]})]
        (is (close? (- 6.9314718056 0.3) (efes away)) efes)
        (is (close? 0.9 (get-in candidate-scores [away :uncounted])) candidate-scores)
        (is (close? 0.9 uncounted) uncounted)
        (is (= [false 0.0] [complete? left-out]))
        (is (= [true 0.0] ((juxt :complete? :uncounted) (told {stay here away here}))))))))

(deftest it-is-the-same-if-something-was-changed-before
  (doseq [{:keys [name world changed signals opts]} @cases :let [expected (as-defined world changed signals opts 3)] by [nil :search]
          :let [{:keys [efes left-out] :as result} (rollout world changed signals (merge opts (nothing-cut 3) (when by {:by by})))]]
    (testing [name (or by "as needed")]
      (is (same-scores? expected result) [expected efes])
      (is (close? 0.2 left-out) left-out))))

(deftest a-sweep-is-enough-where-all-is-told
  ;; Each place looks like no other. There are guards, on what the agent has about
  ;; it from the start and on what others show, but nothing that changes
  (doseq [[name kind] kinds seed (range 1 11)
          :let [r (rng/make-rng seed) {:keys [signals places] :as base} (kind r) [world] (some-world r base)
                still (-> (:a world) (dissoc :changes) (assoc :shows (into {} (for [i places] [i {:look i}])))
                          (update :needs update-vals (fn [m] (update-vals m (fn [guard] (update-vals guard (fn [asked] (if (contains? asked :look) {:look (set places)} asked))))))))
                world {:a still} opts (some-options r signals) begin (table/belief world [[1.0 (pick r places) :a]])
                expected (as-defined world begin signals opts 4)]
          by [nil :sweep :search]]
    (testing [name seed (or by "as needed")]
      (let [{:keys [efes complete? evaluated-steps] :as result} (rollout world begin signals (merge opts (nothing-cut 4) (when by {:by by})))]
        (is (same-scores? expected result) [expected efes])
        (is complete?)
        (is (<= evaluated-steps (* (count signals) (inc (count places)))) "each place is asked once, and what is not known")))))

(defn- hoped-for "What each signal comes to at the best if no more than so many are looked at, {signal nats}, nil if nobody knows." [world begin signals {:keys [step] :or {step table/step} :as opts} nodes]
  (let [opts (@#'plan/prepared (assoc-in opts [:budget :nodes] nodes) begin) plan (@#'plan/planned world begin (vec signals) step nil opts) {:keys [laid] :as plan} (@#'plan/looked plan (@#'plan/as-now plan))]
    (when-let [finest (@#'plan/finest plan)] (into {} (for [[k comes-to] (@#'plan/at-best laid plan finest)] [(nth signals k) comes-to])))))

(deftest what-is-hoped-for-is-never-less-than-there-is
  ;; P2-4.1. However little was looked at, what may be there is at least as good as what comes of looking at all
  (let [each (doall (for [{:keys [name world begin signals opts]} @cases learns? [true false] steps [3 nil] nodes [1 2 4 8]
                          :let [opts (cond-> (assoc opts :budget {:steps steps :nodes 400 :least 1 :beam 8 :histories 4000 :apart 100000}) (not learns?) (merge efe-math/no-parameter-learning)) hoped (hoped-for world begin signals opts nodes)] :when hoped
                          :let [{:keys [efes stopped]} (rollout world begin signals (assoc-in opts [:budget :least] 400))]]
                      (testing [name learns? steps nodes]
                        (doseq [signal signals] (is (<= (hoped signal) (+ (efes signal) 1.0e-6)) [signal (hoped signal) (efes signal) stopped]))
                        [learns? (< 1 (count begin))])))]
    (is (< 40 (count (filter #{[false true]} each))) "often it is not known where it is")))

(deftest what-is-settled-is-the-best-there-is
  ;; P2-4.1. If it stops as nothing more would change anything, what it chose is no worse by what comes of looking at all, but for the
  ;; little that is `:settled`. What is preferred hardly makes a difference here, so it is all about what there is to know
  (let [each (doall (for [seed [133 144 159 172 190 191 219] [name kind] kinds gamma [0.5 0.9] preferred [-0.05 -0.5]
                          :let [r (rng/make-rng seed) {:keys [signals] :as base} (kind r) [world places] (some-world r base) begin (table/belief world places)
                                asked (fn [least] (rollout world begin signals (merge efe-math/no-parameter-learning {:gamma gamma :preferences {:outcome [0.0 preferred]} :costs {(first signals) 0.05} :budget {:nodes 400 :least least}})))
                                {:keys [chosen stopped situations]} (asked 1)] :when (= :settled stopped)
                          :let [{:keys [efes]} (asked 400) loss (- (efes chosen) (reduce min (vals efes)))]]
                      (testing [name seed gamma preferred] (is (< loss 0.01) [chosen situations efes]) loss)))]
    (is (< 20 (count each)) "it does stop")))

(deftest a-way-that-could-be-better-is-looked-at
  ;; P2-4.1. What is hoped for may be too good also where all was looked at, as nobody knows how much a belief tells. So it is not
  ;; enough that the best of them leads nowhere else. By hand: [signal, the best it could come to, how much of that is not looked at]
  (let [settled? (fn [hoped as-it-is] (with-redefs [plan/finest (constantly 0.0) plan/at-best (constantly hoped) plan/slots-of (fn [_ k] [k]) plan/from-now (fn [_ _ _ _ _ k] (as-it-is k))]
                                        (boolean (@#'plan/settled? {} (delay {}) {:at-first [[0.0 0.9] [0.0 0.9]]}))))]
    (is (false? (settled? [[0 1.0 0.0] [1 1.5 0.5]] [2.0 2.2])) "the other one could come to 1.5, and nothing known does")
    (is (true? (settled? [[0 1.0 0.0] [1 2.1 0.5]] [2.0 2.2])))
    (is (true? (settled? [[0 1.0 0.0] [1 1.5 0.0]] [2.0 2.2])) "there is nothing more to look at")
    (is (true? (settled? [[0 1.95 0.05] [1 2.1 0.5]] [2.0 2.2])) "it hardly leads there, and gains less than there is between them")
    (is (false? (settled? [[0 1.5 0.05] [1 2.1 0.5]] [2.0 2.2])))))

(defn- a-step-makes
  "How much of a difference a step can make to a score at the most."
  [{:keys [preferences costs intrinsic-bonus action-durations]}]
  (let [surprise (map - (map #(- % (Math/log (reduce + (map (fn [c] (Math/exp c)) (:outcome preferences))))) (:outcome preferences)))
        low (- (reduce min surprise) (reduce + (vals intrinsic-bonus)))
        high (+ (reduce max surprise) (* (reduce + (vals costs)) (reduce max (vals action-durations))))]
    (- (max high 0.0) (min low 0.0))))

(deftest what-is-cut-is-told
  ;; If something was cut, scores are off by no more than what may come of as much
  (doseq [{:keys [name world begin signals opts]} @cases
          :let [opts (merge opts efe-math/no-parameter-learning)
                expected (as-defined world begin signals opts 3)]
          budget [{:nodes 1 :beam 1} {:nodes 5 :beam 2} {:nodes 100 :beam 1} {:nodes 100 :beam 8} {:nodes 100 :beam 8 :hypotheses 1} {:nodes 4 :beam 1 :hypotheses 1}] certain [1.0 0.7]]
    (testing [name budget certain]
      (let [{:keys [efes complete? left-out evaluated-steps candidate-scores]}
            (rollout world begin signals (merge opts {:certain certain :budget (assoc budget :steps 3)}))]
        (is (= complete? (zero? left-out)))
        (is (<= 0.0 left-out 1.000001))
        (is (<= evaluated-steps (* (count signals) (inc (:nodes budget)))))
        (doseq [signal signals :let [off (abs (- (efes signal) (expected signal)))]]
          (is (<= off (+ 1.0e-9 (* (get-in candidate-scores [signal :left-out]) 3 (a-step-makes opts)))) [signal off left-out]))))))

(deftest what-the-step-does-not-tell-is-told
  ;; At 0 one of the signals leads nowhere, as it is told. But something else may come of it, and
  ;; how likely that is is all that is told of that. From `far` it takes two steps to get there
  (doseq [[name [signal other :as signals] far leads] [["rooms" [:back :on] 2 (fn [i] {:back (max 0 (dec i)) :on (min 2 (inc i))})]
                                                       ["numbers" [:double :next] 1 (fn [x] {:double (mod (* 2 x) 3) :next (mod (inc x) 3)})]]
          :let [version {:shows (into {} (for [i (range 3)] [i {:look i}])) :leads (into {} (for [i (range 3)] [i (leads i)])) :outcomes (wanted-at far (range 3))}
                asked (fn [version places opts] (rollout {nil version} (table/belief {nil version} places) signals (merge wanted opts)))
                left (fn [version places opts] (let [{:keys [left-out complete? candidate-scores]} (asked version places opts)] (is (= complete? (zero? left-out))) (cons left-out (map #(get-in candidate-scores [% :left-out]) signals))))
                as? (fn [expected told] (is (every? true? (map close? expected told)) [expected told]))]
          ;; who stays there for ever is told of all but u, then of all but u of what is left, and so on: u / (1 - 0.9 (1 - u))
          [u for-ever] [[1.0 1.0] [0.25 0.7692307692] [0.0 0.0]] :let [some-told (assoc version :untold {0 {signal u}})]]
    (testing [name u]
      (testing "it counts as the step does that it is about"
        (as? [u u 0.0] (left some-told [[1.0 0]] {:budget {:steps 1}}))
        (as? [0.0 0.0 0.0] (left some-told [[1.0 far]] {:budget {:steps 2}}))
        (as? [(* 0.81 u)] (left some-told [[1.0 far]] {:budget {:steps 3}}))
        (as? [for-ever for-ever] (left some-told [[1.0 0]] {}))
        (as? [(* 0.81 for-ever)] (left some-told [[1.0 far]] {})))
      (testing "and as likely as it is that the agent is there"
        (as? [(* 0.4 u) (* 0.4 u) 0.0] (left some-told [[0.4 0] [0.6 far]] {:budget {:steps 1}})))
      (testing "nobody knows of which way it is a part, so at the most all is left of the one where most is not told"
        ;; that is 0.25 + 0.9 * 0.4 u, and if there is only one way 0.25 + 0.9 * 0.75 u
        (as? [(+ 0.25 (* 0.36 u))] (rest (rest (left (-> some-told (assoc-in [:leads far other] [[0.6 (first (remove #{0 far} (range 3)))] [0.4 0]]) (assoc-in [:untold far other] 0.25)) [[1.0 far]] {:budget {:steps 2}}))))
        (as? [(+ 0.25 (* 0.675 u))] (rest (rest (left (-> some-told (assoc-in [:leads far other] 0) (assoc-in [:untold far other] 0.25)) [[1.0 far]] {:budget {:steps 2}}))))
        (is (<= 0.0 (first (left (assoc some-told :untold {0 {signal u other 0.6} 1 {signal 0.6 other 0.6} 2 {signal 0.6 other 0.6}}) [[0.5 0] [0.5 1]] {})) 1.0) "never more than all"))
      (testing "what is told counts in the scores as ever"
        (is (= (:efes (asked version [[1.0 far]] {})) (:efes (asked some-told [[1.0 far]] {}))))))))

(defn- told-less
  "A case where at one place something else may come of one signal than is `:told`, with `u`, and the world as it is, `:so`."
  [{:keys [name world begin signals] :as one} u]
  (let [r (rng/make-rng (peek name)) at (:place (pick r begin)) signal (pick r signals) other (pick r (keys (get-in world [:a :leads])))
        ways (fn [way] (if (and (vector? way) (vector? (first way))) way [[1.0 way]]))]
    (assoc one :at at :signal signal :opts (merge (:opts one) efe-math/no-parameter-learning)
           :told (update-vals world #(assoc % :untold {at {signal u}}))
           :so (update-vals world (fn [version] (update-in version [:leads at signal] (fn [way] (conj (mapv (fn [[p & to]] (into [(* p (- 1.0 u))] to)) (ways way)) [u other]))))))))

(deftest if-something-else-comes-than-is-told-scores-are-off-by-no-more
  (doseq [one @cases u [0.25 1.0]
          :let [{:keys [name begin signals at signal opts told so]} (told-less one u)
                expected (as-defined so begin signals opts 3)]
          by [nil :search]]
    (testing [name u (or by "as needed")]
      (let [{:keys [efes complete? left-out candidate-scores]} (rollout told begin signals (merge opts (nothing-cut 3) (when by {:by by})))
            left (update-vals candidate-scores :left-out)]
        (is (false? complete?))
        (is (<= (* u (reduce + (map :weight (filter #(= at (:place %)) begin)))) (+ 1.0e-9 (left signal))) "it may be given right now")
        (is (<= left-out 1.0))
        (doseq [s signals :let [off (abs (- (efes s) (expected s)))]]
          (is (<= off (+ 1.0e-9 (* (left s) 3 (a-step-makes opts)))) [s off (left s)]))))))

(defn- kept-to
  "What it comes to if it is as `so` tells, and in each of so many `steps` that is done which `does`
  tells for what the agent `thinks`, which goes by what it was told. Of what is sensed then and was not
  foretold it thinks nothing, and gives the first signal. A belief is [[hypothesis p] ..]."
  [{:keys [signals price discount] :as told} so does thinks belief steps]
  (let [signal (if thinks (does thinks steps) (first signals)) all (all-that-comes (assoc told :world so) belief signal)
        foretold (if thinks (group-by :sensed (all-that-comes told thinks signal)) {})]
    (+ (* (price signal) (reduce + (map second belief))) (reduce + (map #(* (:p %) (:costs %)) all))
       (if (= 1 steps) 0.0
           (* (discount signal)
              (reduce + (for [[sensed xs] (group-by :sensed all) :let [expected (filter (comp pos? :p) (foretold sensed)) p (reduce + (map :p expected))]]
                          (kept-to told so does (when (seq expected) (for [[to q] (chances :to expected)] [to (/ q p)])) (chances :to xs) (dec steps)))))))))

(deftest the-way-that-is-chosen-is-off-by-no-more-than-is-left-out-along-it
  ;; What it does next is what it would do if it planned anew. Only what comes of it is reckoned here, not what it is told. If what is told is not all, the most that
  ;; is `:left-out` whatever it does is often more than what is left out if it does that
  (let [each (doall (for [one @cases u [0.25 1.0] by [nil :search]
                          :let [{:keys [name begin signals opts told so]} (update (told-less one u) :opts assoc :info-gain-weight 0.0)
                                asked (fn [belief steps] (rollout told (for [[h p] belief] (assoc h :weight p)) signals (merge opts (nothing-cut steps) (when by {:by by}))))
                                {:keys [efes chosen left-along candidate-scores]} (asked (in-pairs begin) 3) left-out (get-in candidate-scores [chosen :left-out])
                                comes-to (kept-to (by-definition told signals opts) so (comp :chosen asked) (in-pairs begin) (in-pairs begin) 3) off (abs (- (efes chosen) comes-to))]]
                      (testing [name u (or by "as needed")]
                        (is (and left-along (<= off (+ 1.0e-9 (* left-along 3 (a-step-makes opts))))) [off left-along])
                        (is (and left-along (<= 0.0 left-along (+ 1.0e-9 left-out))) [left-along left-out])
                        {:off off :less (- left-out (or left-along left-out))})))
        many (fn [f] (count (filter f each)))]
    (is (< 20 (many #(< 1.0e-6 (:off %)))) "what comes is often not what was told")
    (is (< 20 (many #(< 0.01 (:less %)))) "and often less is left out along the way than could be")))

(deftest how-much-is-left-out-along-the-way-goes-by-the-steps-that-are-left
  ;; It is at `begin` and gets to what is wanted with the third step, but the second leads to something that
  ;; it does not like. That is worth it if there is one more step to go, not if it is the last: with log
  ;; (1 + e^1.5 + e^-0.5) = 1.8063557122 = z it is z + 0.9 (z + 0.5) + 0.81 (z - 1.5) against 2.71 z. Of the
  ;; second step 0.25 is not told, so if it is taken 0.9 * 0.25 is left out along the way, and
  ;; 0.81 * 0.25 if the agent waits before. If it wants to stay before it, nothing is, but it could go
  (doseq [[name [go stay :as signals] [begin before liked-less wanted-there :as places] leads]
          [["rooms" [:down :wait] [:hall :stairs :cellar :vault] {:hall {:down :stairs :wait :hall} :stairs {:down :cellar :wait :stairs} :cellar {:down :vault :wait :cellar} :vault {:down :vault :wait :vault}}]
           ["numbers" [:before :keep] [3 2 1 0] {3 {:before 2 :keep 3} 2 {:before 1 :keep 2} 1 {:before 0 :keep 1} 0 {:before 0 :keep 0}}]]
          :let [world {nil {:shows (into {} (for [place places] [place {:look place}])) :leads leads :untold {before {go 0.25}}
                            :outcomes {begin {:outcome {0 1.0}} before {:outcome {0 1.0}} liked-less {:outcome {2 1.0}} wanted-there {:outcome {1 1.0}}}}}]
          [steps expected] {1 {go [0.0 0.0] stay [0.0 0.0]} 2 {go [0.0 0.225] stay [0.0 0.0]} 3 {go [0.225 0.225] stay [0.0 0.2025]} 4 {go [0.225 0.225] stay [0.2025 0.2025]} nil {go [0.225 0.225] stay [0.2025 0.2025]}}]
    (testing [name (or steps "for ever")]
      (let [{:keys [chosen efes left-along left-out candidate-scores]} (rollout world (table/belief world [[1.0 begin]]) signals (assoc wanted :preferences [0.0 1.5 -0.5] :budget {:steps steps}))]
        (is (= go chosen))
        (is (every? true? (for [signal signals [k x] (map vector [:left-along :left-out] (expected signal))] (close? x (get-in candidate-scores [signal k])))) (update-vals candidate-scores (juxt :left-along :left-out)))
        (is (= [left-along left-out] [(get-in candidate-scores [chosen :left-along]) (reduce max (map :left-out (vals candidate-scores)))]))
        (when (= 3 steps) (is (close? 4.1302239801 (efes go)) efes))))))

;; ---- how much is looked at ----

(defn- counting "A world without an end: from every number to the next." [_ [{:keys [place]}] _ _]
  {:hypotheses (if place [{:place (inc place) :weight 1.0 :features {:look {:any 1.0}} :overlay {}}] [{:place nil :weight 1.0 :features {} :overlay {}}]) :complete? true})

(deftest a-budget-is-kept-and-what-it-leaves-out-is-told
  (testing "how many places are asked for"
    ;; 0, 1, 2 and 3 are, so what comes after arriving at 4 is left out. That is
    ;; four steps ahead and counts 0.5 ^ 4 = 0.0625
    (let [{:keys [complete? left-out left-along evaluated-steps]}
          (plan/rollout nil [{:place 0 :weight 1.0 :features {:look {:any 1.0}} :overlay {}}] [:next]
                        {:step counting :gamma 0.5 :preferences [0.0 0.0] :budget {:nodes 4}})]
      (is (= [false 5] [complete? evaluated-steps]) "and what is not known")
      (is (every? #(close? 0.0625 %) [left-out left-along]) [left-out left-along]))
    (testing "unless it is as far as one wants to look"
      (let [{:keys [complete? left-out horizon]}
            (plan/rollout nil [{:place 0 :weight 1.0 :features {:look {:any 1.0}} :overlay {}}] [:next]
                          {:step counting :gamma 0.5 :preferences [0.0 0.0] :budget {:nodes 4 :steps 4}})]
        (is (= [true 0.0 4] [complete? left-out horizon])))))
  (doseq [[name signals leads] [["rooms" [:on :back] (fn [i] {:on (min 2 (inc i)) :back (max 0 (dec i))})]
                                ["numbers" [:next :double] (fn [x] {:next (mod (inc x) 3) :double (mod (* 2 x) 3)})]]]
    (testing name
      (let [version (fn [wanted] {:shows (zipmap (range 3) (repeat {:look 0})) :leads (into {} (for [i (range 3)] [i (leads i)])) :outcomes wanted})
            alike (into {} (for [i (range 3)] [i {:outcome {0 0.5 1 0.5}}]))
            world (zipmap [:a :b :c] (repeat (version alike)))
            told (fn [places opts] (select-keys (rollout world (table/belief world places) signals (update (merge wanted {:gamma 0.5} opts) :budget #(merge (all-of-it 64) %))) [:complete? :left-out]))]
        (testing "how many hypotheses are told apart"
          ;; the last of them has 0.2 after the first step, which counts 0.5
          (let [{:keys [complete? left-out]} (told [[0.5 0 :a] [0.3 0 :b] [0.2 0 :c]] {:budget {:beam 2}})]
            (is (false? complete?))
            (is (close? 0.1 left-out) left-out))
          (is (= {:complete? true :left-out 0.0} (told [[0.5 0 :a] [0.3 0 :b] [0.2 0 :c]] {:budget {:beam 3}}))))
        (testing "how many hypotheses the step gives"
          ;; 0.6 * 2.2314355131 + 0.4 * 9.1629073187, as if nothing was known of the
          ;; rest, instead of 0.6 * 2.2314355131 + 0.4 * 16.0943791243. It is not even
          ;; known what arriving there costs, so all of the 0.4 is left out. With one
          ;; step to go that is 0.6 * 0.2231435513 + 0.4 * 0.9162907319, not 0.7776612957
          (let [[s other] signals
                world {nil {:shows (into {} (for [i (range 3)] [i {:look i}])) :outcomes (wanted-at 1 (range 3))
                            :leads {0 {s [[0.6 1] [0.4 2]] other 0} 1 {s 1 other 1} 2 {s 2 other 2}}}}
                go (fn [places budget] (let [{:keys [efes complete? left-out]} (rollout world (table/belief world places) signals (merge wanted {:budget budget}))]
                                         [(efes s) left-out complete?]))]
            (doseq [[expected left budget] [[5.0040242354 0.4 {:hypotheses 1}] [0.5004024235 0.4 {:hypotheses 1 :steps 1}]
                                            [7.7766129576 0.0 {}] [0.7776612957 0.0 {:steps 1}]]
                    :let [[efe left-out complete? :as told] (go [[1.0 0]] budget)]]
              (is (close? expected efe) [budget told])
              (is (close? left left-out) [budget told])
              (is (= (zero? left) complete?) [budget told]))
            (testing "or if a place where the agent may be was not asked for"
              (let [[efe left-out complete? :as told] (go [[0.6 1] [0.4 2]] {:nodes 1 :steps 1})]
                (is (close? 0.5004024235 efe) told)
                (is (close? 0.4 left-out) told)
                (is (false? complete?) told)))))
        (testing "from when on the agent counts as knowing"
          (let [{:keys [complete? left-out]} (told [[0.95 0 :a] [0.05 0 :b]] {:certain 0.9})]
            (is (false? complete?))
            (is (close? 0.025 left-out) left-out))
          (is (:complete? (told [[0.95 0 :a] [0.05 0 :b]] {:certain 0.96}))))))))

(deftest of-several-that-are-as-good-the-first-is-meant
  ;; Both signals lead from 1 to where it is wanted, but of one of them 0.25 is not told. That does not
  ;; count in the scores, so it is the order of the signals that tells which it is, now and later
  (doseq [[name [on other]] [["rooms" [:on :across]] ["numbers" [:next :double]]] untold [on other] signals [[on other] [other on]]
          :let [world {nil {:shows (into {} (for [i (range 3)] [i {:look i}])) :leads {0 {on 1 other 0} 1 {on 2 other 2} 2 {on 2 other 2}} :outcomes (wanted-at 2 (range 3)) :untold {1 {untold 0.25}}}}
                left (if (= untold (first signals)) 0.25 0.0)]]
    (testing [name untold signals]
      (doseq [[at way expected] [[1 [(first signals)] left] [0 [on (first signals)] (* 0.9 left)]] :let [{:keys [chosen left-along focus]} (rollout world (table/belief world [[1.0 at]]) signals wanted)]]
        (is (= [(first way) way] [chosen (map :signal (:way focus))]))
        (is (close? expected left-along) [left-along expected])))))

(def ^:private wide
  "Worlds where one gets further and further, and can stay everywhere."
  {"rooms" {:signals [:on :back :stay] :from 50 :leads (fn [n i] {:on (min (dec n) (inc i)) :back (max 0 (dec i)) :stay i})}
   "numbers" {:signals [:next :double :keep] :from 3 :leads (fn [n x] {:next (mod (inc x) n) :double (mod (* 2 x) n) :keep x})}})

(defn- wide-world [{:keys [leads]} n outcomes]
  {nil {:shows (into {} (for [i (range n)] [i {:look i}])) :leads (into {} (for [i (range n)] [i (leads n i)])) :outcomes outcomes}})

(deftest more-is-looked-at-if-it-is-asked-for
  ;; There are 200 places, and what is wanted is at none of them. Unless it is told otherwise it asks
  ;; for 128 at the most, and for what is not known
  (doseq [[name {:keys [signals from] :as kind}] wide]
    (testing name
      (let [asked (fn [goal budget] (let [world (wide-world kind 200 (wanted-at goal (range 200)))]
                                      ((juxt :situations :evaluated-steps :complete?) (rollout world (table/belief world [[1.0 from]]) signals (cond-> wanted budget (assoc :budget budget))))))]
        (is (= [128 (* 3 129) false] (asked nil nil) (asked nil {:beam 4}) (asked nil {:least 1000}) (asked nil {:nodes 128 :least 1})))
        (is (= [30 (* 3 31) false] (asked nil {:nodes 30}) (asked nil {:nodes 30 :least 7})))
        (is (= [200 (* 3 201) true] (asked nil {:nodes 200}) (asked nil {:nodes 1000})))
        (testing "and exactly as many if at least so many are asked for, also where fewer would do"
          (is (= [30 (* 3 31) false] (asked from (all-of-it 30))))
          (is (= [5 (* 3 6) false] (asked from (all-of-it 5))))
          (is (= [200 (* 3 201) true] (asked from (all-of-it 200)))))))))

(def ^:private at-some-steps
  "Where what is wanted may be in those worlds, and for each how many steps that takes, what is
  done first, how many situations are asked for, and with which step it could be at one that is not.
  It asks for 8 of them, and then for twice as many each time. In the rooms 8 are all up to 3 steps
  away and one more, 16 are all up to 7 and one more, and 32 all up to 15 and one more. Of the
  numbers there are 1, 2, 4, 6 and 10 that are 0 to 4 steps away from 3,
    3 | 4 6 | 5 8 7 12 | 10 9 16 14 13 24 | 11 20 18 17 32 15 28 26 25 48
  so 8 are all up to 2 steps away and one more, 16 all up to 3 and 32 all up to 4."
  {"rooms" {52 [2 :on 8 4] 56 [6 :on 16 8] 62 [12 :on 32 16]} "numbers" {8 [2 :next 8 3] 14 [3 :double 16 4] 48 [4 :double 32 5]}})

(deftest it-looks-no-further-than-it-takes
  ;; If all that is not looked at were what is wanted, it would still take longer to get there. So
  ;; looking at more changes nothing, and what the best comes to is what it comes to in the end
  (doseq [[name goals] at-some-steps [goal [n signal situations beyond]] goals :let [{:keys [signals from] :as kind} (wide name) world (wide-world kind 101 (wanted-at goal (range 101)))]]
    (testing [name goal]
      (let [asked (atom []) budgets (atom #{})
            step (fn [world [{:keys [place]} :as belief] signal budget] (swap! asked conj [place signal]) (swap! budgets conj budget) (table/step world belief signal budget))
            told (fn [budget] (rollout world (table/belief world [[1.0 from]]) signals (assoc wanted :budget budget :step step)))
            {:keys [efes chosen stopped left-out left-along evaluated-steps] :as result} (told {:hypotheses 5})]
        (is (= [signal :settled situations] [chosen stopped (:situations result)]))
        (is (close? (in-steps n) (efes chosen)) efes)
        (testing "it tells how much of what may come was not looked at then, and that nothing of the best was not"
          (is (close? (Math/pow 0.9 beyond) left-out) left-out)
          (is (= [false 0.0] [(:complete? result) left-along])))
        (testing "what was asked for once is not asked for again, and the step knows how much there may be"
          (is (= [evaluated-steps evaluated-steps] ((juxt count (comp count set)) @asked)))
          (is (= #{{:nodes 128 :least 8 :beam 8 :hypotheses 5 :tries 0 :histories 512}} @budgets) "and that nobody asks what there is to learn"))
        (is (= result (told (all-of-it situations))) "and it is the same as if so many had been asked for at once")
        (testing "what no looking makes less is no reason to look at more"
          (let [{:keys [chosen stopped left-out left-along] :as result} (rollout world (conj (table/belief world [[0.8 from]]) (unknown 0.2)) signals wanted)]
            (is (= [signal :settled situations] [chosen stopped (:situations result)]))
            (is (every? true? (map close? [(+ 0.2 (* 0.8 (Math/pow 0.9 beyond))) 0.2] [left-out left-along])) [left-out left-along]))
          ;; nothing ever tells the second from the first, but if it has 0.8 the agent counts as knowing that it is the first
          (let [version (world nil) world {:a version :b version} {:keys [chosen stopped left-along]} (rollout world (table/belief world [[0.8 from :a] [0.2 from :b]]) signals (assoc wanted :certain 0.7))]
            (is (= [signal :settled] [chosen stopped]))
            (is (close? (* 0.9 0.2) left-along) left-along)))
        (is (= [(if (= 8 situations) :settled :budget) (min 8 situations)] ((juxt :stopped :situations) (told {:nodes 8}))) "but not more than the budget allows")))))

(deftest to-tell-few-ways-apart-is-no-reason-to-look-further
  ;; What it is told of where it is does not count here (`wanted`), as that alone would be worth to look at more
  ;; Where there is nothing to learn it makes no difference what was tried on the way. So who learns looks at as much
  ;; as who does not, however few of the ways are told apart by that
  (doseq [[name goals] at-some-steps [goal [n signal situations]] goals histories [512 1]
          :let [{:keys [signals from] :as kind} (wide name) world (wide-world kind 101 (wanted-at goal (range 101)))
                {:keys [efes chosen stopped uncounted] :as result} (rollout world (table/belief world [[1.0 from]]) signals (assoc wanted :parameter-novelty-weight 1.0 :budget {:histories histories}))]]
    (testing [name goal histories]
      (is (= [signal :settled situations 0.0] [chosen stopped (:situations result) uncounted]))
      (is (close? (in-steps n) (efes chosen)) efes))))

(deftest nothing-seen-yet-is-no-reason-to-stop
  ;; Something is feared that comes of none of these places. So what nothing is known of is worth less
  ;; than any of them, and as long as it has not seen what is wanted it wants to stay among them, for
  ;; which all signals are as good. That log (1 + e^1.5 + e^-3) = 1.7104547128 is what every step
  ;; costs, 0.2104547128 where it is wanted, and 2.2104547128 what is unknown
  (doseq [[name goals] at-some-steps [goal [n signal situations]] goals :when (< 8 situations)
          :let [{:keys [signals from] :as kind} (wide name) world (wide-world kind 101 (wanted-at goal (range 101)))
                told (fn [budget] (rollout world (table/belief world [[1.0 from]]) signals (assoc wanted :preferences [0.0 1.5 -3.0] :budget budget)))]]
    (testing [name goal]
      (let [{:keys [margin left-along]} (told (all-of-it 8))]
        (is (close? 0.0 margin) margin)
        (is (= 0.0 left-along)))
      (let [{:keys [efes chosen stopped] :as result} (told {})]
        (is (= [signal :settled situations] [chosen stopped (:situations result)]))
        (is (close? ({3 4.9545471277 4 6.1695471277 6 8.2471971277 12 12.3973881864} n) (efes chosen)) efes))
      (testing "and if there is nothing it goes on until it has seen all, or as much as it may"
        (let [there (fn [goal budget] ((juxt :stopped :situations) (rollout (wide-world kind 101 (wanted-at goal (range 101))) (table/belief world [[1.0 from]]) signals (assoc wanted :preferences [0.0 1.5 -3.0] :budget budget))))]
          (is (= [:all-seen 101] (there nil {})))
          (is (= [:budget 64] (there nil {:nodes 64}))))))))

(deftest who-learns-looks-for-what-teaches-the-most
  ;; All that may come is as good, and each signal still teaches a little everywhere, 0.01 nats, but 0.5 one that is given at
  ;; one place, and nothing is left of that once it was given. Each step costs log 2, so 6.9314718056 for ever. If all is told
  ;; apart that was tried on the way it goes to what teaches most, by signals that all teach a little, and there is always one
  ;; left that does, 0.1 + 0.49 * 0.9^n in all. If not, it knows of what teaches most at least, 0.5 * 0.9^n.
  ;; It looks at everything, however much the unknown teaches. For what it knows of only teaches once, and what it did not look
  ;; at may teach something new each time
  (doseq [[name goals] at-some-steps [goal [n signal]] goals :let [{:keys [signals from] :as kind} (wide name) goes (peek signals)
                                                                  world (update (wide-world kind 101 (wanted-at nil (range 101))) nil assoc :teaches (into {} (for [i (range 101)] [i (into {} (for [signal signals] [signal {:outcome [(if (= [goal goes] [i signal]) 0.5 0.01)]}]))])))]
          teaches [nil 0.1 0.5]]
    (testing [name goal teaches]
      (let [asked (atom #{}) step (fn [world belief signal budget] (swap! asked conj (:tries budget)) ((told-of-the-unknown teaches) world belief signal budget))
            {:keys [efes chosen stopped situations complete? histories candidate-scores]} (rollout world (table/belief world [[1.0 from]]) signals (assoc wanted :preferences [0.0 0.0] :parameter-novelty-weight 1.0 :info-gain-weight 1.0 :step step))
            efe (efes chosen) far (Math/pow 0.9 n)]
        (is (= [signal :all-seen 101] [chosen stopped situations]) efes)
        (is (= [#{3} false] [@asked complete?]))
        (is (<= 512 histories (+ 512 101)) "as many as are told apart, besides those where nothing was tried yet")
        (is (<= (- 6.9314718056 (+ 0.1 (* 0.49 far)) 1.0e-6) efe (- 6.9314718056 (* 0.5 far))) efe)
        (is (<= (- efe (get-in candidate-scores [chosen :uncounted])) (- 6.9314718056 (+ 0.1 (* 0.49 far)) -1.0e-6)) "and it is told how much more there may be")))))

(deftest who-learns-stops-where-there-is-little-more-to-learn
  ;; What it is told of where it is does not count here (`wanted`), as that alone would be worth to look at more
  ;; Each signal teaches 0.01 nats the first time, and to get to what is wanted is worth far more. If the unknown teaches no
  ;; less than that nothing teaches more, and it looks at as much as who learns nothing. If it is not told how much the unknown
  ;; teaches, or if that is less than what was met, nobody knows how much there may be, and it looks at everything.
  ;; Two lessons on the way count at least, 0.01 + 0.9 * 0.01, and there can not be more than one on each step, 0.01 / 0.1
  (doseq [[name goals] at-some-steps [goal [n signal situations]] goals
          :let [{:keys [signals from] :as kind} (wide name)
                world (update (wide-world kind 101 (wanted-at goal (range 101))) nil assoc :teaches (zipmap (range 101) (repeat (zipmap signals (repeat {:outcome [0.01]})))))]
          [teaches expected] [[nil [:all-seen 101]] [0.005 [:all-seen 101]] [0.01 [:settled situations]] [0.1 [:settled situations]]]]
    (testing [name goal teaches]
      (let [{:keys [efes chosen stopped] :as result} (rollout world (table/belief world [[1.0 from]]) signals (assoc wanted :parameter-novelty-weight 1.0 :step (told-of-the-unknown teaches)))]
        (is (= [signal expected] [chosen [stopped (:situations result)]]) efes)
        (is (<= 0.019 (+ (- (in-steps n) (efes chosen)) 1.0e-6) 0.1) efes)))))

(deftest what-counts-only-now-counts-for-how-far-it-looks
  ;; One way leads to what is wanted at once, but not later, and is dear now. The other one takes 12
  ;; steps and comes to 11.7440405261 instead of 10 + 2.2314355131. Whoever forgets the price takes
  ;; what is near for the best, and never sees the other one
  (doseq [[name signals from leads] [["rooms" [:through :on] 0 (fn [i] {:through (if (= 0 i) 12 i) :on (min 12 (inc i))})]
                                     ;; 1 and 0 differ in the last digit, and 12 + 1 = 0 modulo 13
                                     ["numbers" [:even :next] 1 (fn [x] {:even (- x (mod x 2)) :next (mod (inc x) 13)})]]]
    (testing name
      (let [goal (if (= "rooms" name) 12 0) world (wide-world {:leads (fn [_ i] (leads i))} 13 (wanted-at goal (range 13)))
            {:keys [efes chosen]} (rollout world (table/belief world [[1.0 from]]) signals (assoc wanted :root-costs {(first signals) 10.0}))]
        (is (= (second signals) chosen) efes)
        (is (close? (in-steps 12) (efes chosen)) efes)
        (is (close? 12.2314355131 (efes (first signals))) efes)))))

(def ^:private wide-kinds
  "Worlds of a hundred places where a tenth of all ways is shut."
  {"rooms" {:signals [:a :b :c :d] :places (vec (for [x (range 10) y (range 10)] [x y]))
            :leads (fn [at signal] (let [to (mapv + at ({:a [0 1] :b [0 -1] :c [1 0] :d [-1 0]} signal))] (if (every? #(< -1 % 10) to) to at)))}
   "numbers" {:signals [:next :before :double :halve] :places (vec (range 101))
              :leads (fn [x signal] (mod (case signal :next (inc x) :before (dec x) :double (* 2 x) :halve (* 51 x)) 101))}})

(defn- steps-to
  "At how many steps the places are from where one can come to `goal`."
  [{:keys [places signals]} leads goal]
  (let [from (reduce (fn [m [at to]] (update m to (fnil conj #{}) at)) {} (for [at places signal signals] [at (leads at signal)]))]
    (loop [far {goal 0} front [goal] n 1]
      (let [found (vec (distinct (remove far (mapcat from front))))]
        (if (seq found) (recur (into far (map #(vector % n)) found) found (inc n)) far)))))

(defn- far-from-it
  "Such a world, and one place for each number of steps from 2 to 8 that it takes to what is wanted.
  There is nothing but that, or a price, or a key that has to be found first, or something as good
  once in a while, or something that is feared, or ways that nobody has tried."
  [r {:keys [places signals leads] :as kind} what]
  (let [shut (set (for [at places signal signals :when (by-chance? r 0.1)] [at signal])) untried (if (= :untried what) (set (for [at places signal signals :when (by-chance? r 0.15)] [at signal])) #{})
        leads (fn [at signal] (if (shut [at signal]) at (leads at signal))) goal (pick r places) key-at (pick r places)
        far (steps-to kind (fn [at signal] (if (untried [at signal]) at (leads at signal))) goal)
        far (if (= :key what) (let [to-key (steps-to kind leads key-at)] (if (far key-at) (update-vals to-key #(+ % 1 (far key-at))) {})) far)
        version {:shows (into {} (for [at places] [at {:look at}]))
                 :leads (into {} (for [at places] [at (cond-> (into {} (for [signal signals] [signal (if (untried [at signal]) [[1.0 nil]] (leads at signal))])) (= :key what) (assoc :use at))]))
                 :outcomes (into {} (for [at places :let [p (rng/next-double! r)]]
                                      [at {:outcome (cond (= goal at) {1 1.0} (and (= :good what) (< p 0.15)) {0 (* 5.0 p) 1 (- 1.0 (* 5.0 p))} (and (= :feared what) (< p 0.1)) {2 1.0} :else {0 1.0})}]))}]
    {:world {nil (cond-> version
                   (= :key what) (assoc :agent {:held 0} :changes [{:by :use :at key-at :then {:agent {:held 1}}}]
                                        :needs (reduce (fn [m at-and-signal] (assoc-in m at-and-signal {:agent {:held #{1}}})) {} (for [at places signal signals :when (and (not= goal at) (= goal (leads at signal)))] [at signal]))))}
     :signals (cond-> signals (= :key what) (conj :use))
     :opts (cond-> (assoc wanted :preferences [0.0 1.5]) (= :price what) (assoc :costs {(first signals) 0.3}) (= :feared what) (assoc :preferences [0.0 1.5 -1.5]))
     :goal goal
     :starts (for [n (range 2 9) :let [there (sort (keep (fn [[at far]] (when (= n far) at)) far))] :when (seq there)] (pick r there))}))

(deftest what-is-far-is-found-as-if-all-was-looked-at
  (let [each (for [[name kind] wide-kinds what [:nothing-else :price :key :good :feared :untried] seed [1 2]
                   :let [{:keys [world signals opts starts]} (far-from-it (rng/make-rng (+ seed (* 100 (count (str what))))) kind what)] start starts
                   :let [told (fn [budget] (rollout world (table/belief world [[1.0 start]]) signals (assoc opts :budget budget)))
                         {:keys [efes] :as all} (told (all-of-it 1000)) right? (fn [{:keys [chosen]}] (close? (reduce min (vals efes)) (efes chosen))) result (told {})]]
               {:name name :what what :start start :right? (right? result) :looked-at (:situations result) :of (:situations all) :with-8? (right? (told (all-of-it 8)))})
        wrong (remove :right? each)]
    (is (< 120 (count each)))
    (is (<= (count wrong) (quot (count each) 100)) (vec wrong))
    (is (< (/ (count each) 4) (count (remove :with-8? each))) "that is not so if it only looks at 8")
    (doseq [[name each] (group-by :name each) :let [[looked-at of] (map (fn [k] (reduce + (map k each))) [:looked-at :of])]]
      (is (< looked-at (* 0.8 of)) [name looked-at of]))))

(deftest what-does-not-come-to-an-end-is-told
  ;; Nothing is settled if what comes later counts as much as what comes now. If it
  ;; counts almost as much, 0.999 ^ 1001 = 0.3673277293 is left after 1000 sweeps
  (doseq [[name signals leads] [["rooms" [:on :back] {0 {:on 1 :back 0} 1 {:on 1 :back 0}}]
                                ["numbers" [:next :square] {0 {:next 1 :square 0} 1 {:next 0 :square 1}}]]]
    (testing name
      (let [world {nil {:shows {0 {:look 0} 1 {:look 1}} :leads leads :outcomes (wanted-at 1 [0 1])}}
            told (fn [opts] (rollout world (table/belief world [[1.0 0]]) signals (merge wanted opts)))]
        (doseq [[gamma left] [[1.0 1.0] [0.999 0.3673277293]]
                :let [{:keys [complete? left-out left-along]} (told {:gamma gamma})]]
          (is (false? complete?) gamma)
          (is (every? #(close? left %) [left-out left-along]) [gamma left-out left-along]))
        (testing "and is taken for unknown"
          ;; what is unknown costs 0.9162907319 / 0.001 for ever, and what is wanted
          ;; 0.2231435513 / 0.001. So being there comes to 0.6323045752 * 223.1435513142
          ;; + 0.3676954248 * 916.2907318741 = 478.0105983, and the way there is one step more
          (is (close? 1.0e-3 477.7557313 (get-in (told {:gamma 0.999}) [:efes (first signals)]))))
        (testing "but so many steps are"
          (let [{:keys [efes complete? left-out]} (told {:gamma 1.0 :budget {:steps 3}})]
            (is (= [true 0.0] [complete? left-out]))
            ;; 3 * 0.2231435513, and 1.6094379124 + 2 * 0.2231435513
            (is (every? true? (map close? [0.6694306539 2.0557250151] (map efes signals))) efes)))))))

(deftest who-never-finds-out-does-not-go-round-for-ever
  ;; There are six ways to see it, which nothing ever tells apart, and the agent stays
  ;; where it is. What comes later counts as much as what comes now, and 6 * 1/6 is a
  ;; little more than 1 if each of them is rounded
  (doseq [[name place signal] [["rooms" :hall :wait] ["numbers" 1 :square]] [steps expected] [[3 4.8283137373] [nil nil]]]
    (testing [name steps]
      (let [readings [:a :b :c :d :e :f]
            world (zipmap readings (repeat {:shows {place {:look 0}} :leads {place {signal place}} :outcomes (wanted-at nil [place])}))
            onward @#'plan/onward asked (atom 0)
            {:keys [efes beliefs error]}
            (with-redefs-fn {#'plan/onward (fn [& given] (if (< 1000 (swap! asked inc)) (throw (ex-info "round and round" {:error @asked})) (apply onward given)))}
              (fn [] (try (rollout world (table/belief world (for [reading readings] [(/ 1.0 6) place reading])) [signal]
                                   (merge wanted {:gamma 1.0 :budget (if steps {:steps steps} {})}))
                          (catch Exception e (ex-data e)))))]
        (is (= [1 nil] [beliefs error]))
        (when steps (is (close? expected (get efes signal)) "3 * 1.6094379124"))))))

(defn- ring [n switches]
  {nil {:shows (into {} (for [i (range n)] [i {:look i}]))
        :agent (zipmap switches (repeat 0))
        :leads (into {} (for [i (range n)] [i (merge {:next (mod (inc i) n) :before (mod (dec i) n)} (zipmap switches (repeat i)))]))
        :changes (for [s switches [is then] [[0 1] [1 0]]] {:by s :if {:agent {s #{is}}} :then {:agent {s then}}})
        :outcomes (wanted-at 1 (range n))}})

(deftest it-does-not-take-more-than-the-table-has-rows
  ;; Every place is asked for once, by each signal, and what is not known besides
  (let [asked (fn [n switches places opts]
                (let [world (ring n switches) signals (into [:next :before] switches)]
                  (:evaluated-steps (rollout world (table/belief world places) signals (merge wanted (update opts :budget #(merge (all-of-it 64) %)))))))]
    (doseq [n [5 20 60]]
      (is (= (* 2 (inc n)) (asked n [] [[1.0 0]] {})))
      (is (= (* 2 (inc n)) (asked n [] [[1.0 0]] {:budget {:steps 200}})) "however far it looks")
      (is (= (* 2 (inc n)) (asked n [] [[0.5 0] [0.5 1]] {})) "also from two places"))
    (testing "once for all that may be changed, in whichever order"
      ;; three switches have 2 ^ 3 = 8 states, and there are 5 places
      (is (= (* 5 (inc (* 8 5))) (asked 5 [:x :y :z] [[1.0 0]] {}))))))

;; ---- the way that is meant ----

(defn- by-names "What a world that is written down tells of guards, and that a place is always called the same there." [world]
  {:links #(table/links world %2) :place-ref (fn [_ _ name] name)})

(defn- guard-of
  "What the ways ask for in the rooms and with the numbers, where it is `by` that the way is open, if that has to be this `look`."
  [name by look]
  (if (= :agent by) {:agent {({"rooms" :held "numbers" :register} name) #{look}}} {:there {0 {:look #{look}}}}))

(defn- ways-there
  "The steps from 2 to what is wanted there by what is so `before`, [[place signal guard] ..], and for each step where that
  leads and what shows then. What it takes to open the way is only done at 0, whatever shows there or the agent has."
  [name by before]
  (let [[closed open sense] (get {["rooms" :there] [:up :down :look] ["rooms" :agent] [:none :key :held] ["numbers" :there] [:four :five :look] ["numbers" :agent] [:four :five :register]} [name by])
        opened (guard-of name by open) do-it {:at #{0}}
        ;; modulo 4 it is 2 * 2 = 0, and that is asked for as well
        steps (get {["rooms" :closed] [[2 :back nil] [1 :back nil] [0 :use do-it] [0 :on nil] [1 :on nil] [2 :on nil] [3 :on opened]] ["rooms" :open] [[2 :on nil] [3 :on opened]]
                    ["numbers" :closed] [[2 :double (guard-of name by closed)] [0 :swap do-it] [0 :next opened] [1 :next opened] [2 :double opened]] ["numbers" :open] [[2 :double opened]]} [name before])
        places (conj (mapv first (rest steps)) 4) done (reductions #(or %1 %2) (map #(= do-it (peek %)) steps))]
    {:steps steps :places places
     :shows (for [[place done?] (map vector places done) :let [now (if (or done? (= :open before)) open closed)]]
              (if (= :agent by) {:look place sense now} {:look (if (= 0 place) now place)}))}))

(def ^:private both-kinds (for [[name world] [["rooms" rooms] ["numbers" numbers]] by [:there :agent] before [:closed :open]] [name by before (world by before)]))

(deftest the-way-that-is-meant-is-told-with-what-it-asks-for
  (doseq [[name by before world] both-kinds]
    (testing [name by before]
      (let [{:keys [steps places shows]} (ways-there name by before) {:keys [chosen focus]} (rollout world (table/belief world [[1.0 2]]) (signals name) (merge wanted (by-names world)))
            {:keys [way ended weight]} focus]
        (is (= steps (mapv (juxt :place :signal :guard) way)))
        (is (= [chosen :goal 1.0] [(:signal (first way)) ended weight]))
        (is (= places (map :to way)))
        (is (= shows (map :shows way)) "what the agent has is shown wherever it is")
        (is (= (map (constantly 1.0) steps) (map :weight way)))
        (is (= {:place 4 :shows (last shows) :outcome [0.0 1.0] :teaches 0.0} (:for focus)) "what it is for")))))

(defn- arrives
  "How an agent comes to `goal` in a world that it knows, by what `chance` makes of its steps, [0 1) for each: the places,
  how often it planned, and why the ways ended that it went by. It goes by what it meant as long as that lasts, or
  plans each step."
  [world signals from goal opts by-focus? chance]
  (loop [[now] (table/belief world [[1.0 from]]) focus nil path [from] plans 0 ends [] [r & chance] chance]
    (cond (or (= goal (:place now)) (nil? r) (< 50 plans)) {:path path :plans plans :ends (cond-> ends focus (conj (:ended focus)))}
          (empty? (:way focus)) (recur [now] (:focus (rollout world [now] signals opts)) path (inc plans) (cond-> ends focus (conj (:ended focus))) (cons r chance))
          :else (let [signal (:signal (first (:way focus))) comes (:hypotheses (table/step world [now] signal {}))
                      to (assoc (first (keep (fn [[h upto]] (when (< r upto) h)) (map vector comes (rest (reductions + 0.0 (map :weight comes)))))) :weight 1.0)]
                  (recur [to] (if by-focus? (plan/follow world [to] focus (by-names world)) {:way () :ended nil}) (conj path (:place to)) plans ends chance)))))

(deftest to-go-by-what-was-meant-is-to-plan-each-step
  (testing "as long as all comes as it was told one plan is enough"
    (doseq [[name by before world] both-kinds from [0 1 2 3]]
      (testing [name by before from]
        (let [each (arrives world (signals name) from 4 wanted false (repeat 12 0.0)) once (arrives world (signals name) from 4 (merge wanted (by-names world)) true (repeat 12 0.0))]
          (is (= 4 (peek (:path each))) (:path each))
          (is (= [(:path each) 1 [:goal]] ((juxt :path :plans :ends) once)))))))
  (testing "and if a step fails it ends there, and the next plan goes on from where it is"
    (doseq [[name kind] wide-kinds what [:nothing-else :price :key :feared]
            :let [r (rng/make-rng (+ 12 (* 100 (count (str what))))) {:keys [world signals opts starts goal]} (far-from-it r kind what) from (last starts)
                  slips (update-in world [nil :leads] (fn [leads] (into {} (for [[at ways] leads] [at (update-vals ways (fn [to] (if (= at to) to [[0.8 to] [0.2 at]])))]))))]]
      (testing [name what from]
        (let [chance (vec (repeatedly 40 #(rng/next-double! r))) each (arrives slips signals from goal opts false chance) once (arrives slips signals from goal opts true chance)]
          (is (= goal (peek (:path each))) (:path each))
          (is (= (:path each) (:path once)))
          (is (< (:plans once) (:plans each)))
          (is (= (:plans once) (count (:ends once))))
          (is (= #{:goal} (set (remove #{:elsewhere} (:ends once)))) (:ends once)))))))

(def ^:private in-a-line
  "Two small worlds with places from 0 to 4 where the first signal leads one on, and the third nowhere. More than 4 is 4."
  {"rooms" {:signals [:on :back :stay] :leads (fn [i] {:on (min 4 (inc i)) :back (max 0 (dec i)) :stay i})}
   "numbers" {:signals [:next :double :keep] :leads (fn [x] {:next (min 4 (inc x)) :double (min 4 (* 2 x)) :keep x})}})

(defn- line "Such a world with what is wanted at `goal`, and with what is `more` or otherwise there." [leads goal more]
  {nil (merge-with merge {:shows (into {} (for [i (range 5)] [i {:look i}])) :leads (into {} (for [i (range 5)] [i (leads i)])) :outcomes (wanted-at goal (range 5))} more)})

(deftest the-way-ends-for-a-reason
  (doseq [[name {:keys [signals leads]}] in-a-line
          :let [[on other stay] signals rooms? (= "rooms" name) line (partial line leads)
                asked (fn [world from opts] (:focus (rollout world (table/belief world (if (vector? from) from [[1.0 from]])) signals (merge wanted (by-names world) opts))))
                in-short (fn [{:keys [way ended weight] {:keys [place outcome]} :for}] [(mapv (juxt :place :signal) way) ended place outcome weight])
                is? (fn [expected focus] (let [told (in-short focus)] (is (= (pop expected) (pop told))) (is (close? (peek expected) (peek told)) told)))]]
    (testing name
      (testing "the agent is where it wants to be"
        (is? [[[4 on]] :goal 4 [0.0 1.0] 1.0] (asked (line 4 {}) 4 {})))
      (testing "its steps are used up"
        ;; it takes 3 from 1 in the rooms, and 0 + 1 + 1 times 2 for the numbers
        (let [begin (if rooms? 1 0)]
          (is? [[[begin on] [(inc begin) on]] :view (+ 2 begin) [1.0 0.0] 1.0] (asked (line 4 {}) begin {:budget {:steps 2}}))
          (is? [[[begin on] [(inc begin) on] [(+ 2 begin) (if rooms? on other)]] :goal 4 [0.0 1.0] 1.0] (asked (line 4 {}) begin {:budget {:steps 3}}))
          ;; Next to it there is something that it likes less. With two more steps it does better to go on, 2.0143028 + 0.9 * 0.5143028
          ;; = 2.4771753, than to stay there, 1.9 * 1.3143028 = 2.4971753, and with one more to stay
          (let [world (line 4 {:outcomes {(inc begin) {:outcome {2 1.0}} 4 {:outcome {1 1.0}}}}) opts {:preferences [0.0 1.5 0.7]}]
            (is? [[[begin on] [(inc begin) stay]] :view (inc begin) [0.0 0.0 1.0] 1.0] (asked world begin (assoc opts :budget {:steps 2})))
            (is? [[[begin on] [(inc begin) on] [(+ 2 begin) (if rooms? on other)]] :goal 4 [0.0 1.0 0.0] 1.0] (asked world begin (assoc opts :budget {:steps 3}))))))
      (testing "nothing is known of what comes, which is better than all that is known"
        (let [[from at signal] (if rooms? [2 3 on] [1 2 other]) focus (asked (line nil {:leads {at (assoc (leads at) signal [[1.0 nil]])}}) from {}) names (atom [])]
          (is? [[[from on] [at signal]] :unknown nil [0.5 0.5] 1.0] focus)
          (is (= [[] :unknown []] (conj ((juxt :way :ended) (plan/follow nil [{:place 0 :weight 1.0 :features {:look {0 1.0}}}] (update focus :way rest) {:place-ref (fn [_ _ name] (swap! names conj name))})) @names))
              "then that is where it went, whatever that is")))
      (testing "it was there before, and nothing better follows"
        (is? [[[2 on] [3 on] [4 on]] :nothing-better 4 [1.0 0.0] 1.0] (asked (line nil {}) 2 {}))
        ;; there is something else that it likes, and that is as good as it gets
        (is? [[[0 on] [1 on] [2 stay]] :nothing-better 2 [0.0 0.0 1.0] 1.0] (asked (line nil {:outcomes {2 {:outcome {2 1.0}}}}) 0 {:preferences [0.0 1.5 0.7]})))
      (testing "most likely the signal does nothing, for want of something that is asked for, or by chance"
        (let [[from at signal] (if rooms? [2 3 on] [1 2 other]) maybe [[0.3 4] [0.7 at]] guard {:there {0 {:look #{:open}}}}
              world (line 4 (cond-> {:leads {at (assoc (leads at) signal maybe)}} (not rooms?) (assoc-in [:leads 3] (assoc (leads 3) on [[0.3 4] [0.7 3]] other [[0.3 4] [0.7 3]]))))
              asks (assoc-in world [nil :needs] {at {signal guard}}) told (fn [world' steps] (asked world from {:links #(table/links world' %2) :budget {:steps steps}}))]
          (doseq [[steps ended times] [[nil :nothing-better 1] [2 :view 1] [4 :view 3]]]
            (is? [(into [[from on]] (repeat times [at signal])) ended at [1.0 0.0] (reduce * (repeat times 0.7))] (told world steps))
            (is? [[[from on] [at signal]] :guard at [1.0 0.0] 0.7] (told asks steps))
            (is (= [nil guard] (map :guard (:way (told asks steps))))))))
      (testing "it goes on from the likeliest of all places where it may be, and by the likeliest that comes"
        (let [slips [[0.75 2] [0.25 1]] world (line 4 {:leads {1 (cond-> (assoc (leads 1) on slips) (not rooms?) (assoc other slips))}}) way (if rooms? [[1 on] [2 on] [3 on]] [[1 on] [2 other]])
              focus (:focus (rollout world (conj (table/belief world [[0.8 1]]) (unknown 0.2)) signals (merge wanted (by-names world))))]
          (is? [way :goal 4 [0.0 1.0] (* 0.8 0.75)] focus)
          (is (every? true? (map close? (cons 0.75 (repeat 1.0)) (map :weight (:way focus)))) "how likely each step is by itself"))
        ;; It is more likely to come back to 1, but what that shows now may be either of two things
        (let [either [[0.6 1] [0.4 4]] world (line 4 {:shows {1 {:look {1 0.5 5 0.5}}} :leads {3 {on either other either stay 3}}})]
          (is? [[[3 on]] :goal 4 [0.0 1.0] 0.4] (asked world 3 {}))))))
  (testing "it has seen no further"
    (let [{:keys [way ended] end :for} (:focus (plan/rollout nil [{:place 0 :weight 1.0 :features {:look {:any 1.0}} :overlay {}}] [:next] {:step counting :gamma 0.5 :preferences [0.0 0.0] :budget {:nodes 4}}))]
      (is (= [[0 1 2 3] :view 4] [(map :place way) ended (:place end)]))))
  ;; There are two places that look the same where one of the signals may lead. Of the numbers modulo 5 only the square is seen
  (doseq [[name [begin left right yard :as places] [across out :as signals] shows]
          [["rooms" [:hall :left :right :yard] [:lift :out] {:hall {:look 0} :left {:look 1} :right {:look 1} :yard {:look 2}}] ["numbers" [4 2 3 1] [:root :square] {4 {:look 1} 2 {:look 4} 3 {:look 4} 1 {:look 0}}]]
          [p steps ended end weight] [[0.6 [[begin across]] :unsure left 0.6] [0.95 [[begin across] [left out]] :nothing-better begin 0.95]]
          :let [world {nil {:shows shows :leads {begin {across [[p left] [(- 1.0 p) right]] out yard} left {out begin} right {out begin} yard {across yard out yard}} :outcomes (wanted-at nil places)}}
                focus (:focus (rollout world (table/belief world [[1.0 begin]]) signals (merge wanted (by-names world))))]]
    (testing [name "where it is not sure where it is" p]
      (is (= [steps ended end] [(mapv (juxt :place :signal) (:way focus)) (:ended focus) (get-in focus [:for :place])]))
      (is (close? weight (:weight focus)) focus)))
  ;; Now each place shows what two of them do, and it begins at one of two that look the same, with 0.6 and 0.4. From the first
  ;; the signal leads to `left` with 0.6, or nowhere, from the second always to `right`. So it is most likely to come to `left`,
  ;; 0.36 of all, but if it sees what that shows it is rather at `right`, 0.4. If each mostly has a sound of its own, it knows by
  ;; the likelier one that it is at `left`
  (doseq [[name [this that left right yard] [across out :as signals] shows]
          [["rooms" [:hall :parlor :left :right :yard] [:lift :out] {:hall 0 :parlor 0 :left 1 :right 1 :yard 2}] ["numbers" [4 1 3 2 0] [:double :less] {4 1 1 1 3 4 2 4 0 0}]]
          [tells? steps ended end weight] [[false [[this across]] :unsure left 0.36] [true [[this across] [left out]] :goal yard 0.36]]
          :let [world {nil {:shows (update-vals shows #(hash-map :look %))
                            :leads {this {across [[0.6 left] [0.4 this]] out this} that {across right out that} left {across left out yard} right {across right out this} yard {across yard out yard}}
                            :outcomes (into {} (for [[at comes] (wanted-at yard (keys shows))] [at (assoc comes :sound (cond (not tells?) {0 1.0} (= at left) {0 0.05 1 0.95} :else {0 0.95 1 0.05}))]))}}
                focus (:focus (rollout world (table/belief world [[0.6 this] [0.4 that]]) signals (merge wanted (by-names world) {:certain 0.6 :preferences {:outcome [0.0 1.5] :sound [0.0 0.0]}})))]]
    (testing [name "where it may be at two places that look the same" tells?]
      (is (= [steps ended end] [(mapv (juxt :place :signal) (:way focus)) (:ended focus) (get-in focus [:for :place])]))
      (is (close? weight (:weight focus)) focus))))

(deftest the-goal-is-where-all-comes-that-is-preferred
  ;; It takes two steps to 4, and something that it likes comes after the first
  (doseq [[name {:keys [signals leads]}] in-a-line
          :let [[on other] signals [from at signal] (if (= "rooms" name) [2 3 on] [1 2 other])]
          [what preferences weights first-comes then-comes outcome]
          [["one of two things comes first" {:sound [0.0 1.5] :taste [0.0 1.5]} nil {:sound {1 1.0} :taste {0 1.0}} {:sound {1 1.0} :taste {1 1.0}} {:sound [0.0 1.0] :taste [0.0 1.0]}]
           ["one of them does not count" {:sound [0.0 1.5] :taste [0.0 1.5]} {:taste 0.0} {:sound {0 1.0} :taste {0 1.0}} {:sound {1 1.0} :taste {0 1.0}} {:sound [0.0 1.0] :taste [1.0 0.0]}]
           ["one of them is as good either way" {:sound [0.0 1.5] :taste [0.5 0.5]} nil {:sound {0 1.0} :taste {1 1.0}} {:sound {1 1.0} :taste {0 0.5 1 0.5}} {:sound [0.0 1.0] :taste [0.5 0.5]}]
           ["it is likely then, and was not before" [0.0 1.5] nil {:outcome {0 0.6 1 0.4}} {:outcome {0 0.4 1 0.6}} [0.4 0.6]]]]
    (testing [name what]
      (let [nothing (if (map? preferences) {:sound {0 1.0} :taste {0 1.0}} {:outcome {0 1.0}}) world (line leads nil {:outcomes (assoc (zipmap (range 5) (repeat nothing)) at first-comes 4 then-comes)})
            {:keys [way ended] end :for} (:focus (rollout world (table/belief world [[1.0 from]]) signals (cond-> (merge wanted (by-names world) {:preferences preferences}) weights (assoc :modality-weights weights))))]
        (is (= [[[from on] [at signal]] :goal 4 outcome] [(mapv (juxt :place :signal) way) ended (:place end) (:outcome end)]))))))

(deftest what-it-goes-to-learn-is-what-it-is-for
  ;; All that may come is as good, and the most is left to learn of the signal that leads from 2 to 3. After that nothing is
  ;; better than anything else
  (doseq [[name {:keys [signals leads]}] in-a-line]
    (testing name
      (let [there (first (filter #(= 3 ((leads 2) %)) signals)) world (line leads nil {:teaches {2 {there {:outcome [0.4]}} 1 {(first signals) {:outcome [0.1]}} 4 (zipmap signals (repeat {:outcome [0.05]}))}})
            {:keys [way ended] end :for} (:focus (rollout world (table/belief world [[1.0 1]]) signals (merge wanted (by-names world) {:preferences [0.0 0.0] :parameter-novelty-weight 1.0 :info-gain-weight 1.0})))]
        (is (= [[1 2] :nothing-better {:place 3 :shows {:look 3} :outcome [1.0 0.0] :teaches 0.4}] [(map :place way) ended end]))
        (testing "unless something better comes on the way on"
          (let [world (assoc-in world [nil :outcomes 4] {:outcome {0 0.6 1 0.4}})
                {:keys [way ended] end :for} (:focus (rollout world (table/belief world [[1.0 1]]) signals (merge wanted (by-names world) {:preferences [0.0 0.2] :parameter-novelty-weight 1.0 :info-gain-weight 1.0})))]
            (is (= 4 (:place end)) [(map :place way) ended end])))))))

(deftest a-way-ends-where-something-else-comes-than-was-told
  (doseq [[name by before world] both-kinds
          :let [{:keys [steps shows]} (ways-there name by before) opened (peek (peek steps)) sense (if (= :there by) :look ({"rooms" :held "numbers" :register} name))
                {:keys [focus]} (rollout world (table/belief world [[1.0 2]]) (signals name) (merge wanted (by-names world)))
                go (fn [belief focus] (plan/follow world belief focus (by-names world)))
                as-told (rest (reductions (fn [belief [_ signal]] [(first (:hypotheses (table/step world belief signal {})))]) (table/belief world [[1.0 2]]) steps))]
          n (range 1 (inc (count steps)))
          :let [before-it (reduce (fn [focus belief] (go belief focus)) focus (take (dec n) as-told)) [now :as belief] (nth as-told (dec n)) shown (nth shows (dec n)) left (drop n steps)
                ends (fn [belief] ((juxt :way :ended) (go belief before-it))) so (fn [weight h] (assoc h :weight weight)) shows-look (fn [h sense look] (assoc-in h [:features sense] {look 1.0}))]]
    (testing [name by before n]
      (is (= [left :goal] [(map (juxt :place :signal :guard) (:way (go belief before-it))) (:ended (go belief before-it))]) "it goes on as long as all is as it was told")
      (is (= [[] :elsewhere] (ends [(assoc now :place :somewhere)])))
      (testing "what is asked for later counts, unless that is done on the way"
        (is (= [[] (if (and (some #(= opened (peek %)) (take-while #(not= {:at #{0}} (peek %)) left)) (or (= :agent by) (= 0 (:place now)))) :guard :otherwise)]
               (ends [(shows-look now sense :broken)]))))
      (is (= [[] (if (and (= :there by) (= 0 (:place now)) (= (shown :look) (first (get-in opened [:there 0 :look])))) :guard :otherwise)] (ends [(shows-look now :look :painted)])))
      (testing "who does not know for certain has to think again"
        (is (= [[] :unsure] (ends [(unknown 1.0)]) (ends [(so 0.5 now) (so 0.5 (assoc now :place :somewhere))]) (ends [(so 0.5 now) (so 0.5 (shows-look now :look :painted))]) (ends [(so 0.6 now) (unknown 0.4)])))
        (is (= left (map (juxt :place :signal :guard) (first (ends [(so 0.95 now) (so 0.05 (assoc now :place :somewhere))]))) (map (juxt :place :signal :guard) (first (ends [(so 0.5 now) (so 0.5 (assoc now :reading :other))])))))
        (is (= [[] :unsure] ((juxt :way :ended) (plan/follow world [(so 0.95 now) (so 0.05 (assoc now :place :somewhere))] before-it (assoc (by-names world) :certain 0.99))))))
      (testing "a place may be called otherwise by then"
        (let [asked (atom []) called (fn [state reading name] (swap! asked conj [state reading name]) (if (= name (:place now)) :new-name name))]
          (is (= left (map (juxt :place :signal :guard) (:way (plan/follow :by-now [(assoc now :place :new-name :reading :r)] before-it {:place-ref called})))))
          (is (= [[:by-now :r (:place now)]] @asked)))))))

(deftest what-a-step-asks-for-is-told-by-the-link-that-it-goes-by
  ;; From 3 the first signal leads to 4, which is wanted. Nothing is known of the `:third` place
  (doseq [[name {:keys [signals leads]}] in-a-line
          :let [[on other] signals link (fn [signal to guard] {:signal signal :to to :guard guard}) shows (fn [& looks] {:shows {:look (set looks)}}) maybe-lit {:there {:third {:look #{:lit}}}}
                asked (fn [world from links] (let [{:keys [way ended]} (:focus (rollout world (mapv #(assoc-in % [:overlay :places 0 :look] :new) (table/belief world [[1.0 from]])) signals (assoc wanted :links (fn [_ place] (links place)))))]
                                               [ended (mapv (juxt :place :guard) way)]))
                at-3 (fn [& links] {3 links}) world (line leads 4 {})]]
    (testing name
      (doseq [[what links guard]
              [["it is that of the likeliest" (at-3 (link on 4 (shows 3)) (link on 4 (shows 3 5))) (shows 3)]
               ["and of none that is known not to hold, by what shows here" (at-3 (link on 4 (shows 5)) (link on 4 (shows 3))) (shows 3)]
               ["asked for by the name of the place" (at-3 (link on 4 {:there {3 {:look #{5}}}}) (link on 4 (shows 3))) (shows 3)]
               ["or by what has changed elsewhere" (at-3 (link on 4 {:there {0 {:look #{0}}}}) (link on 4 {:there {0 {:look #{:new}}}})) {:there {0 {:look #{:new}}}}]
               ["what is not known may be so" (at-3 (link on 4 maybe-lit) (link on 4 (shows 3))) maybe-lit]
               ["another signal does not count" (at-3 (link other 4 (shows 3)) (link on 4 maybe-lit)) maybe-lit]
               ["nor does one that leads elsewhere" (at-3 (link on 2 (shows 3)) (link on 4 maybe-lit)) maybe-lit]
               ["nothing is known of any" (at-3 (link on 2 (shows 3))) nil]
               ["it asks for nothing" (at-3 (link on 4 nil) (link on 4 (shows 3))) nil]]]
        (testing what (is (= [:goal [[3 guard]]] (asked world 3 links)))))
      (testing "a step that leads nowhere goes by no link"
        (is (= [:goal [[4 nil]]] (asked world 4 (fn [place] (when (= 4 place) [(link on 4 (shows 4))]))))))
      (testing "what it changes may ask for something as well"
        ;; the looks have to be allowed by both
        (is (= [:goal [[3 {:at #{3} :shows {:look #{3}} :there {:third {:look #{:lit}}}}]]]
               (asked (assoc-in world [nil :changes] [{:by on :at 3 :if (shows 3 4) :then {0 {:look :lit}}}]) 3 (at-3 (link on 4 (merge maybe-lit (shows 2 3))))))))
      (let [[from at so] (if (= "rooms" name) [2 3 [on]] [1 2 [on other]]) stays (fn [p] (line leads 4 {:leads {3 {on [[p 4] [(- 1.0 p) 3]] other [[p 4] [(- 1.0 p) 3]]}}}))]
        (testing "if it most likely stays that is for want of what the likeliest asks for, unless one is known to hold"
          (doseq [[what links ended guard]
                  [["nobody knows" (at-3 (link on 4 maybe-lit) (link on 4 (shows 5))) :guard maybe-lit]
                   ["it does not hold" (at-3 (link on 4 (shows 5)) (link on 4 maybe-lit)) :guard (shows 5)]
                   ["one holds, so that is by chance" (at-3 (link on 4 maybe-lit) (link on 4 (shows 3))) :nothing-better nil]
                   ["it does not lead on" (at-3 (link on 3 maybe-lit)) :nothing-better nil]
                   ["that is another signal" (at-3 (link other 4 maybe-lit)) :nothing-better nil]]]
            (testing what (is (= [ended [[3 guard]]] (asked (stays 0.3) 3 links))))))
        (testing "it is known to stay, so it does not go there for that"
          (is (= [:nothing-better [[3 nil]]] (asked (stays 0.0) 3 (at-3 (link on 4 maybe-lit))))))
        (testing "it may stay, but most likely it gets on"
          (is (= [:goal [[from maybe-lit] [at nil]]]
                 (asked (line leads 4 {:leads {from (merge (leads from) (zipmap so (repeat [[0.7 at] [0.3 from]])))}}) from (fn [place] (when (= from place) [(link on at maybe-lit)]))))))))))

(deftest what-a-place-asks-for-itself-counts-there-only
  ;; It is at 1 and that does not show what it did, 1
  (doseq [[name [on other]] [["rooms" [:on :back]] ["numbers" [:next :double]]]
          [what asked-here asked-next ended]
          [["the next step asks for that" {:shows {:look #{1}}} nil :guard]
           ["it allows this as well" {:shows {:look #{1 9}}} nil :otherwise]
           ["that is asked for at 2, of what shows there" nil {:shows {:look #{1 2}}} :otherwise]
           ["that is asked for at 2, of what shows here" nil {:there {1 {:look #{1}}}} :guard]
           ["of what shows at another place" nil {:there {0 {:look #{1}}}} :otherwise]]]
    (testing [name what]
      (is (= [[] ended]
             ((juxt :way :ended) (plan/follow nil [{:place 1 :weight 1.0 :features {:look {9 1.0}}}]
                                              {:way [{:place 0 :signal on :guard nil :to 1 :shows {:look 1}} {:place 1 :signal on :guard asked-here :to 2 :shows {:look 2}} {:place 2 :signal other :guard asked-next :to 4 :shows {:look 4}}] :ended :goal})))))))

(deftest what-a-step-asks-for-is-looked-up-when-it-is-read
  (doseq [[name by before world] both-kinds]
    (testing [name by before]
      (let [{:keys [steps places]} (ways-there name by before) asked (atom []) {{:keys [way]} :focus} (rollout world (table/belief world [[1.0 2]]) (signals name) (assoc wanted :links (fn [world place] (swap! asked conj place) (table/links world place))))
            leads-on (set (map ffirst (filter (fn [[[from] to]] (not= from to)) (map vector steps places))))]
        (is (= [] @asked))
        (is (= [2 [2]] [(:place (first way)) @asked]) "one after the other")
        (is (= [(count steps) leads-on (count leads-on)] [(count way) (set @asked) (count @asked)]) "and each place once")))))

;; ---- what it gives ----

(deftest it-gives-what-the-rollout-on-a-table-gives
  (let [world {nil {:shows {0 {:look 0} 1 {:look 1}} :leads {0 {0 0 1 1} 1 {0 0 1 1}}
                    :outcomes {0 {:outcome {0 1.0}} 1 {:outcome {1 1.0}}}}}
        opts (merge wanted {:costs [0.1 0.2] :action-durations {1 2.0} :planning-temperature 0.5})
        old (efe/rollout (belief/make-action-model {:actions 2 :states 2 :outcomes 2}) (assoc opts :state 0))
        {:keys [candidate-scores scores efes margin action-probs uncertainty] :as new} (rollout world (table/belief world [[1.0 0]]) [0 1] opts)
        keys-of (comp set keys)]
    (is (= #{} (set/difference (keys-of old) (keys-of new))))
    (doseq [action [0 1] k [nil :terms]
            :let [part (fn [result] (cond-> (get-in result [:candidate-scores action]) k k))]]
      (is (= #{} (set/difference (keys-of (part old)) (keys-of (part new))))))
    (is (= #{} (set/difference (keys-of (first (get-in old [:candidate-scores 0 :trace]))) (keys-of (first (get-in new [:candidate-scores 0 :trace]))))))
    (is (= [1 1] ((juxt :chosen :action) new)))
    (is (= 1 (:chosen (decision/combine-proposals new {}))) "and the decision goes by it")
    (is (= efes (update-vals scores -) (update-vals candidate-scores :efe)))
    ;; 1 for ever: (0.2231435513 + 2 * 0.2) / (1 - 0.9^2) = 3.2797029016
    ;; 0 before that: 1.6094379124 + 0.1 + 0.9 * 3.2797029016 = 4.6611705238
    (is (every? true? (map close? [4.6611705238 3.2797029016] (map efes [0 1]))) efes)
    (is (close? 1.3814676222 margin))
    ;; 1 / (1 + e^(1.3814676222 / 0.5)) = 0.05936
    (is (close? 1.0e-5 0.05936 (action-probs 0)) action-probs)
    (is (< 0.0 uncertainty 1.0)))
  (testing "with more than one modality"
    (let [world {nil {:shows {0 {:look 0}} :leads {0 {:a 0}} :outcomes {0 {:sound {0 0.25 1 0.75} :taste {0 1.0}}}}}
          {:keys [candidate-scores]} (rollout world (table/belief world [[1.0 0]]) [:a]
                                              (merge wanted {:gamma 0.0 :preferences {:sound [0.0 0.0] :taste [0.0 0.0 0.0]} :modality-weights {:taste 2.0}}))
          terms (get-in candidate-scores [:a :terms])]
      ;; log 2 + 2 log 3, of which twice nothing is unsure about the taste
      (is (close? 2.8903717579 (:total-efe terms)) terms)
      (is (close? 2.1972245773 (get-in terms [:modality-terms :taste :pragmatic])) terms)
      (is (close? 0.5623351446 (:ambiguity terms)) "0.25 log 4 + 0.75 log 4/3")))
  (testing "and says what is wrong with what it is given"
    (let [world {nil {:shows {0 {:look 0}} :leads {0 {:a 0}}}} go (fn [opts] (rollout world (table/belief world [[1.0 0]]) [:a] (merge wanted opts)))]
      (doseq [wrong [{:gamma 1.5} {:planning-temperature 0.0} {:budget {:nodes 0}} {:budget {:least 0}} {:budget {:beam 0}} {:budget {:tries 0}} {:budget {:histories 0}} {:certain 2.0} {:by :magic} {:ending [:over]} {:ending {:over true}}
                     {:preferences {:sound [0.0 0.0]} :modality-weights {:taste 1.0}}
                     {:preferences-fn [0.0 0.0]} {:preferences-fn (constantly nil)} {:preferences-fn (constantly [0.0 :much])}
                     {:modality-preferences-fns {:taste (constantly [0.0 0.0])}} {:preferences {:sound [0.0 0.0]} :modality-preferences-fns {:taste (constantly [0.0 0.0])}}]]
        (is (= :invalid-efe-input (try (go wrong) nil (catch Exception e (:error (ex-data e))))) wrong))
      (testing "a vector of preferences does not tell whether they are for what ends it all"
        (is (= :invalid-efe-input (try (rollout (assoc-in world [nil :outcomes] {0 {:outcome {1 1.0}}}) (table/belief world [[1.0 0]]) [:a] (assoc wanted :ending {:outcome #{1}})) nil (catch Exception e (:error (ex-data e)))))))
      (testing "an outcome that there is no preference for"
        (let [world (assoc-in world [nil :outcomes] {0 {:outcome {2 1.0}}})]
          (is (= {:error :invalid-efe-input :outcome 2 :preferences 2} (try (rollout world (table/belief world [[1.0 0]]) [:a] wanted) nil (catch Exception e (ex-data e)))))))
      (doseq [[named belief signals] [[:place-belief [] [:a]] [:place-belief (table/belief world [[0.0 0]]) [:a]] [:signals (table/belief world [[1.0 0]]) []]]]
        (is (contains? (try (rollout world belief signals wanted) nil (catch Exception e (ex-data e))) named) named)))))

(deftest nothing-in-it-is-about-space
  (is (= [] (vec (re-seq #"(?i)\b(?:room|door|wall|object|thing|floor|corridor|street|building)s?\b" (slurp "src/holon/agent/place_plan.clj"))))))

;; ---- by many readings ----

(def ^:private by-many
  "A row of four of which nobody knows which of twelve readings is so. They differ a little in how often `on` leads on, and in eight of them
  the `gate` opens to the last one from the third, in the others the `other` signal does. Until it is tried nothing tells which of these it is."
  (into {} (for [[name places [on back gate other]] [["rooms" [:hall :yard :garden :attic] [:walk :return :lift :push]] ["numbers" [1 2 4 8] [:double :half :square :negate]]]
                 :let [[a b c d] places readings (range 12) shares (map #(/ (+ 1.0 %) 78.0) readings)
                       world (into {} (for [i readings :let [p (- 0.95 (* 0.002 i)) opens? (< 3 i)]]
                                        [i {:shows (zipmap places (map #(hash-map :look %) (range))) :outcomes (wanted-at d places)
                                            :leads {a {on [[p b] [(- 1.0 p) a]] back a gate a other a} b {on [[p c] [(- 1.0 p) b]] back a gate b other b}
                                                    c {on c back b gate (if opens? d c) other (if opens? c d)} d {on d back d gate d other d}}}]))]]
             [name {:world world :places places :signals [on back gate other] :belief (fn [at] (table/belief world (map (fn [i p] [p at i]) readings shares)))}])))

(deftest a-belief-is-one-situation-by-all-its-readings
  (doseq [[name {:keys [world signals belief] [a _ c d] :places [on _ gate other] :signals}] by-many counts [0.0 1.0]
          :let [opts (-> wanted (assoc :info-gain-weight counts) (update :preferences #(hash-map :outcome %)))]]
    (testing [name counts]
      (testing "it comes to what it does if all readings are gone through one by one, and that is not what the likeliest of them alone would come to"
        (doseq [[at likeliest-tells?] [[a false] [c true]] :let [expected (as-defined world (belief at) signals opts 3) {:keys [left-out] :as result} (rollout world (belief at) signals (merge opts {:certain 1.0 :budget {:nodes 5000 :least 5000 :steps 3}}))]]
          (is (same-scores? expected result) [at expected (:efes result)])
          (is (= 0.0 left-out) "no more are left out than the budget says")
          (is (= likeliest-tells? (< 0.01 (abs (- (expected gate) ((as-defined world [(assoc (peek (belief at)) :weight 1.0)] signals opts 3) gate))))))))
      (testing "to look ahead for ever takes no more than there are places"
        (let [{:keys [stopped chosen efes left-along beliefs] :as few} (rollout world (belief a) signals (assoc opts :budget {:nodes 40}))
              all (rollout world (belief a) signals (assoc opts :certain 1.0 :budget (all-of-it 1500)))]
          (is (= [on on] [chosen (:chosen all)]) [efes (:efes all)])
          ;; if it counts to be told by which reading it is there is always a little more of that
          (when (zero? counts) (is (= :settled stopped)))
          (is (< left-along 0.1))
          ;; a step costs between 0.2231435513 and 1.6094379124, and so it is for ever if one of ten counts less each time
          (doseq [signal signals]
            (is (<= (abs (- (efes signal) ((:efes all) signal))) (+ 1.0e-6 (* (+ (:left-out few) (:left-out all)) 13.8629436112))) [signal efes (:efes all) (:left-out few) (:left-out all)]))))
      (testing "readings that differ in what comes next are kept apart: once the gate did not open it is the other signal, whatever was likelier before"
        (let [shut (:hypotheses (table/step world (belief c) gate {})) there (filterv #(= c (:place %)) shut) some-share (reduce + (map :weight there)) there (mapv #(update % :weight / some-share) there)]
          (is (= [gate other] (map #(:chosen (rollout world % signals (assoc opts :budget {:nodes 40}))) [(belief c) there])))
          (is (= (range 4) (sort (map :reading there))))))))
  (testing "it does not settle while the best way strays too much into beliefs that were not opened"
    (let [world {:a {:shows {0 {:look :s} 1 {:look :g}}
                     :leads {0 {:go 1 :bad 0} 1 {:go [[0.7 1] [0.3 0]] :bad 0}}
                     :outcomes {0 {:outcome {0 1.0}} 1 {:outcome {1 1.0}}}}
                 :b {:shows {0 {:look :s} 1 {:look :g}}
                     :leads {0 {:go 1 :bad 0} 1 {:go [[0.05 1] [0.95 0]] :bad 0}}
                     :outcomes {0 {:outcome {0 1.0}} 1 {:outcome {1 1.0}}}}}
          begin (table/belief world [[0.5 0 :a] [0.5 0 :b]])
          few (rollout world begin [:go :bad] (merge wanted {:gamma 0.9 :budget {:nodes 4 :least 1}}))
          more (rollout world begin [:go :bad] (merge wanted {:gamma 0.9 :budget {:nodes 16 :least 1}}))]
      (is (= :budget (:stopped few)) "at nodes=4, >10% strays so it must not settle")
      (is (= :settled (:stopped more)) "once opened enough it settles")
      (is (< (:left-along more) 0.1) (:left-along more))))
  (testing "minority readings with distinct opaque place names are expanded and settle within a tight budget"
    (doseq [[name [on back]] [["rooms" [:walk :return]] ["numbers" [:double :half]]]]
      (testing name
        (let [readings (range 6)
              shares [0.7 0.06 0.06 0.06 0.06 0.06]
              world (into {} (for [r readings
                                   :let [p0 [r 0] p1 [r 1] p2 [r 2] p3 [r 3]]]
                               [r {:shows {p0 {:look 0} p1 {:look 1} p2 {:look 2} p3 {:look 3}}
                                   :leads {p0 {on [[0.92 p1] [0.08 p0]] back p0}
                                           p1 {on [[0.92 p2] [0.08 p1]] back p0}
                                           p2 {on [[0.92 p3] [0.08 p2]] back p1}
                                           p3 {on [[0.92 p3] [0.08 p2]] back p2}}
                                   :outcomes (wanted-at p3 [p0 p1 p2 p3])}]))
              begin (table/belief world (map (fn [r s] [s [r 0] r]) readings shares))
              res (rollout world begin [on back] (merge wanted {:budget {:nodes 8 :least 4}}))]
          (is (= on (:chosen res)))
          (is (= :settled (:stopped res)) (select-keys res [:stopped :situations :beliefs :left-along]))
          (is (< (:left-along res) 0.1) (:left-along res)))))))

;; ---- on what was learned ----

;; What a map holds is not to be seen by the world: if everything is one place that looks otherwise each time, there are no places on it, whatever
;; the name. So each world says what it is taken for, and `each-map-is-what-it-is-taken-for` asks whether that is so

(def ^:private with-a-hole
  "Three by three without the one in the middle, once as places and once as the numbers 2^a * 3^b. The way around closes by one link."
  (let [open (set (for [x (range 3) y (range 3) :when (not= [1 1] [x y])] [x y])) moves [[0 1] [0 -1] [1 0] [-1 0]]
        number (fn [[a b]] (long (* (Math/pow 2 a) (Math/pow 3 b)))) at (into {} (map (juxt number identity)) open)
        go (fn [signals here signal] (let [to (mapv + here (nth moves (.indexOf signals signal)))] (if (open to) to here)))]
    {"rooms" {:from [0 0] :signals [:a :b :c :d] :goal [2 2] :leads (partial go [:a :b :c :d])}
     "numbers" {:from 1 :signals [:triple :third :double :half] :goal 36 :leads (fn [x signal] (number (go [:triple :third :double :half] (at x) signal)))}}))

(def ^:private learned-worlds
  {;; Beyond the goal nobody ever went: of what two of the signals do there nothing is known
   "rooms" (merge (with-a-hole "rooms") {:seed 5 :moments 140 :holds :places :starts [[0 0] [1 0] [0 1] [0 2]] :far [4 3 3 2]})
   "numbers" {:from 1 :signals [:next :double :before] :goal 6 :seed 5 :moments 100 :holds :looks
              :starts [1 0 8 4] :far [3 3 2 2]
              :leads (fn [x signal] (mod (case signal :next (inc x) :double (* 2 x) :before (dec x)) 9))}
   ;; Every signal was given everywhere. That the way around closes on the other side it does not quite believe, so it is only asked where that makes no difference
   "rooms, all tried" (merge (with-a-hole "rooms") {:seed 9 :moments 140 :holds :places :starts [[0 0] [1 0]] :far [4 3]})
   "powers, all tried" (merge (with-a-hole "numbers") {:seed 9 :moments 140 :holds :places :starts [1 2] :far [4 3]})})

(defn- wanting
  "A step that also tells what comes of it: what is wanted comes with what is
  `sensed` at the goal. Which look that is has to be asked in each `state`, as they
  go by other numbers when all was gone through again."
  [state sensed]
  (let [look (looks/recognize (get-in state [:senses :look]) sensed)]
    (fn [state belief signal budget]
      (update (frames/generative-step state belief signal budget) :hypotheses
              (partial mapv (fn [{:keys [place features] :as h}]
                              (let [p (get-in features [:look look] 0.0)]
                                (cond-> h place (assoc :outcome-dist {:outcome {0 (- 1.0 p) 1 p}})))))))))

(defn- learned
  "What is known of a world after some time there, and where the walk ended."
  [{:keys [goal seed moments] :as world}]
  (let [walk (walks/wandered world seed moments) state (reduce (fn [state [signal at]] (frames/observe state signal (walks/pattern at))) frames/nothing walk)]
    {:state (frames/in-thought state) :at (second (peek walk)) :step (wanting state (walks/pattern goal))}))

(def ^:private known-worlds (delay (update-vals learned-worlds #(merge % (learned %)))))

(defn- shortest
  "The signals on a shortest way from one place to another."
  [{:keys [signals leads]} from to]
  (loop [ways {from []}]
    (or (ways to)
        (recur (into ways (for [[at way] ways signal signals :let [next-one (leads at signal)] :when (not (ways next-one))]
                            [next-one (conj way signal)]))))))

(deftest each-map-is-what-it-is-taken-for
  (doseq [[name {:keys [signals leads goal holds starts state at] :as world}] @known-worlds]
    (testing name
      (let [go (fn [[state at] signal] (let [to (leads at signal)] [(frames/observe state signal (walks/pattern to)) to]))
            all (loop [all #{at}] (let [more (into all (for [at all signal signals] (leads at signal)))] (if (= all more) all (recur more))))
            [_ called] (reduce (fn [[[_ at :as now] called] there]
                                 (let [[state :as now] (reduce go now (shortest world at there))] [now (assoc called there (:place (apply max-key :weight (frames/place-belief state))))]))
                               [[state at] {}] (sort all))
            rules (mapcat (comp seq :modules) (:rulesets state)) begin (map (fn [start] (count (frames/place-belief (first (reduce go [state at] (shortest world at start)))))) starts)]
        (case holds
          ;; each is another place, the rules that hold say what leads back, one link closes the way around, and it hangs on which of many readings is so
          :places (do (is (= (count all) (count (set (vals called)))) called)
                      (is (= (set signals) (set (map key rules))))
                      (is (= 1 (count (frames/links state))))
                      (is (< 10 (reduce min begin)) begin))
          ;; all are one place, and what a signal does goes by what shows there
          :looks (do (is (= 1 (count (set (vals called)))) called)
                     (is (empty? rules))
                     (is (empty? (frames/links state)))))))))

;; A button opens a gate in another room, and at 3 it is changed whether 4 can be doubled once
;; more. That shows where the way leads on, or only where the signal is given, or at a third place

(defn- going [{:keys [world state w] :as one} signals] (let [[state w] (@#'elsewhere/went world state w signals)] (assoc one :state state :w w)))
(defn- way-to [{:keys [world w]} place] (@#'elsewhere/route world w #(= place (:at %))))

(def ^:private opened-elsewhere
  "By what it is and where that shows, one that knows it and is where the signal is given. It has
  been where the way leads that has to be opened, which is where it wants to be, and has found
  that one can stay there. It has seen what is so."
  (delay (into {} (for [[seen worlds] {"where it leads on" @#'elsewhere/worlds "where it is given" @#'elsewhere/levers "at a third place" @#'elsewhere/chains}
                        [name {[here given] :gives [there way goal] :opens :as world}] worlds :let [[state w] (@#'elsewhere/ready name 1 0 worlds)]]
                    [[name seen]
                     (reduce (fn [one signals] (going one (signals one)))
                             {:world world :signals (:signals world) :given given :there there :goal goal :state state :w w :step #(wanting % (@#'elsewhere/sensed world {:at goal}))}
                             [#(way-to % goal) (constantly [way way way]) #(way-to % there) #(way-to % here)])]))))

(def ^:private changed-in-thought
  "What such a one would believe if it gave the signal, went a step on its way to what that
  changes, and saw what it expects: the likeliest three of all those hypotheses."
  (delay (update-vals @opened-elsewhere
                      (fn [{:keys [state given there step] :as one}]
                        (let [state (frames/in-thought state) thought (reduce (fn [belief signal] (:hypotheses (frames/generative-step state belief signal {}))) (frames/place-belief state) [given (first (way-to one there))])
                              few (take 3 (sort-by (comp - :weight) (filter :place thought))) all (reduce + (map :weight few))
                              seen (fn [looks] {(key (apply max-key val looks)) 1.0})]
                          (assoc one :state state :step (step state) :belief (mapv #(-> % (update :weight / all) (update :features update-vals seen)) few)))))))

(defn- believed [{:keys [state belief]}] (or belief (frames/place-belief state)))

(deftest what-is-foretold-of-a-belief-is-what-is-foretold-of-its-parts
  ;; The table asks for each situation by itself, so this has to hold for any step
  (let [parts (fn [{:keys [hypotheses]} share]
                (for [{:keys [place reading overlay weight features]} hypotheses [p shown] (table/every-way features) :when (pos? (* weight p))]
                  {[place reading overlay shown] (* share weight p)}))
        sharp (fn [belief] (for [h belief [p shown] (table/every-way (:features h))] [(* (:weight h) p) (assoc h :weight 1.0 :features (update-vals shown #(hash-map % 1.0)))]))
        off (fn [step state belief signal]
              (let [whole (apply merge-with + (parts (step state belief signal {}) 1.0))
                    each (apply merge-with + (for [[p h] (sharp belief) part (parts (step state [h] signal {}) p)] part))]
                (reduce max (for [k (into (set (keys whole)) (keys each))] (abs (- (get whole k 0.0) (get each k 0.0)))))))]
    (doseq [[name {:keys [signals state step] :as one}] (merge @known-worlds @changed-in-thought) signal signals next-one signals
            :let [now (believed one)]]
      (testing [name signal next-one]
        (is (> 1.0e-9 (off step state now signal)))
        (is (> 1.0e-9 (off step state (:hypotheses (step state now signal {})) next-one)))))
    (doseq [{:keys [name world begin signals]} @cases signal signals]
      (testing [name signal]
        (is (> 1.0e-9 (off table/step world (:hypotheses (table/step world begin (first signals) {})) signal)))))))

(defn- untold-in
  "How likely something may come in so many `steps` that is not told, by the definition, if
  the agent does what makes that the likeliest. Of a single situation all is told or nothing."
  [{:keys [state signals step] :as one} gamma steps]
  (let [says-so (fn [state belief signal budget]
                  (let [{:keys [untold] :as answer} (step state belief signal budget) untold? (pos? (or untold 0.0))]
                    (update answer :hypotheses (partial mapv (fn [{:keys [place weight] :as h}]
                                                               (if (and place untold?)
                                                                 {:place nil :weight weight :features {} :overlay {} :outcome-dist {:untold {1 1.0}}}
                                                                 (assoc-in h [:outcome-dist :untold] {0 1.0})))))))]
    (- (reduce min (vals (exhaustive {:world state :step says-so :signals signals :price (constantly 0.0) :discount (constantly gamma) :told-counts 0.0 :log-p {:outcome [0.0 0.0] :untold [0.0 1.0]}}
                                     (for [h (believed one)] [(dissoc h :weight) (:weight h)]) steps))))))

(deftest on-a-learned-map-it-is-the-same-as-going-through-all-that-may-come
  (doseq [[name {:keys [signals state step] :as one}] (merge @known-worlds @changed-in-thought) learns? [0.0 1.0]
          :let [belief (believed one)
                opts {:gamma 0.9 :preferences {:outcome [0.0 1.5]} :costs {(first signals) 0.4} :step step
                      :parameter-novelty-weight learns? :transition-novelty-weight 0.0}
                expected (as-defined state belief signals opts 2) untold (untold-in one 0.9 2)]
          by [nil :search]]
    (testing [name learns? (or by "as needed") (count belief) "hypotheses"]
      (let [{:keys [efes complete? left-out] :as result} (plan/rollout state belief signals (merge opts (nothing-cut 2) (when by {:by by})))]
        (is (same-scores? expected result) [expected efes])
        (is (= complete? (zero? untold)) "all was looked at, if all was told")
        (is (<= (- untold 1.0e-9) left-out 1.0) [untold left-out])))))

(deftest on-a-learned-map-it-goes-the-shortest-way-to-what-is-wanted
  (doseq [[name {:keys [signals leads goal starts state at] :as world}] @known-worlds]
    (testing name
      (let [went (fn [[state at] signal] (let [to (leads at signal)] [(frames/observe state signal (walks/pattern to)) to]))
            asked (atom [])
            chosen (fn [state] (let [state (frames/in-thought state)
                                     {:keys [chosen] :as result} (plan/rollout state (frames/place-belief state) signals (merge wanted {:step (wanting state (walks/pattern goal)) :budget {:nodes 40}}))]
                                 (swap! asked conj result)
                                 chosen))
            [_ tours] (reduce (fn [[[_ at :as now] tours] start]
                                (let [now (reduce went now (shortest world at start)) far (count (shortest world start goal))]
                                  (loop [[state at :as now] now n 0]
                                    (if (or (= goal at) (< (+ 3 far) n)) [now (conj tours [n far])]
                                        (recur (went now (chosen state)) (inc n))))))
                              [[state at] []] starts)]
        (is (every? (fn [[n far]] (= n far)) tours) [tours "steps taken, and at least needed"])
        (is (= (:far world) (mapv second tours)))
        (is (<= (reduce max (map :evaluated-steps @asked)) (* (count signals) 41)))
        (is (= #{:settled} (set (map :stopped @asked))) (mapv :situations @asked))
        (is (< 0.0 (reduce max 0.0 (keep :left-along @asked)) 0.2) "though nothing is certain on a learned map")))))

(deftest what-opens-the-way-is-done-first-on-a-learned-map
  ;; From where the signal is given it is 3 steps to the way that it opens, and 1 more to what is
  ;; wanted. So it takes 5 with the signal, and 4 if it is open. If it is closed the agent has done
  ;; that itself, and where it shows at the gate it has not seen it, unless it stands there. Then
  ;; it has to go back first, which is 8. If what follows counts 0.95 that comes with the n-th step to
  ;;   1.6094379124 * (1 - 0.95^(n-1)) / 0.05 + 0.95^(n-1) * 0.2231435513 / 0.05
  ;; Nothing is certain on a learned map, but that is worth less than one step more.
  ;; What shows at a third place is left to the tests above, to save time
  (let [in-steps {4 8.4172756914 5 9.6058498192 6 10.7349952407 8 12.8267371340 9 13.7948381897}]
    (doseq [[[_ seen :as name] {:keys [given there goal signals step] :as one}] @opened-elsewhere :when (not= "at a third place" seen)
            [begin on back? n] [["it is closed" 0 false 5] ["it is open" 1 false 4] ["it is closed, and it stands there" 0 true 8]]]
      (testing [name begin]
        (let [one (cond-> one (= 0 on) (going [given])) one (cond-> one back? (going (way-to one there)))
              asked (fn [{:keys [state]}] (let [state (frames/in-thought state)] (plan/rollout state (frames/place-belief state) signals (merge wanted {:gamma 0.95 :step (step state) :budget {:nodes 32}}))))
              {:keys [efes chosen]} (asked one)
              path (loop [one one path []] (if (or (= goal (:at (:w one))) (< (+ 3 n) (count path))) path (let [{:keys [chosen]} (asked one)] (recur (going one [chosen]) (conj path chosen)))))]
          (is (= [on n] [(:on (:w one)) (count (way-to one goal))]))
          (is (= (= 5 n) (= given chosen)) efes)
          (is (< (in-steps n) (efes chosen) (in-steps (inc n))) efes)
          (is (= [n (if (= 4 n) 0 1)] [(count path) (count (filter #{given} path))]) path))))))

(defn- gone-by
  "All that comes of going by a way for as long as that lasts, [[one focus] ..], if `go` tells what a signal makes of one."
  [go one focus]
  (loop [all [[one focus]]]
    (let [[one {:keys [way] :as focus}] (peek all)]
      (if (empty? way) all
          (let [{:keys [state] :as one} (go one (:signal (first way)))]
            (recur (conj all [one (plan/follow state (frames/place-belief state) focus)])))))))

(deftest on-a-learned-map-one-plan-is-enough-to-get-there
  (doseq [[name {:keys [signals leads goal starts far state at] :as world}] @known-worlds]
    (testing name
      (let [go (fn [{:keys [state at]} signal] (let [to (leads at signal)] {:state (frames/observe state signal (walks/pattern to)) :at to}))
            {:keys [state] :as one} (reduce go {:state state :at at} (shortest world at (first starts)))
            {:keys [focus]} (plan/rollout state (frames/place-belief state) signals (merge wanted {:step (wanting state (walks/pattern goal)) :budget {:nodes 40}}))
            all (gone-by go one focus) [{:keys [at]} {:keys [ended]}] (peek all)]
        (is (= [(first far) goal :goal] [(dec (count all)) at ended])))))
  ;; As above it takes 5 steps if it is closed. Of these the first opens it, and 3 more lead to where it opens
  (doseq [[[name seen] {:keys [world given there goal signals step] :as one}] @opened-elsewhere :when (not= "at a third place" seen)
          :let [{:keys [w] :as one} (going one [given]) state (frames/in-thought (:state one)) go (fn [one signal] (going one [signal]))
                {{:keys [way] :as focus} :focus} (plan/rollout state (frames/place-belief state) signals (merge wanted {:gamma 0.95 :step (step state) :budget {:nodes 32}}))
                how (fn [all] (let [[{:keys [w]} {:keys [ended]}] (peek all)] [(dec (count all)) (:at w) ended])) all (gone-by go one focus)
                [here gate] (map :place [(first way) (last way)]) elsewhere? (= "where it leads on" seen)
                shows (fn [at on] {:look #{(looks/recognize (get-in state [:senses :look]) (@#'elsewhere/sensed world {:at at :on on}))}})]]
    (testing [name seen]
      (is (= [5 goal :goal] (how all)))
      (testing "what tells whether it is open is asked for, to open it and to go there"
        (is (= (if elsewhere?
                 [{:at #{here} :there {gate (shows there 0)}} {:at #{gate} :shows (shows there 1)}]
                 [{:at #{here} :shows (shows (:at w) 0)} {:at #{gate} :shows (shows there 1) :there {here (shows (:at w) 1)}}])
               (map :guard [(first way) (last way)]))))
      ;; For the numbers it is not much less likely that it stayed where it was and that this shows something
      ;; else now, so there it does not know where it is
      (let [found (if (= "rooms" name) :guard :unsure)
            ;; What shows once may not be so. Who knows that senses are never wrong knows at once why the way ends
            ends (fn [n at why f] (is (= [n at :unsure] (f))) (is (= [n at why] (walks/never-wrong f))))]
        (testing "if nothing comes of the signal that opens it that ends where it shows"
          (let [nothing (fn [{:keys [state w] :as one}] (assoc one :state (frames/observe state given (@#'elsewhere/sensed world w))))
                f #(how (gone-by (fn [one signal] (if (= given signal) (nothing one) (go one signal))) one focus))]
            (if elsewhere? (ends 4 there found f) (ends 1 (:at w) :guard f))))
        (testing "if it is closed again on the way that ends where it shows, or where it does not get on"
          (let [f #(when-let [[one focus] (nth all 2 nil)] (how (gone-by go (assoc-in one [:w :on] 0) focus)))]
            (if elsewhere? (ends 2 there found f) (ends 3 there :elsewhere f))))))))

(defn- following
  "What is `there` where the ways lead that a signal has at a node, `j`, by a `share` of each and by how much it counts."
  [{:keys [counts from]} j share to there]
  (* (aget counts j) (reduce + 0.0 (for [way (range (aget from j) (aget from (inc j)))] (* (aget share way) (nth there (aget to way)))))))

(defn- off-by [was is] (reduce max (map #(abs (- %1 %2)) was is)))
(defn- written-to [xs there] (dotimes [i (count there)] (aset xs i (nth there i))))

(defn- by-the-book
  "`plan/sweep` as it is defined."
  [{:keys [nodes signals cost p to lost known seen] :as laid} sweeps enough values left best]
  (let [of-each (fn [f] (mapv (fn [i] (mapv f (range (* i signals) (* (inc i) signals)))) (range nodes))) rows (quot (count best) nodes)]
    (loop [n 0 values' (vec values) left' (vec left) changed ##Inf]
      (if (or (<= changed enough) (= n sweeps))
        (do (written-to values values') (written-to left left') n)
        (let [comes-to (of-each #(+ (aget cost %) (following laid % p to values'))) a (mapv #(reduce min %) comes-to)
              b (assoc (mapv #(reduce max %) (of-each #(min 1.0 (+ (aget lost %) (following laid % known seen left'))))) 1 1.0)]
          (dotimes [i nodes] (aset best (+ i (* nodes (min n (dec rows)))) (.indexOf (comes-to i) (a i))))
          (recur (inc n) a b (max (off-by values' a) (off-by left' b))))))))

(defn- along-by-the-book
  "`plan/sweep-along` as it is defined."
  [{:keys [nodes signals] :as laid} lost known seen {:keys [best rows sweeps enough]} there]
  (loop [n 0 there' (vec there) changed ##Inf]
    (if (or (= n sweeps) (and (<= rows n) (<= changed enough)))
      (do (written-to there there') n)
      (let [now (assoc (vec (for [i (range nodes) :let [j (+ (* i signals) (aget best (+ i (* nodes (min n (dec rows))))))]] (min 1.0 (+ (aget lost j) (following laid j known seen there'))))) 1 1.0)]
        (recur (inc n) now (off-by there' now))))))

(defn- one-of-each-kind "A map with places and one without. The others only take longer where it is not about the way." [] (select-keys @known-worlds ["rooms" "numbers"]))

(def ^:private asked-for-plans
  "What was learned and the worlds with chance by name, as functions that give the plan for a budget."
  (delay (concat (for [[name {:keys [state signals step] :as one}] (merge (one-of-each-kind) @changed-in-thought)]
                   [name #(plan/rollout state (believed one) signals (merge wanted {:step step :budget %}))])
                 (for [{:keys [name world begin signals opts]} @cases] [name #(rollout world begin signals (assoc opts :budget %))]))))

(deftest the-table-is-swept-as-it-is-defined
  (doseq [[name asked] @asked-for-plans steps [nil 4]]
    (testing [name (or steps "for ever")]
      (let [times (atom []) once (fn [of {:keys [cost at-least]}] (swap! times conj (if (and at-least (identical? cost at-least)) :all-may-teach of))) told (fn [] (select-keys (asked (assoc (all-of-it 24) :steps steps)) [:chosen :efes :left-out :left-along :uncounted :stopped :horizon]))
            defined (with-redefs [plan/sweep (fn [& given] (once :sweep (first given)) (apply by-the-book given))
                                  plan/sweep-along (fn [& given] (once :along {}) (apply along-by-the-book given))] (told))]
        (is (= defined (told)))
        (is (= [:sweep :along] (take-last 2 (remove #{:all-may-teach} @times))) (vec @times))
        (is (contains? #{2 4} (count (remove #{:all-may-teach} @times))) "once as it is, and once as good as it could be if that was asked for")
        (is (contains? (if (pos? (:uncounted defined)) #{1} #{0 1}) (count (filter #{:all-may-teach} @times))) "and once for what does not count")))))

(deftest to-look-at-more-and-more-is-the-same-as-to-look-at-all-of-that-at-once
  ;; If it did not see all, it stopped with as many situations or beliefs as were allowed
  (let [each (doall (for [[name asked] @asked-for-plans steps [nil 4]
                          :let [{:keys [stopped situations beliefs] :as result} (asked {:steps steps})]]
                      (testing [name (or steps "for ever")]
                        (is (= result (asked (assoc (all-of-it (if (= :all-seen stopped) 1000 (max situations beliefs))) :steps steps))))
                        stopped)))]
    (is (< 5 (reduce min (vals (select-keys (merge {:all-seen 0 :settled 0} (frequencies each)) [:all-seen :settled])))) (frequencies each))))

(deftest what-may-have-changed-out-of-sight-is-weighed-once-for-a-plan
  ;; That takes long and is the same for all that a plan asks. Who gives a step sees to it, as only that tells what it asks for
  (doseq [[name {:keys [given signals] :as one}] @opened-elsewhere :when (not= "at a third place" (second name))]
    (testing name
      (let [{:keys [state]} (going one [given]) belief (frames/place-belief state) opts (merge wanted {:parameter-novelty-weight 1.0 :info-gain-weight 1.0 :budget {:nodes 8 :steps 3}})
            times (atom 0) in-thought frames/in-thought
            plan (fn [more] (reset! times 0) (with-redefs [frames/in-thought (fn [state] (swap! times inc) (in-thought state))] [(plan/rollout state belief signals (merge opts more)) @times]))
            [by-itself once] (plan {}) [with-a-step never] (plan {:step frames/generative-step})
            follows (fn [to] (reset! times 0) (with-redefs [frames/in-thought (fn [state] (swap! times inc) (in-thought state))] [(:ended (plan/follow state belief {:way [{:to to :shows {}}] :ended :goal})) @times]))]
        (is (= [1 0] [once never]))
        (is (= [[:goal 0] [:elsewhere 1]] [(follows (:place (first belief))) (follows [0 0])]) "or for what comes of it, if the agent may be elsewhere")
        (is (same-scores? (:efes with-a-step) by-itself) "and it comes to the same")
        (is (= (map with-a-step [:chosen :evaluated-steps]) (map by-itself [:chosen :evaluated-steps])))))))

(deftest what-is-done-twice-out-of-sight-counts-as-not-looked-at
  ;; The signal does something at another place, which is known. Given again before anybody saw
  ;; that, both together may do something else, so then all that comes of it is open
  (doseq [[name {:keys [given there signals w] :as one}] @opened-elsewhere :when (= "where it leads on" (second name))
          :let [left (fn [{:keys [state]} steps] (update-vals (:candidate-scores (plan/rollout state (frames/place-belief state) signals (merge wanted {:budget {:steps steps}}))) :left-out))
                once (going one [given]) seen (reduce (fn [one place] (going one (way-to one place))) once [there (:at w)])]]
    (testing name
      (doseq [[what one steps least most] [["nothing was done" one 1 0.0 0.1] ["it may be given twice from here on" one 2 0.81 1.0] ["it was given and nobody saw that" once 1 0.9 1.0] ["it was given and seen" seen 1 0.0 0.1]]]
        (testing what
          (let [left (left one steps)]
            (is (<= least (left given) most) left)
            (is (every? #(< (left %) 0.1) (remove #{given} signals)) left)))))))
