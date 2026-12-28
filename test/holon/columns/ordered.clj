(ns holon.columns.ordered
  "Worlds for tests in which the order of signals matters, or some can not be undone, each
  kind once as places and once as algebra. A walk is to tell their rules, so none are told
  here, but what holds in a world can be gone through (`holding`)."
  (:require [holon.columns.algebra-test :as algebra-test]
            [holon.columns.frame-rules :as rules]))

(defn- cells [& sizes] (set (reduce (fn [all size] (for [at all x (range size)] (conj at x))) [[]] sizes)))
(defn- within "What leads out of these places changes nothing." [places go] (fn [at signal] (let [to (go at signal)] (if (places to) to at))))
(defn- about-x "The faces of a cube as they lie, [up north east south west down], once it is turned by a quarter." [[u n e s w d]] [n d e u w s])
(defn- about-z [[u n e s w d]] [u e s w n d])

(def worlds
  {"heading and ahead"
   {:places {:from [[0 0] 0] :signals [:on :back :turn]
             :leads (fn [[at facing] signal] (if (= :turn signal) [at (mod (inc facing) 4)] [((within (cells 3 3) (fn [at signal] (mapv (if (= :on signal) + -) at ([[1 0] [0 1] [-1 0] [0 -1]] facing)))) at signal) facing]))}
    :algebra {:from [0 1] :signals [:more :less :negate] :leads (fn [[n sign] signal] (if (= :negate signal) [n (- sign)] [((within (set (range 9)) (fn [n signal] ((if (= :more signal) + -) n sign))) n signal) sign]))}}
   "closed in two directions"
   {:places {:from [0 0] :signals [:a :b :c :d] :leads (fn [at signal] (mapv mod (mapv + at ({:a [1 0] :b [-1 0] :c [0 1] :d [0 -1]} signal)) [4 3]))}
    :algebra {:from [0 0] :signals [:times-x :times-y] :leads (fn [[m n] signal] (if (= :times-x signal) [(mod (inc m) 5) n] [m (mod (inc n) 4)]))}}
   "turning"
   {:places {:from [:u :n :e :s :w :d] :signals [:over :round] :leads (fn [at signal] ((if (= :over signal) about-x about-z) at))}
    :algebra {:from [:p :q :r :s] :signals [:shift :first-two] :leads (fn [[a b c d] signal] (if (= :shift signal) [b c d a] [b a c d]))}}
   "one that clears all"
   {:places {:from [0 0] :signals [:east :north :home] :leads (fn [at signal] (if (= :home signal) [0 0] ((within (cells 5 5) (fn [at signal] (mapv + at (if (= :east signal) [1 0] [0 1])))) at signal)))}
    :algebra {:from [] :signals [:a :b :clear] :leads (fn [word signal] (cond (= :clear signal) [] (= 4 (count word)) word :else (conj word signal)))}}
   "ways that part"
   ;; there and back leads back, but not back and there
   {:places {:from [] :signals [:left :right :up] :leads (fn [at signal] (if (= :up signal) (if (seq at) (pop at) at) (if (< (count at) 4) (conj at signal) at)))}
    :algebra {:from 1 :signals [:double :double-and-one :halve] :leads (fn [n signal] (if (= :halve signal) (max 1 (quot n 2)) (let [to (+ (* 2 n) (if (= :double signal) 0 1))] (if (< to 32) to n))))}}
   "rewriting"
   ;; two floors one above the other, and on the upper one all lies the other way round
   {:places {:from [0 0 0] :signals [:on :back :over :mirror]
             :leads (fn [[x side floor] signal] (case signal :mirror [x (- 1 side) floor] :over [x side (- 1 floor)] [((within (set (range 6)) (fn [x signal] ((if (= (= :on signal) (= 0 floor)) + -) x 1))) x signal) side floor]))}
    :algebra {:from ['[* a [+ b c]] 0] :signals [:swap :inside :expand :collect :rename] :leads (fn [[statement names] signal] (if (= :rename signal) [statement (mod (inc names) 3)] [(@#'algebra-test/rewritten statement signal) names]))}}})

(def by-look
  "One world of each kind in which one signal leads as its place `:shows`: as an arrow on the floor points, or to the other one of two
  numbers that make up a pair. Many places show the same, but no two that are next to each other."
  {:places (let [colours ["01320" "23102" "10231" "32013" "02132"] go (within (cells 5 5) (fn [at signal] (mapv + at ({:east [1 0] :west [-1 0] :north [0 1] :south [0 -1]} signal)))) arrow (fn [[_ y]] (if (even? y) :east :north))]
             {:from [0 0] :signals [:east :west :north :south :follow] :shows (fn [[x y :as at]] [(arrow at) (get-in colours [y x])]) :leads (fn [at signal] (go at (if (= :follow signal) (arrow at) signal)))})
   :algebra (let [colours [0 2 1 1 0 2 2 0 1 0 1 2 0 0 2 1 2 1 1 0 2 0 1 2]]
              {:from 0 :signals [:more :less :other-one] :shows (fn [n] [(if (even? n) :even :odd) (colours n)])
               :leads (fn [n signal] (let [to (case signal :more (inc n) :less (dec n) :other-one ((if (even? n) inc dec) n))] (if (contains? colours to) to n)))})})

(def each "All of them, [[what world] ..]." (for [[what kinds] (sort-by key worlds) [kind world] (sort-by key kinds)] [(str what ", " (name kind)) world]))

(defn places "All places of a world, the first one first." [{:keys [from signals leads]}]
  (loop [all [from] seen #{from} [at & more] [from]] (if (nil? at) all (let [on (vec (remove seen (distinct (map (partial leads at) signals))))] (recur (into all on) (into seen on) (into (vec more) on))))))

(defn explored
  "A walk on which each signal is given once at each place, [[signal place] ..], each time the nearest one that was not tried yet.
  Some may be left out, #{[place signal]}."
  [{:keys [from signals leads]} & [but]]
  (loop [walk [[nil from]] came {}]
    (let [at (peek (peek walk)) new (fn [at] (first (remove #(or (get-in came [at %]) (contains? but [at %])) signals)))
          way (loop [[[at way] & more] [[at []]] seen #{at}]
                (cond (nil? way) nil (new at) (conj way (new at))
                      :else (let [on (for [[signal to] (sort-by (comp str key) (came at)) :when (not (seen to))] [to (conj way signal)])] (recur (into (vec more) on) (into seen (map first) on)))))]
      (if (nil? way) walk
          (let [steps (reductions (fn [[_ at] signal] [signal (leads at signal)]) [nil at] way)]
            (recur (into walk (rest steps)) (reduce (fn [came [[_ at] [signal to]]] (assoc-in came [at signal] to)) came (partition 2 1 steps))))))))

(defn gone "Where a way leads if each signal of it leads somewhere, else nil." [{:keys [leads]} from way]
  (reduce (fn [at signal] (let [to (leads at signal)] (if (= to at) (reduced nil) to))) from way))

(defn alike "From how many places of a world two words lead to the same one, and from how many not, [same other]." [world u v]
  (let [both (filter (partial every? some?) (map (fn [at] (map (partial gone world at) [u v])) (places world))) same (count (filter (partial apply =) both))] [same (- (count both) same)]))

(defn- words "All words of these signals up to a length." [signals most] (mapcat identity (take (inc (long most)) (iterate (fn [some] (for [w some s signals] (conj w s))) [[]]))))

(defn holding
  "Which two words lead to the same place from all of a world from where they lead anywhere, if these are so many or more,
  [[u v] ..], the simpler one last. That is all of up to as many signals together as can be gone through."
  [{:keys [signals] :as world} from-many]
  (let [n (count signals) most (last (take-while (fn [k] (<= (* (inc k) (Math/pow n k)) 6000.0)) (range 1 9))) ends (into {} (for [word (words signals most)] [word (mapv #(gone world % word) (places world))]))]
    (for [[u by-u] ends [v by-v] ends :when (and (<= (+ (count u) (count v)) most) (neg? (rules/simpler v u)))
          :let [both (filter (partial every? some?) (map vector by-u by-v))] :when (and (<= from-many (count both)) (every? (partial apply =) both))] [u v])))
