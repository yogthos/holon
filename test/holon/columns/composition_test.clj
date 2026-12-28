(ns holon.columns.composition-test
  "What some frames that may lie at the same places make of what these show, told without
  going through all sets of them. It is compared with the sum that does (`all-sets`), for
  frames that lie anyhow, and what is left out has to be told."
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.all-sets :as all-sets]
            [holon.columns.composition :as composition]
            [holon.rng :as rng]))

(defn- pick [r xs] (nth xs (rng/next-int! r (count xs))))
(defn- some-frames
  "Up to so many frames that may lie at some of six places, no matter how, `often` telling how likely
  one has a place. Each says the same of a place as is shown there, or otherwise. The last of the places shows nothing yet."
  [seed most & [often]]
  (let [r (rng/make-rng seed)]
    (vec (for [_ (range (inc (rng/next-int! r most)))]
           (let [says (into {} (for [at (range 6) :when (< (rng/next-double! r) (or often 0.6))] [at (pick r [:shown :shown :this :that])]))]
             {:prior (pick r [0.0003 0.004 0.03 0.4]) :says says :more (into {} (for [[at look] says :when (< at 5)] [at (if (= look :shown) (pick r [3.0 20.0 95.0]) (pick r [0.001 0.05 0.3]))]))})))))

(defn- within? "Whether what is told is no more than it is, and less by no more than is told." [exact [nats left-out]] (<= -1.0e-9 (- exact nats) (+ left-out 1.0e-9)))

(deftest what-all-sets-make-of-it-is-told
  (doseq [[budget left-out] [[{:rounding 1.0e-6 :most 100000} 1.0e-6] [{:rounding 0.02 :most 100000} 0.02] [{:rounding 1.0e-6 :most 20} ##Inf] [{:rounding 1.0e-6 :most 0} ##Inf]]]
    (testing budget
      (let [all (for [seed (range 60)] (let [these (some-frames seed 4)] [(all-sets/explained these) (composition/explained these budget)]))]
        (is (every? (fn [[exact told]] (within? exact told)) all) "it is never too much, and what may be left out is told")
        (is (every? (fn [[_ [_ out]]] (<= 0.0 out left-out)) all) "that is no more than was asked for if it was looked as often as it takes")))))

(deftest what-is-not-gone-through-lies-between-two-bounds
  ;; some lie there for sure and others may, each denies what is shown at some places, and some are nearly sure
  (doseq [seed (range 300)]
    (let [r (rng/make-rng seed) lies (fn [] {:prior (pick r [0.0014 0.0139 0.3 50.0]) :more (into {} (for [at (range 3) :when (< (rng/next-double! r) 0.8)] [at (pick r [20.0 20.0 0.0016 0.0033])]))})
          told (reduce (fn [told _] (@#'composition/with told (lies) (pick r composition/shares))) {} (range (rng/next-int! r 3))) others (vec (repeatedly (+ 2 (rng/next-int! r 2)) lies)) among (frequencies (mapcat (comp keys :more) others))
          exact (Math/log (all-sets/total others told)) {:keys [lo hi] :as all} (@#'composition/between 0.0 told (map #(@#'composition/weighed told among %) others)) closer (@#'composition/tighter all)]
      (is (<= lo (+ exact 1.0e-9)) seed) (is (<= exact (+ (:hi closer) 1.0e-9)) seed) (is (= lo (:lo closer))) (is (<= (:hi closer) hi)))))

(deftest places-one-after-the-other-or-all-at-once
  (doseq [seed (range 40) :let [these (some-frames seed 4) budget {:rounding 1.0e-7 :most 100000} saved (fn [these now] (first (composition/saved these now budget))) but (fn [now] (map (fn [one] (update one :more #(apply dissoc % now))) these))]]
    (is (< (abs (- (all-sets/saved these [3 4]) (saved these [3 4]))) 1.0e-6))
    (is (< (abs (- (saved these [2 3 4]) (+ (saved these [4]) (saved (but [4]) [2 3])))) 1.0e-6) "it is the same in the end")
    (is (= (saved these [3 4]) (saved (conj these {:prior 0.1 :more {:elsewhere 90.0}}) [3 4])) "what lies elsewhere makes no difference")
    (is (= [0.0 0.0] (composition/saved these [:nowhere]) (composition/saved [] [1])))))

(deftest what-is-left-out-is-told
  ;; twenty that lie on one another anyhow, and each explains what the places show. No one can go through all sets of them
  (let [these (vec (for [x (range 5) y (range 4)] {:prior 0.02 :more (into {} (for [a [0 1] b [0 1]] [[(+ x a) (+ y b)] 40.0]))}))
        told (mapv #(composition/explained these {:rounding 0.001 :most %}) [0 100 500 3000])]
    (is (apply <= (map first told))) (is (apply >= (map second told)) "the closer it is looked the less is left out")
    (doseq [[nats out] told] (is (<= nats (first (peek told)) (+ nats out)) "and it was not less than that"))
    (is (< 0.001 (second (peek told))))
    ;; five tiles cover all but a few of the thirty places
    (is (< (* 6 (Math/log (* 0.02 (Math/pow 36.0 4)))) (first (first told))) "without looking any closer it is as good as the best that do not touch")))

(deftest it-goes-for-any-number-of-places
  (let [more (zipmap (range 2000) (repeat 60.0)) [nats out] (composition/explained [{:prior 0.01 :more more}]) [both] (composition/explained [{:prior 0.01 :more more} {:prior 0.01 :more more}])]
    (is (< (+ (* 2000 (Math/log 59.0)) (Math/log 0.0025)) nats (+ (* 2000 (Math/log 60.0)) (Math/log 0.01)))) (is (= 0.0 out))
    (is (< nats both (+ nats 0.8)) "a second one that tells the same saves no more than that there are two to tell it")
    (is (every? #(< 0.0 % ##Inf) (composition/alone {:prior 0.01 :more more})))))

(deftest only-what-says-otherwise-excludes
  (doseq [these (cons [{:prior 0.03 :says {0 :shown 1 :shown 5 :this} :more {0 20.0 1 20.0}} {:prior 0.03 :says {0 :shown 1 :shown} :more {0 20.0 1 20.0}} ; both tell the same, and
                       {:prior 0.4 :says {2 :shown 3 :shown 5 :that} :more {2 95.0 3 95.0}}] ; one that lies beside them denies the first
                      (for [often [0.25 0.6] seed (range 60)] (some-frames seed 4 often)))
          :let [told (composition/likelihoods these {:rounding 1.0e-4 :most 100000}) sets (all-sets/sets (range (count these))) weight (fn [those] (all-sets/weight (map these those))) all (reduce + (map weight sets))]
          i (range (count these)) :let [one (these i) denies (set (filter (fn [j] (some (fn [[at look]] (not= look (get-in these [j :says at] look))) (:says one))) (range (count these)))) odds (all-sets/weight [one])
                                        with (fn [those] (cond (not-any? denies those) (* (/ odds (+ 1.0 odds)) (weight those)) (some #{i} those) (weight those) :else 0.0)) [likely left-out] (told i)]]
    (is (< (abs (- likely (/ (reduce + (map with sets)) all))) (+ left-out 1.0e-9)))
    (is (<= 0.0 likely 1.0)) (is (< left-out 1.0e-3))
    (when (empty? denies) (is (< (abs (- likely (/ odds (+ 1.0 odds)))) 1.0e-9) "as likely as if there were no others"))))

(deftest what-a-place-shows-next-is-told-by-all-that-may-lie-there
  (doseq [often [0.3 0.7] seed (range 60) :let [these (some-frames seed 4 often) told (composition/tells these 3 {:rounding 1.0e-7 :most 100000}) has? #(contains? (:more %) 3)
                                               ;; by the sum over all sets, if the place showed what only this one tells of it
                                               by (fn [m] (Math/exp (all-sets/saved (map-indexed (fn [i one] (cond-> one (has? one) (assoc-in [:more 3] (m i)))) these) [3])))]]
    (is (= (count these) (count told)))
    (doseq [[i one so-much] (map vector (range) these told)]
      (is (if (has? one) (< (abs (- so-much (- (by #(if (= i %) 1.0 0.0)) (by (constantly 0.0))))) 1.0e-6) (= 0.0 so-much)) [often seed i]))
    (is (<= 0.0 (reduce + told) 1.0)))
  (testing "two that have only this place in common are each as likely as if alone, and none of them takes from the other"
    (let [one (fn [at] {:prior 0.05 :more {at 20.0 :next 1.0}}) [a b] (composition/tells [(one :left) (one :right)] :next) [alone] (composition/tells [(one :left)] :next) [odds share] (composition/alone {:prior 0.05 :more {:left 20.0}}) p (* share (/ odds (inc odds)))]
      (is (< (abs (- alone p)) 1.0e-6)) (is (= a b)) (is (< (* 1.2 p) (+ a b) (* 2.0 p))))))
