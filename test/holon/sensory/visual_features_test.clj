(ns holon.sensory.visual-features-test
  "The opt-in structure blocks of the visual adapter."
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.sdr :as sdr]
            [holon.sensory :as sensory]
            [holon.sensory.visual :as visual]))

(def ^:private all #{:wavelet :edges :salient})
(def ^:private base {:id :cam :width 32 :height 24 :grid [4 3]})

(defn- look [opts frame]
  (second (sensory/observe (sensory/open (visual/adapter (merge base opts))) frame)))

(defn- frame [f] (vec (for [y (range 24) x (range 32)] (double (f x y)))))
(defn- bits [obs id] (vec (sensory/block-sdr obs id)))
(defn- likeness [a b]
  (let [a (set a) b (set b)]
    (/ (double (count (set/intersection a b))) (max 1 (count (set/union a b))))))

(def ^:private upright (frame (fn [x _] (if (even? (quot x 2)) 0.2 0.8))))
(def ^:private lying (frame (fn [_ y] (if (even? (quot y 2)) 0.2 0.8))))
(def ^:private thing (frame (fn [x y] (if (and (<= 18 x 21) (<= 9 y 12)) 0.9 (if (< y 14) 0.3 0.4)))))

(deftest off-unless-asked-for
  (let [plain (look {} thing) more (look {:features all} thing)]
    (is (= #{:tile-mean :tile-contrast :tile-change} (set (keys (:blocks plain)))))
    (is (nil? (get-in plain [:metadata :salient])))
    (testing "and the other blocks stay as they were"
      (is (= #{:tile-mean :tile-contrast :tile-change :wavelet :edges :salient}
             (set (keys (:blocks more)))))
      (doseq [id (keys (:blocks plain))]
        (is (= (bits plain id) (bits more id)))))))

(deftest tells-structure-inside-a-tile
  (testing "tiles of the same mean and contrast"
    (is (= (bits (look {} upright) :tile-mean) (bits (look {} lying) :tile-mean)))
    (is (= (bits (look {} upright) :tile-contrast) (bits (look {} lying) :tile-contrast))))
  (is (seq (bits (look {:features #{:edges}} upright) :edges)))
  (is (empty? (set/intersection (set (bits (look {:features #{:edges}} upright) :edges))
                                (set (bits (look {:features #{:edges}} lying) :edges))))))

(deftest widths-as-described
  (let [spec (visual/adapter (assoc base :features all :scales 3 :buckets 8))
        described (get-in spec [:describe :blocks])
        obs (second (sensory/observe (sensory/open spec) thing))]
    (is (= described (update-vals (:blocks obs) :width)))
    (is (= (* 3 2 12 8) (:wavelet described)))
    (is (= (* 4 12 8) (:edges described)))
    (is (= (* 3 2 4 12) (:salient described)))))

(deftest nothing-to-see-gives-no-bits
  (let [obs (look {:features all} (frame (constantly 0.6)))]
    (doseq [id all] (is (empty? (bits obs id)) (str id))))
  (testing "faint noise is not blown up"
    (let [obs (look {:features all} (frame (fn [x y] (+ 0.5 (* 0.002 (mod (+ (* 7 x) (* 11 y)) 5))))))]
      (doseq [id all] (is (empty? (bits obs id)) (str id))))))

(deftest dimmer-light-changes-little
  (let [dim (mapv #(+ 0.05 (* 0.6 (double %))) thing)
        [a b] (map #(look {:features all} %) [thing dim])]
    (doseq [id all]
      (is (< (likeness (bits a :tile-mean) (bits b :tile-mean)) (likeness (bits a id) (bits b id)))
          (str id " is more alike than the plain tiles")))))

(deftest salient-points-in-the-metadata
  (let [[best :as found] (get-in (look {:features #{:salient} :max-salient 2} thing) [:metadata :salient])]
    (is (<= 1 (count found) 2))
    (is (and (<= 18 (:x best) 21) (<= 9 (:y best) 12) (:bright? best)))
    (is (= (count found) (count (bits (look {:features #{:salient} :max-salient 2} thing) :salient))))))

(deftest colour-is-opt-in
  ;; red on a green of the same brightness
  (let [[r g] [0.4 (/ (* 0.4 0.299) 0.587)]
        px (vec (mapcat (fn [v] (if (= 0.9 v) [r 0.0 0.0] [0.0 g 0.0])) thing))
        obs (look {:channels 3 :colour :rgb :features all} px)]
    (is (empty? (bits obs :wavelet)))
    (is (seq (bits obs :wavelet-red)))
    (is (empty? (bits obs :wavelet-blue)) "neither is blue")
    (is (seq (bits obs :edges)))
    (testing "without it, channels mean nothing in particular"
      (is (not-any? #{:wavelet-red :wavelet-blue}
                    (keys (:blocks (look {:channels 3 :features all} px)))))))
  (testing "luminance is weighted as the eye does"
    (let [green (vec (mapcat (fn [_] [0.0 1.0 0.0]) (range (* 32 24))))
          mean #(double (get-in (look (merge {:channels 3} %) green) [:scalars :mean]))]
      (is (< (Math/abs (- 0.587 (mean {:colour :rgb}))) 1e-9))
      (is (< (Math/abs (- (/ 1.0 3.0) (mean {}))) 1e-9))))
  (is (thrown? Exception (visual/adapter (assoc base :channels 1 :colour :rgb))))
  (is (thrown? Exception (visual/adapter (assoc base :channels 3 :colour :rgb :luminance-channels [0])))))

(deftest options-are-checked
  (doseq [bad [{:features #{:nonsense}} {:features :edges} {:features #{:wavelet} :scales 0}
               {:features #{:wavelet} :scales 9} {:features #{:salient} :max-salient 0}
               {:features #{:edges} :width 2 :height 2 :grid [1 1]} {:colour :hsv}]]
    (is (thrown? Exception (visual/adapter (merge base bad))) (str bad)))
  (is (some? (visual/adapter {:width 4 :height 4 :grid [2 2] :features all}))
      "scales default to what fits"))

(deftest repeatable-and-any-kind-of-input
  (let [opts {:features all}
        obs (look opts thing)]
    (doseq [id all]
      (is (= (bits obs id) (bits (look opts (double-array thing)) id)))
      (is (sdr/sdr? (sensory/block-sdr obs id))))))

(deftest decodes-back-to-grids
  (let [spec (visual/adapter (assoc base :features all :scales 2))
        [inst obs] (sensory/observe (sensory/open spec) upright)
        {:keys [edges wavelet]} (sensory/decode inst obs)]
    (is (= [4 12] [(count edges) (count (first edges))]))
    (is (= [2 12 12] [(count wavelet) (count (:bright (first wavelet))) (count (:dark (first wavelet)))]))
    (is (every? pos? (first edges)))
    (is (every? zero? (nth edges 2)))))
