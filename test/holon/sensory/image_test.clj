(ns holon.sensory.image-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.sensory.image :as image]))

(def ^:private h 24)
(def ^:private w 32)

(defn- plane [f]
  (double-array (for [y (range h) x (range w)] (double (f x y)))))

(defn- near? [a b] (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- square [cx cy r inside outside]
  (fn [x y] (if (and (<= (Math/abs (- x cx)) r) (<= (Math/abs (- y cy)) r)) inside outside)))

(defn- strongest [f]
  (first (image/salient (image/wavelet-bands (plane f) h w 3) h w 3 4)))

(deftest bands-and-rest-add-up-to-the-picture
  (let [src (plane (fn [x y] (/ (double (mod (+ (* 7 x) (* 5 y) (* x y)) 23)) 22.0)))
        bands (image/wavelet-bands src h w 3)
        rest-plane (reduce (fn [p step] (image/smooth p h w step)) src [1 2 4])
        n (* h w)]
    (is (= (* 3 n) (alength bands)))
    (is (every? (fn [i] (near? (aget src i)
                               (reduce + (aget rest-plane i)
                                       (map #(aget bands (+ (* % n) i)) (range 3)))))
                (range n)))))

(deftest a-level-picture-has-no-detail
  (let [bands (image/wavelet-bands (plane (constantly 0.7)) h w 3)]
    (is (every? #(near? 0.0 %) bands))
    (is (empty? (image/salient bands h w 3 4)))))

(deftest detail-moves-with-the-picture
  ;; a decimated transform fails this for odd shifts
  (let [bands (fn [cx] (image/wavelet-bands (plane (square cx 12 1 1.0 0.0)) h w 2))
        a (bands 15) b (bands 16) n (* h w)]
    (is (every? (fn [[s y x]] (near? (aget a (+ (* s n) (* y w) x))
                                     (aget b (+ (* s n) (* y w) x 1))))
                (for [s (range 2) y (range 4 20) x (range 8 24)] [s y x])))))

(deftest salient-points-find-things
  (let [bright (strongest (square 20 9 1 0.9 0.3))
        dark (strongest (square 7 15 1 0.1 0.6))]
    (is (= [20 9 true] ((juxt :x :y :bright?) bright)))
    (is (= [7 15 false] ((juxt :x :y :bright?) dark))))
  (testing "a bigger soft spot is strongest at a coarser scale"
    (let [spot (fn [r] (fn [x y] (Math/exp (- (/ (+ (* (- x 16) (- x 16)) (* (- y 12) (- y 12)))
                                                 (* 2.0 r r))))))]
      (is (= [0 1 2] (map #(:scale (strongest (spot %))) [0.5 1.5 3.0])))))
  (testing "strongest first, apart from each other, no more than asked for"
    (let [src (plane (fn [x y] (cond (= [x y] [6 6]) 1.0 (= [x y] [25 6]) 0.6 (= [x y] [6 18]) 0.8 :else 0.0)))
          found (image/salient (image/wavelet-bands src h w 3) h w 3 3)]
      (is (= [[6 6] [6 18] [25 6]] (map (juxt :x :y) found)))
      (is (apply > (map :strength found)))
      (is (= 2 (count (image/salient (image/wavelet-bands src h w 3) h w 3 2)))))))

(defn- edge-totals [px channels]
  (let [e (image/edge-planes px h w channels) n (* h w)]
    (mapv (fn [o] (reduce + (map #(aget e (+ (* o n) %)) (range n)))) (range 4))))

(deftest edges-know-their-direction
  (let [totals #(edge-totals (plane %) 1)
        winner #(first (apply max-key second (map-indexed vector %)))]
    (is (= 0 (winner (totals (fn [x _] (if (< x 16) 0.0 1.0))))))
    (is (= 2 (winner (totals (fn [_ y] (if (< y 12) 0.0 1.0))))))
    (is (= 1 (winner (totals (fn [x y] (if (< (+ x y) 28) 0.0 1.0))))))
    (is (= 3 (winner (totals (fn [x y] (if (< (- x y) 4) 0.0 1.0)))))))
  (testing "a full step reads as its height"
    (let [e (image/edge-planes (plane (fn [x _] (if (< x 16) 0.0 1.0))) h w 1)]
      (is (near? 1.0 (aget e (+ (* 12 w) 16)))))))

(deftest edges-where-only-the-colour-changes
  (let [[r g] [0.4 (/ (* 0.4 0.299) 0.587)]
        px (double-array (mapcat (fn [i] (if (< (mod i w) 16) [r 0.0 0.0] [0.0 g 0.0])) (range (* h w))))]
    (is (every? #(near? (* 0.299 r) %) (image/luma px)) "same brightness everywhere")
    (is (every? #(near? 0.0 %) (edge-totals (image/luma px) 1)))
    (is (< 1.0 (first (edge-totals px 3))))))

(deftest chroma-of-grey-is-nothing
  (let [px (double-array (mapcat (fn [i] (repeat 3 (/ i (double (* h w))))) (range (* h w))))]
    (is (every? #(near? 0.0 %) (image/chroma px 0)))
    (is (every? #(near? 0.0 %) (image/chroma px 1))))
  (is (near? 0.5 (aget (image/chroma (double-array [0.0 0.0 1.0]) 0) 0)) "blue")
  (is (near? 0.5 (aget (image/chroma (double-array [1.0 0.0 0.0]) 1) 0)) "red"))
