(ns holon.sensory.image
  "Structure in a picture: detail at several scales, edges with a direction,
  and the points that stand out most.

  A plane is a row-major double-array of h x w values, best in [0,1].

  Detail comes from an undecimated wavelet transform (the starlet: a B3 spline
  smoothed again with holes, each band the difference between one smoothing and
  the next). It answers to things of about the size of its scale, bright ones
  with positive and dark ones with negative values, much like the Mexican hat.
  Unlike Haar it keeps every position, so a thing that moves by one pixel gives
  the same values one pixel further. Being even, it peaks inside things and
  beside edges, never on them. Edges are left to a gradient.

  `luma` and the color tensor in `edge-planes` are from splat-painter."
  (:require [jolt.native :refer [native defnative]]))

(set! *unchecked-math* true)

(def noise-floor
  "Wavelet values below this are not worth looking at."
  0.02)

(defn luma
  "Brightness (BT.601) of interleaved RGB values."
  ^doubles [^doubles px]
  (native [^doubles px]
    (let [n (quot (alength px) 3) out (double-array n)]
      (dotimes [i n]
        (let [b (* 3 i)]
          (aset out i (+ (* 0.299 (aget px b)) (* 0.587 (aget px (+ b 1))) (* 0.114 (aget px (+ b 2)))))))
      out)))

(defn chroma
  "Color without brightness, in [-0.5,0.5]: how blue (`which` 0) or how red
  (`which` 1) interleaved RGB values are."
  ^doubles [^doubles px ^long which]
  (native [^doubles px ^long which]
    (let [n (quot (alength px) 3) out (double-array n)
          channel (if (= which 0) 2 0)
          span (if (= which 0) 1.772 1.402)]
      (dotimes [i n]
        (let [b (* 3 i)
              y (+ (* 0.299 (aget px b)) (* 0.587 (aget px (+ b 1))) (* 0.114 (aget px (+ b 2))))]
          (aset out i (/ (- (aget px (+ b channel)) y) span))))
      out)))

;; Index `i` folded back into [0,n) at the borders.
(defnative mirrored
  [i n]
  (if (= n 1)
    0
    (let [period (* 2 (- n 1)) j (mod i period)]
      (if (< j n) j (- period j)))))

(defn smooth
  "`src` smoothed by a B3 spline with taps `step` pixels apart."
  ^doubles [^doubles src ^long h ^long w ^long step]
  (native [^doubles src ^long h ^long w ^long step]
    (let [across (double-array (* h w)) out (double-array (* h w))]
      (dotimes [y h]
        (let [row (* y w)]
          (dotimes [x w]
            (aset across (+ row x)
                  (/ (+ (aget src (+ row (mirrored (- x (* 2 step)) w)))
                        (* 4.0 (aget src (+ row (mirrored (- x step) w))))
                        (* 6.0 (aget src (+ row x)))
                        (* 4.0 (aget src (+ row (mirrored (+ x step) w))))
                        (aget src (+ row (mirrored (+ x (* 2 step)) w))))
                     16.0)))))
      (dotimes [y h]
        (let [a (* w (mirrored (- y (* 2 step)) h)) b (* w (mirrored (- y step) h))
              c (* w (mirrored (+ y step) h)) d (* w (mirrored (+ y (* 2 step)) h))
              row (* y w)]
          (dotimes [x w]
            (aset out (+ row x)
                  (/ (+ (aget across (+ a x)) (* 4.0 (aget across (+ b x)))
                        (* 6.0 (aget across (+ row x)))
                        (* 4.0 (aget across (+ c x))) (aget across (+ d x)))
                     16.0)))))
      out)))

(defn max-scales
  "How many scales fit a picture: at the coarsest, the taps must stay within
  one reflection."
  ^long [^long h ^long w]
  (loop [s 0]
    (if (< (bit-shift-left 2 s) (min h w)) (recur (inc s)) s)))

(defn wavelet-bands
  "Detail of `plane` at `scales` scales, finest first, one h x w band after the
  other in one array."
  ^doubles [plane h w scales]
  (let [n (* (long h) (long w)) scales (long scales) out (double-array (* scales n))]
    (loop [s 0 ^doubles rough plane]
      (if (= s scales)
        out
        (let [^doubles smoother (smooth rough h w (bit-shift-left 1 s)) from (* s n)]
          (native [^doubles out ^doubles rough ^doubles smoother ^long from ^long n]
            (dotimes [i n] (aset out (+ from i) (- (aget rough i) (aget smoother i)))))
          (recur (inc s) smoother))))))

;; Is |band| at x, y no less than at its neighbours?
(defnative peak?
  [bands from h w y x]
  (let [v (aget bands (+ from (* y w) x)) v (if (< v 0.0) (- v) v)]
    (loop [k 0]
      (if (= k 9)
        true
        (let [yy (+ y (- (quot k 3) 1)) xx (+ x (- (rem k 3) 1))]
          (if (or (< yy 0) (< xx 0) (>= yy h) (>= xx w))
            (recur (+ k 1))
            (let [u (aget bands (+ from (* yy w) xx)) u (if (< u 0.0) (- u) u)]
              (if (> u v) false (recur (+ k 1))))))))))

;; Is a peak at x, y of scale `s` clear of the first `k` ones found?
(defnative apart?
  [found k n w s y x]
  (loop [j 0]
    (if (= j k)
      true
      (let [p (aget found j) ps (quot p n) i (rem p n)
            dy (- y (quot i w)) dy (if (< dy 0) (- dy) dy)
            dx (- x (rem i w)) dx (if (< dx 0) (- dx) dx)
            reach (bit-shift-left 2 (if (> s ps) s ps))]
        (if (and (<= dy reach) (<= dx reach)) false (recur (+ j 1)))))))

;; Is position `p` a maximum, clear of the first `k` found?
(defnative stands-out?
  [bands found k h w p]
  (let [n (* h w) s (quot p n) i (rem p n) y (quot i w) x (rem i w)]
    (and (apart? found k n w s y x) (peak? bands (* s n) h w y x))))

;; Position of the strongest maximum above `least` that is clear of the first
;; `k` found, or -1.
(defnative next-peak
  [bands found k h w least]
  (loop [p 0 best -1 top least]
    (if (= p (alength bands))
      best
      (let [v (aget bands p) v (if (< v 0.0) (- v) v)]
        (if (and (> v top) (stands-out? bands found k h w p))
          (recur (+ p 1) p v)
          (recur (+ p 1) best top))))))

(defn- strongest-peaks
  "Positions in `bands` of up to `limit` maxima, strongest first, then -1."
  ^longs [^doubles bands ^long h ^long w ^long limit]
  (let [least (double noise-floor)]
    (native [^doubles bands ^long h ^long w ^long limit ^double least]
      (let [found (long-array limit)]
        (dotimes [k limit] (aset found k -1))
        (loop [k 0]
          (when (< k limit)
            (let [best (next-peak bands found k h w least)]
              (when (<= 0 best)
                (aset found k best)
                (recur (+ k 1))))))
        found))))

(defn salient
  "The up to `limit` points of `bands` that stand out most, strongest first:
  maxima of the detail over all scales. Of maxima close together only the
  strongest counts. The scale of a soft spot tells its size, but a big thing
  with sharp corners stands out by those, at a fine scale."
  [^doubles bands h w limit]
  (let [n (* (long h) (long w))]
    (mapv (fn [p]
            (let [p (long p) i (rem p n) v (aget bands p)]
              {:x (rem i (long w)) :y (quot i (long w)) :scale (quot p n)
               :strength (Math/abs v) :bright? (pos? v)}))
          (take-while #(<= 0 (long %)) (strongest-peaks bands h w limit)))))

(defn edge-planes
  "Strength of edges in four directions, one h x w plane after the other. The
  directions are of the gradient: across an upright edge (0), then turning by
  45 degrees from right to down. A strength between two directions is shared.

  `px` has `channels` interleaved values per pixel. Their Sobel gradients are
  joined in one tensor (Di Zenzo), so an edge between two colors of the same
  brightness counts too. A step from 0 to 1 in one channel has strength 1."
  ^doubles [^doubles px ^long h ^long w ^long channels]
  (native [^doubles px ^long h ^long w ^long channels]
    (let [n (* h w) out (double-array (* 4 n)) quarter (/ 3.141592653589793 4.0)]
      (dotimes [y h]
        (let [above (* w (mirrored (- y 1) h)) here (* w y) below (* w (mirrored (+ y 1) h))]
          (dotimes [x w]
            (let [left (mirrored (- x 1) w) right (mirrored (+ x 1) w)
                  total (double-array 3)]
              (dotimes [c channels]
                (let [nw (aget px (+ (* channels (+ above left)) c)) no (aget px (+ (* channels (+ above x)) c))
                      ne (aget px (+ (* channels (+ above right)) c)) we (aget px (+ (* channels (+ here left)) c))
                      ea (aget px (+ (* channels (+ here right)) c)) sw (aget px (+ (* channels (+ below left)) c))
                      so (aget px (+ (* channels (+ below x)) c)) se (aget px (+ (* channels (+ below right)) c))
                      gx (/ (- (+ ne (* 2.0 ea) se) (+ nw (* 2.0 we) sw)) 4.0)
                      gy (/ (- (+ sw (* 2.0 so) se) (+ nw (* 2.0 no) ne)) 4.0)]
                  (aset total 0 (+ (aget total 0) (* gx gx)))
                  (aset total 1 (+ (aget total 1) (* gy gy)))
                  (aset total 2 (+ (aget total 2) (* gx gy)))))
              (let [xx (aget total 0) yy (aget total 1)
                    strength (Math/sqrt (+ xx yy))
                    turn (/ (* 0.5 (Math/atan2 (* 2.0 (aget total 2)) (- xx yy))) quarter)
                    turn (if (< turn 0.0) (+ turn 4.0) turn)
                    whole (long (Math/floor turn))
                    part (- turn (double whole))
                    i (+ here x)
                    a (+ (* n (rem whole 4)) i) b (+ (* n (rem (+ whole 1) 4)) i)]
                (aset out a (+ (aget out a) (* strength (- 1.0 part))))
                (aset out b (+ (aget out b) (* strength part))))))))
      out)))

(defn mean-size
  "Mean absolute value of the `n` values from `from` on."
  ^double [^doubles xs ^long from ^long n]
  (native [^doubles xs ^long from ^long n]
    (loop [i 0 s 0.0]
      (if (= i n)
        (/ s (double n))
        (let [v (aget xs (+ from i))] (recur (+ i 1) (+ s (if (< v 0.0) (- v) v))))))))

(defn tile-peaks
  "For each tile of a cols x rows grid the highest value, times `sign`, of the
  plane that starts at `from`, but at least 0. The peak and not the mean, since
  a thing smaller than its tile would drown in the mean."
  ^doubles [^doubles xs ^long from ^long h ^long w ^long cols ^long rows ^double sign]
  (native [^doubles xs ^long from ^long h ^long w ^long cols ^long rows ^double sign]
    (let [out (double-array (* cols rows))]
      (dotimes [ty rows]
        (dotimes [tx cols]
          (let [y0 (quot (* ty h) rows) y1 (quot (* (+ ty 1) h) rows)
                x0 (quot (* tx w) cols) x1 (quot (* (+ tx 1) w) cols)]
            (aset out (+ (* ty cols) tx)
                  (loop [y y0 x x0 top 0.0]
                    (if (= y y1)
                      top
                      (if (= x x1)
                        (recur (+ y 1) x0 top)
                        (let [v (* sign (aget xs (+ from (* y w) x)))]
                          (recur y (+ x 1) (if (> v top) v top))))))))))
      out)))

(defn tile-means
  "Mean value for each tile of a cols x rows grid, of the plane that starts at
  `from`."
  ^doubles [^doubles xs ^long from ^long h ^long w ^long cols ^long rows]
  (native [^doubles xs ^long from ^long h ^long w ^long cols ^long rows]
    (let [out (double-array (* cols rows))]
      (dotimes [ty rows]
        (dotimes [tx cols]
          (let [y0 (quot (* ty h) rows) y1 (quot (* (+ ty 1) h) rows)
                x0 (quot (* tx w) cols) x1 (quot (* (+ tx 1) w) cols)]
            (aset out (+ (* ty cols) tx)
                  (loop [y y0 x x0 sum 0.0]
                    (if (= y y1)
                      (/ sum (double (* (- y1 y0) (- x1 x0))))
                      (if (= x x1)
                        (recur (+ y 1) x0 sum)
                        (recur y (+ x 1) (+ sum (aget xs (+ from (* y w) x)))))))))))
      out)))
