(ns holon.telemetry.report
  "Self-contained HTML/SVG report generator for telemetry snapshots and run
  summaries. No external assets, scripts, or network references: the output
  is one HTML document with inline CSS and SVG charts suitable for local
  inspection or committing as an example artifact."
  (:require [clojure.string :as str]
            [holon.telemetry :as tel]))

(set! *unchecked-math* true)

(defn- esc [x]
  (-> (str x)
      (str/replace "&" "&amp;")
      (str/replace "<" "&lt;")
      (str/replace ">" "&gt;")
      (str/replace "\"" "&quot;")))

(defn- fmt [x & [digits]]
  (if (number? x)
    (let [d (or digits 3)
          v (double x)]
      (if (= v v)
        (let [p (Math/pow 10.0 (double d))
              r (/ (Math/round (* v p)) p)]
          (str r))
        "nan"))
    (str x)))

(defn- svg-line-chart
  "SVG polyline chart for series [{:label :points [[x y] ...]}]. Returns an
  inline svg string."
  [{:keys [title width height series x-label y-label]
    :or {width 520 height 220}}]
  (let [pad-l 48 pad-r 16 pad-t 24 pad-b 36
        w (- width pad-l pad-r)
        h (- height pad-t pad-b)
        xs (mapcat #(map first (:points %)) series)
        ys (mapcat #(map second (:points %)) series)
        xmin0 (if (seq xs) (double (apply min xs)) 0.0)
        xmax0 (if (seq xs) (double (apply max xs)) 1.0)
        [xmin xmax] (if (= xmin0 xmax0) [xmin0 (+ xmin0 1.0)] [xmin0 xmax0])
        ymin0 (if (seq ys) (double (apply min ys)) 0.0)
        ymax0 (if (seq ys) (double (apply max ys)) 1.0)
        [ymin ymax] (if (= ymin0 ymax0) [(- ymin0 1.0) (+ ymax0 1.0)] [ymin0 ymax0])
        sx (fn [x] (+ pad-l (* w (/ (- (double x) xmin) (- xmax xmin)))))
        sy (fn [y] (+ pad-t (* h (- 1.0 (/ (- (double y) ymin) (- ymax ymin))))))
        colors ["#2563eb" "#dc2626" "#059669" "#7c3aed" "#d97706" "#0891b2"]
        points-str (fn [pts]
                     (str/join " " (map (fn [[x y]]
                                          (str (fmt (sx x) 1) "," (fmt (sy y) 1)))
                                        pts)))]
    (str "<svg width=\"" width "\" height=\"" height "\" viewBox=\"0 0 " width " " height "\" role=\"img\" aria-label=\"" (esc title) "\">"
         "<rect x=\"0\" y=\"0\" width=\"" width "\" height=\"" height "\" fill=\"#ffffff\"/>"
         "<text x=\"" pad-l "\" y=\"16\" font-size=\"12\" font-weight=\"600\" fill=\"#111827\">" (esc title) "</text>"
         ;; axes
         "<line x1=\"" pad-l "\" y1=\"" (+ pad-t h) "\" x2=\"" (+ pad-l w) "\" y2=\"" (+ pad-t h) "\" stroke=\"#9ca3af\"/>"
         "<line x1=\"" pad-l "\" y1=\"" pad-t "\" x2=\"" pad-l "\" y2=\"" (+ pad-t h) "\" stroke=\"#9ca3af\"/>"
         "<text x=\"" (+ pad-l (quot w 2)) "\" y=\"" (- height 6) "\" font-size=\"10\" text-anchor=\"middle\" fill=\"#4b5563\">" (esc (or x-label "episode/step")) "</text>"
         "<text x=\"12\" y=\"" (+ pad-t (quot h 2)) "\" font-size=\"10\" text-anchor=\"middle\" fill=\"#4b5563\" transform=\"rotate(-90 12 " (+ pad-t (quot h 2)) ")\">" (esc (or y-label "value")) "</text>"
         "<text x=\"" (- pad-l 4) "\" y=\"" (+ pad-t 8) "\" font-size=\"10\" text-anchor=\"end\" fill=\"#4b5563\">" (fmt ymax 2) "</text>"
         "<text x=\"" (- pad-l 4) "\" y=\"" (+ pad-t h) "\" font-size=\"10\" text-anchor=\"end\" fill=\"#4b5563\">" (fmt ymin 2) "</text>"
         "<text x=\"" pad-l "\" y=\"" (+ pad-t h 14) "\" font-size=\"10\" text-anchor=\"middle\" fill=\"#4b5563\">" (fmt xmin 1) "</text>"
         "<text x=\"" (+ pad-l w) "\" y=\"" (+ pad-t h 14) "\" font-size=\"10\" text-anchor=\"middle\" fill=\"#4b5563\">" (fmt xmax 1) "</text>"
         (apply str
                (map-indexed
                 (fn [i {:keys [label points]}]
                   (str "<polyline fill=\"none\" stroke=\"" (nth colors (mod i (count colors)))
                        "\" stroke-width=\"2\" points=\"" (points-str points) "\"/>"
                        "<circle cx=\"" (- (+ pad-l w) 100) "\" cy=\"" (+ pad-t 8 (* i 14))
                        "\" r=\"3\" fill=\"" (nth colors (mod i (count colors))) "\"/>"
                        "<text x=\"" (- (+ pad-l w) 92) "\" y=\"" (+ pad-t 11 (* i 14))
                        "\" font-size=\"10\" fill=\"#374151\">" (esc label) "</text>"))
                 series))
         "</svg>")))

(defn- svg-bar-chart
  "SVG bar chart for labelled values [{:label :value}], optionally with a
  reference threshold line."
  [{:keys [title width height bars threshold threshold-label]
    :or {width 520 height 180}}]
  (let [pad-l 44 pad-r 12 pad-t 24 pad-b 34
        w (- width pad-l pad-r)
        h (- height pad-t pad-b)
        maxv (max 1.0 (if threshold (double threshold) 1.0)
                   (reduce max 0.0 (map #(double (or (:value %) 0.0)) bars)))
        n (max 1 (count bars))
        bw (max 4.0 (/ (double w) (double n)))]
    (str "<svg width=\"" width "\" height=\"" height "\" viewBox=\"0 0 " width " " height "\" role=\"img\" aria-label=\"" (esc title) "\">"
         "<rect x=\"0\" y=\"0\" width=\"" width "\" height=\"" height "\" fill=\"#ffffff\"/>"
         "<text x=\"" pad-l "\" y=\"16\" font-size=\"12\" font-weight=\"600\" fill=\"#111827\">" (esc title) "</text>"
         "<line x1=\"" pad-l "\" y1=\"" (+ pad-t h) "\" x2=\"" (+ pad-l w) "\" y2=\"" (+ pad-t h) "\" stroke=\"#9ca3af\"/>"
         "<line x1=\"" pad-l "\" y1=\"" pad-t "\" x2=\"" pad-l "\" y2=\"" (+ pad-t h) "\" stroke=\"#9ca3af\"/>"
         "<text x=\"" (- pad-l 4) "\" y=\"" (+ pad-t 8) "\" font-size=\"10\" text-anchor=\"end\" fill=\"#4b5563\">" (fmt maxv 2) "</text>"
         "<text x=\"" (- pad-l 4) "\" y=\"" (+ pad-t h) "\" font-size=\"10\" text-anchor=\"end\" fill=\"#4b5563\">0</text>"
         (apply str
                (map-indexed
                 (fn [i {:keys [label value]}]
                   (let [v (max 0.0 (double (or value 0.0)))
                         bh (* h (/ v maxv))
                         x (+ pad-l (* (double i) bw) (* 0.15 bw))
                         bw2 (* 0.7 bw)]
                     (str "<rect x=\"" (fmt x 1) "\" y=\"" (fmt (- (+ pad-t h) bh) 1)
                          "\" width=\"" (fmt bw2 1) "\" height=\"" (fmt bh 1)
                          "\" fill=\"#3b82f6\"/>"
                          "<text x=\"" (fmt (+ x (* 0.5 bw2)) 1) "\" y=\"" (+ pad-t h 12)
                          "\" font-size=\"9\" text-anchor=\"middle\" fill=\"#4b5563\">" (esc label) "</text>")))
                 bars))
         (when threshold
           (let [ty (+ pad-t (* h (- 1.0 (/ (double threshold) maxv))))]
             (str "<line x1=\"" pad-l "\" y1=\"" (fmt ty 1) "\" x2=\"" (+ pad-l w) "\" y2=\"" (fmt ty 1)
                  "\" stroke=\"#dc2626\" stroke-dasharray=\"4 3\"/>"
                  "<text x=\"" (+ pad-l w) "\" y=\"" (fmt (- ty 3) 1) "\" font-size=\"9\" text-anchor=\"end\" fill=\"#dc2626\">"
                  (esc (or threshold-label (str "threshold " (fmt threshold 2)))) "</text>")))
         "</svg>")))

(defn q-occupancy-bars
  "Build Q trace-occupancy bars from top-level :groups (direct
  :trace-occupancy or nested :traces/:occupancy) and/or a modular learner
  :modules map. Returns [{:label :value} ...]."
  [qa]
  (let [snapshot-cap (:trace-cap qa)
        group-bars (for [g (:groups qa)
                         :let [cap (or (:trace-cap g)
                                       (get-in g [:traces :capacity])
                                       snapshot-cap)
                               v (or (:trace-occupancy g)
                                     (get-in g [:traces :occupancy])
                                     (when (and cap (pos? (long cap)))
                                       (/ (double (or (:trace-entries g)
                                                      (get-in g [:traces :nonzero]) 0))
                                          (double cap)))
                                     0.0)]]
                     {:label (if (keyword? (:id g)) (name (:id g)) (str (:id g)))
                      :value (double v)})
        module-bars (for [[id sm] (:modules qa)
                          :let [cap (or (:trace-cap sm)
                                        (get-in sm [:traces :capacity])
                                        snapshot-cap)
                                v (or (:trace-occupancy sm)
                                      (get-in sm [:traces :occupancy])
                                      (when (and cap (pos? (long cap)))
                                        (/ (double (or (:trace-entries sm)
                                                       (get-in sm [:traces :nonzero]) 0))
                                           (double cap)))
                                      0.0)]]
                      {:label (if (keyword? id) (name id) (str id))
                       :value (double v)})]
    (vec (concat group-bars module-bars))))

(defn- latency-percentiles [lat]
  (cond
    (nil? lat) [nil nil]
    (map? lat) [(:p50 lat) (:p99 lat)]
    (seq lat) (let [s (tel/summary-stats lat)] [(:p50 s) (:p99 s)])
    :else [nil nil]))

(defn- sense-name [sense]
  (if (keyword? sense) (name sense) (str (or sense "unnamed"))))

(defn- by-sense
  "`(f x)`, or that of each of its :senses, with the name of the sense."
  [f x]
  (if-let [senses (:senses x)]
    (str/join ", " (map (fn [[sense x]] (str (sense-name sense) " " (f x))) senses))
    (f x)))

(defn- active-duty-chart [title sp]
  (svg-bar-chart
   {:title title
    :bars (mapv (fn [i c] {:label (str i) :value c})
                (range) (get-in sp [:active-duty :histogram :counts]))
    :threshold nil}))

(defn- snapshot-section [run]
  (let [snaps (:snapshots run)
        sp (:spatial-pooler snaps)
        tm (:temporal-memory snaps)
        ag (:agent snaps)
        qa (:q-actor snaps)
        arb (:arbiter snaps)
        pol (:policy snaps)
        sp-title (str (:label run) ": active-duty distribution")
        sp-histo (if-let [senses (:senses sp)]
                   (str/join (map (fn [[sense sp]]
                                    (active-duty-chart (str sp-title ", " (sense-name sense)) sp))
                                  senses))
                   (when sp (active-duty-chart sp-title sp)))
        tm-perm (when tm
                  (svg-bar-chart
                   {:title (str (:label run) ": basal permanence distribution")
                    :bars (mapv (fn [i c] {:label (str i) :value c})
                                (range) (get-in tm [:connections :basal :synapses :permanence-histogram :counts]))
                    :threshold nil}))
        trace-data (vec (keep identity
                              [(when pol {:label "policy"
                                          :value (get-in pol [:trace-occupancy])})
                               (when (get-in ag [:critic])
                                 {:label "critic"
                                  :value (get-in ag [:critic :trace-occupancy])})
                               (when (get-in ag [:q-actor])
                                 {:label "q"
                                  :value (get-in ag [:q-actor :trace-occupancy])})
                               (when qa {:label "q"
                                         :value (get-in qa [:trace-occupancy])})
                               (when (get-in ag [:policy])
                                 {:label "agent-pol"
                                  :value (get-in ag [:policy :trace-occupancy])})]))
        trace-bars (when (seq trace-data)
                     (svg-bar-chart
                      {:title (str (:label run) ": trace occupancy")
                       :bars trace-data
                       :threshold 0.8
                       :threshold-label "high occupancy"}))
        qbars (when qa (q-occupancy-bars qa))
        qa-bars (when (seq qbars)
                  (svg-bar-chart
                   {:title (str (:label run) ": Q trace occupancy by module")
                    :bars qbars
                    :threshold 0.8
                    :threshold-label "high occupancy"}))]
    (str sp-histo (when tm tm-perm)
         (when trace-bars trace-bars) (when qa-bars qa-bars)
         (when arb (str "<div style=\"font-size:11px;color:#374151\">arbiter: "
                        (esc (pr-str (select-keys arb [:active-count :clock :explore :tau])))
                        "</div>")))))

(defn- run-summary-row [run]
  (let [s (:summary run)
        snaps (:snapshots run)
        ind (:indicators run)
        lat (:latency-ms run)
        [p50 p99] (latency-percentiles lat)
        tm (:temporal-memory snaps)
        sp (:spatial-pooler snaps)
        flags (fn [ind] (str (boolean (:under-capacity? ind)) " / " (boolean (:over-capacity? ind))))
        cols (fn [sp] (str (get-in sp [:config :columns]) " cols"))
        grid (cond
               (and tm (get-in tm [:config :columns]))
               (str (get-in tm [:config :columns]) "x"
                    (get-in tm [:config :cells-per-column]))
               (or (:senses sp) (get-in sp [:config :columns]))
               (by-sense cols sp)
               :else "-")]
    (str "<tr>"
         "<td>" (esc (:label run)) "</td>"
         "<td>" (esc (:scenario run)) "</td>"
         "<td>" (esc (:seed run)) "</td>"
         "<td>" (fmt (:mean-reward s) 3) "</td>"
         "<td>" (esc (str (or (:reached s) 0) "/"
                          (or (:n s) (:episodes s) 0))) "</td>"
         "<td>" (esc (let [sb (or (:state-bytes run) (when tm (:state-bytes tm)))]
                       (if (some? sb) sb "-"))) "</td>"
         "<td>" (if p50 (fmt p50 3) "-") " / " (if p99 (fmt p99 3) "-") "</td>"
         "<td>" (esc (by-sense flags (:spatial-pooler ind))) "</td>"
         "<td>" (esc (flags (:temporal-memory ind))) "</td>"
         "<td>" (esc grid) "</td>"
         "</tr>")))

(defn- series-points [xs]
  (vec (keep-indexed (fn [i x]
                       (when (and (number? x) (= (double x) (double x))
                                  (< (Math/abs (double x)) Double/POSITIVE_INFINITY))
                         [i (double x)]))
                     xs)))

(defn- diag-status-name [x]
  (if (keyword? x) (name x) (str x)))

(defn- learning-health-charts [run]
  (let [d (:learning-diagnostics run)
        label (:label run)
        ser (:series d)
        chart (fn [title k label2]
                (let [pts (series-points (get ser k))]
                  (when (seq pts)
                    (svg-line-chart
                     {:title (str label title)
                      :series [{:label label2 :points pts}]
                      :x-label "episode" :y-label label2}))))
        reward-series (let [pts (series-points (:reward ser))
                            roll (series-points (:rolling-reward ser))]
                        (cond-> []
                          (seq pts) (conj {:label "reward" :points pts})
                          (seq roll) (conj {:label "rolling mean" :points roll})))]
    (str (when (seq reward-series)
           (svg-line-chart {:title (str label ": reward trend")
                            :series reward-series
                            :x-label "episode" :y-label "reward"}))
         (chart ": utilization trend" :used-fraction "used fraction")
         (chart ": prediction accuracy trend" :prediction-accuracy "accuracy")
         (chart ": burst rate trend" :burst-rate "burst rate")
         (chart ": trace occupancy trend" :trace-occupancy "trace occupancy"))))

(defn- learning-health-section [runs]
  (let [diag-runs (vec (filter #(map? (:learning-diagnostics %)) runs))
        row (fn [run]
              (let [d (:learning-diagnostics run)
                    p (:progress d)
                    c (:capacity d)
                    rec (:recommendation d)
                    reasons (str/join ", " (map diag-status-name (:reasons rec)))]
                (str "<tr><td>" (esc (:label run)) "</td>"
                     "<td>" (esc (diag-status-name (:status p))) "</td>"
                     "<td>" (esc (diag-status-name (:status c))) "</td>"
                     "<td>" (esc (diag-status-name (:action rec))) "</td>"
                     "<td>" (esc reasons) "</td>"
                     "<td>" (fmt (:threshold p) 4) " / " (fmt (:noise p) 4) "</td>"
                     "<td>" (fmt (:pressure-rate c) 3) " / "
                     (fmt (:saturation-rate c) 3) " / "
                     (fmt (:headroom-rate c) 3) "</td></tr>")))]
    (str "<h2>Learning health diagnostics</h2>"
         "<table><thead><tr><th>run</th><th>progress</th><th>capacity</th>"
         "<th>recommendation</th><th>reasons</th><th>threshold / noise</th>"
         "<th>pressure / saturation / headroom rates</th></tr></thead><tbody>"
         (apply str (map row diag-runs))
         "</tbody></table>"
         "<div class=\"charts\">"
         (apply str (map (fn [r] (str "<div class=\"card\">"
                                       (learning-health-charts r) "</div>"))
                         diag-runs))
         "</div>")))

(defn html-report
  "Render {:title :runs [...] :notes [...]} to a self-contained HTML report
  with summary tables, learning curves, utilization histograms, capacity
  indicators and side-by-side comparisons."
  [{:keys [title runs notes]}]
  (let [curve-series (vec (for [r runs
                                :let [eps (:episodes r)]
                                :when (seq eps)]
                            {:label (:label r)
                             :points (mapv (fn [e] [(double (or (:episode e) 0))
                                                    (double (or (:reward e) 0.0))])
                                           eps)}))
        reach-series (vec (for [r runs
                                :let [eps (:episodes r)]
                                :when (seq eps)]
                            {:label (:label r)
                             :points (mapv (fn [e] [(double (or (:episode e) 0))
                                                    (double (if (:reached? e) 1.0 0.0))])
                                           eps)}))
        curve-svg (when (seq curve-series)
                    (svg-line-chart {:title "Learning curve: reward"
                                     :series curve-series
                                     :x-label "episode" :y-label "reward"}))
        reach-svg (when (seq reach-series)
                    (svg-line-chart {:title "Learning curve: reached"
                                     :series reach-series
                                     :x-label "episode" :y-label "reached (0/1)"}))]
    (str "<!doctype html><html><head><meta charset=\"utf-8\">"
         "<title>" (esc (or title "Holon telemetry report")) "</title>"
         "<style>body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:24px;color:#111827;background:#f9fafb}"
         "h1{font-size:20px}h2{font-size:15px;margin-top:24px}table{border-collapse:collapse;font-size:12px;background:#fff}"
         "th,td{border:1px solid #d1d5db;padding:4px 6px;text-align:left}th{background:#f3f4f6}"
         ".charts{display:flex;flex-wrap:wrap;gap:16px}.card{background:#fff;border:1px solid #d1d5db;border-radius:4px;padding:8px}"
         ".note{font-size:12px;color:#374151;background:#fff;border-left:3px solid #2563eb;padding:8px;margin:8px 0}"
         "</style></head><body>"
         "<h1>" (esc (or title "Holon telemetry report")) "</h1>"
         (when (seq notes)
           (apply str (map #(str "<div class=\"note\">" (esc %) "</div>") notes)))
         "<h2>Run summary and capacity indicators</h2>"
         "<table><thead><tr>"
         "<th>run</th><th>scenario</th><th>seed</th><th>mean reward</th><th>reached</th>"
         "<th>state bytes</th><th>latency ms p50/p99</th><th>SP under/over</th>"
         "<th>TM under/over</th><th>grid</th>"
         "</tr></thead><tbody>"
         (apply str (map run-summary-row runs))
         "</tbody></table>"
         (when (some #(map? (:learning-diagnostics %)) runs)
           (learning-health-section runs))
         (when (or curve-svg reach-svg)
           (str "<h2>Learning curves</h2><div class=\"charts\">"
                (when curve-svg (str "<div class=\"card\">" curve-svg "</div>"))
                (when reach-svg (str "<div class=\"card\">" reach-svg "</div>"))
                "</div>"))
         "<h2>Utilization and traces</h2><div class=\"charts\">"
         (apply str (map (fn [r] (str "<div class=\"card\">" (snapshot-section r) "</div>"))
                         runs))
         "</div>"
         "<h2>Size / configuration comparison</h2>"
         "<table><thead><tr><th>run</th><th>config/size</th><th>under/over flags</th></tr></thead><tbody>"
         (apply str
                (for [r runs]
                  (let [ind (:indicators r)
                        snaps (:snapshots r)
                        tm (:temporal-memory snaps)
                        sp (:spatial-pooler snaps)]
                    (str "<tr><td>" (esc (:label r)) "</td><td>"
                         (esc (pr-str (or (:config r)
                                          (when-let [senses (:senses sp)]
                                            {:config (update-vals senses :config)})
                                          (not-empty (select-keys sp [:config]))
                                          (select-keys tm [:config]))))
                         "</td><td>" (esc (pr-str ind)) "</td></tr>"))))
         "</tbody></table>"
         "<p style=\"font-size:11px;color:#6b7280\">Generated by holon.telemetry.report (schema "
         tel/schema-version "). All assets inline; no network access.</p>"
         "</body></html>")))
