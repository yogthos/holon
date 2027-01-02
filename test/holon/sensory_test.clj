(ns holon.sensory-test
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.agent.env :as env]
            [holon.agent.features :as features]
            [holon.agent.loop :as loop]
            [holon.agent.policy :as policy]
            [holon.sdr :as sdr]
            [holon.sensory :as sensory]
            [holon.sensory.audio :as audio]
            [holon.sensory.network :as network]
            [holon.sensory.visual :as visual]))

(defn- approx-num? [a b]
  (< (Math/abs (- (double a) (double b))) 1e-9))

(defn- obs-bits [obs id]
  (vec (sensory/block-sdr obs id)))

(defn- obs-summary [obs]
  {:schema (:schema-version obs) :sensor (:sensor obs) :step (:step obs)
   :block-order (:block-order obs)
   :blocks (into {} (for [id (:block-order obs)]
                      [id {:modality (get-in obs [:blocks id :modality])
                           :width (get-in obs [:blocks id :width])
                           :bits (obs-bits obs id)}]))
   :scalars (:scalars obs) :events (:events obs)
   :modalities (:modalities obs) :metadata (:metadata obs)})

(defn- mask-bits [obs modality]
  (vec (for [w (get-in obs [:modality-masks modality])] (long w))))

(defn- run-observe [spec inputs]
  (second
   (reduce (fn [[inst _] inp]
             (sensory/observe inst inp))
           [(sensory/open spec) nil] inputs)))

(deftest canonical-observation-schema-and-bounds
  (let [raw {:blocks {:b {:modality :signal :width 4 :sdr [3 1 3]}
                      :a {:modality :visual :width 2 :bits (long-array [0])}}
             :scalars {:x 1 :y 0.5}
             :events [:e {:kind :k :n 1}]
             :metadata {:source :test}}
        obs (sensory/canonical-observation raw :demo 1)]
    (is (= sensory/schema-version (:schema-version obs)))
    (is (= [:a :b] (:block-order obs)))
    (is (= [:signal :visual] (:modalities obs)))
    (is (= [1 3] (obs-bits obs :b)))
    (is (= [0] (obs-bits obs :a)))
    (is (= [:a] (sensory/modality-block-ids obs :visual)))
    (is (= 1 (long (first (mask-bits obs :visual)))))
    (is (= 2 (long (first (mask-bits obs :signal)))))
    (is (= {:x 1.0 :y 0.5} (:scalars obs)))
    (is (= (obs-summary obs) (obs-summary (sensory/validate-observation obs)))))
  (testing "bounds and schema validation reject malformed observations"
    (is (thrown? Exception (sensory/canonical-observation
                            {:blocks {:a {:modality :m :width 2 :sdr [2]}}} :s 0)))
    (is (thrown? Exception (sensory/canonical-observation
                            {:blocks {:a {:modality :m :width 2 :sdr [-1]}}} :s 0)))
    (is (thrown? Exception (sensory/canonical-observation
                            {:blocks {:a {:modality "m" :width 2 :sdr [0]}}} :s 0)))
    (is (thrown? Exception (sensory/canonical-observation
                            {:blocks {:a {:modality :m :width 0 :sdr []}}} :s 0)))
    (is (thrown? Exception (sensory/canonical-observation
                            {:scalars {:x Double/NaN}} :s 0)))
    (is (thrown? Exception (sensory/canonical-observation
                            {:scalars {:x Double/POSITIVE_INFINITY}} :s 0)))
    (is (thrown? Exception (sensory/canonical-observation
                            {:scalars {"x" 1}} :s 0)))
    (is (thrown? Exception (sensory/canonical-observation
                            {:events :bad} :s 0)))
    (is (thrown? Exception (sensory/validate-observation
                            {:schema-version 99 :blocks {}})))))

(defn- custom-spec [closed]
  {:id :custom
   :modalities [:custom]
   :describe {:feature :counter}
   :reset (fn [opts] {:n 0 :gain (:gain opts 1)})
   :observe (fn [state input]
              (let [n (+ (long (:n state)) (long input))]
                [{:n n :gain (:gain state)}
                 {:blocks {:count {:modality :custom :width 8
                                   :sdr [(* (long (:gain state)) (long input))]}}
                  :scalars {:value (double input)} :events [:tick]
                  :metadata {:n n}}]))
   :decode (fn [obs] {:value (get-in obs [:scalars :value]) :bits (obs-bits obs :count)})
   :close (fn [_] (swap! closed inc))})

(deftest adapter-lifecycle-custom-first-class
  (let [closed (atom 0)
        inst0 (sensory/open (custom-spec closed) {:gain 2})
        [inst1 _] (sensory/observe inst0 3)
        [inst2 obs2] (sensory/encode inst1 1)
        d (sensory/describe inst2)]
    (is (= :custom (:id d)))
    (is (= :counter (:feature d)))
    (is (= [:custom] (:modalities d)))
    (is (= 2 (:step obs2)))
    (is (= [2] (obs-bits obs2 :count)))
    (is (= {:value 1.0 :bits [2]} (sensory/decode inst2 obs2)))
    (is (= 4 (get-in inst2 [:state :n])))
    (let [r (sensory/reset inst2)]
      (is (= 0 (:step r)))
      (is (= 0 (get-in r [:state :n]))))
    (let [c1 (sensory/close inst2)
          c2 (sensory/close c1)]
      (is (:closed? c2))
      (is (= 1 @closed))
      (is (thrown? Exception (sensory/observe c2 1)))
      (is (thrown? Exception (sensory/reset c2)))))
  (testing "spec validation rejects malformed adapters"
    (is (thrown? Exception (sensory/open {:id :bad})))
    (is (thrown? Exception (sensory/open {:id "bad" :observe (fn [_ _] {:blocks {}})})))
    (is (thrown? Exception (sensory/open {:id :bad :observe 1})))))

(defn- frame48 [v]
  (vec (repeat 48 v)))

(defn- visual-spec [opts]
  (visual/adapter (merge {:id :cam :width 8 :height 6 :channels 1
                          :grid [4 3] :buckets 4 :pooling :mean
                          :event-threshold 0.1} opts)))

(deftest visual-tiles-determinism-change-and-decode
  (let [spec (visual-spec {})
        i0 (sensory/open spec)
        [i1 o1] (sensory/observe i0 (frame48 0.2))
        [i2 o2] (sensory/observe i1 (frame48 0.2))
        bright (vec (concat (repeat 24 0.0) (repeat 24 1.0)))
        [i3 o3] (sensory/observe i2 bright)
        replay (run-observe spec [(frame48 0.2) (frame48 0.2) bright])]
    (testing "deterministic replay and tile SDR structure"
      (is (= (obs-summary o3) (obs-summary (second (sensory/observe i2 bright)))))
      (is (= (obs-summary o3) (obs-summary replay)))
      (is (every? true? (map approx-num? [0.2 0.2 0.5]
                             (mapv #(double (get-in % [:scalars :mean])) [o1 o2 o3]))))
      (is (every? #(= 48 (:width %)) (vals (:blocks o3))))
      (is (zero? (double (get-in o1 [:scalars :change]))))
      (is (zero? (double (get-in o2 [:scalars :change]))))
      (is (= (vec (mapcat (fn [i] [(+ (* 4 i) 0) (+ (* 4 i) 1)]) (range 12)))
             (obs-bits o1 :tile-mean))
          "sliding-window code activates two adjacent bits per tile")
      (is (= (vec (mapcat (fn [i] [(+ (* 4 i) 0) (+ (* 4 i) 1)]) (range 12)))
             (obs-bits o1 :tile-contrast)))
      (is (empty? (:events o1)))
      (is (some #(= :motion (:kind %)) (:events o3)))
      (is (pos? (double (get-in o3 [:scalars :max-change])))))
    (testing "decode returns tile grids and channel mode differs"
      (let [decoded (sensory/decode i3 o3)
            max-obs (run-observe (visual-spec {:pooling :max}) [(frame48 0.2)])]
        (is (= [4 3] (:grid decoded)))
        (is (= 12 (count (:mean decoded))))
        (is (= 12 (count (:contrast decoded))))
        (is (= 12 (count (:change decoded))))
        (is (every? true? (map approx-num? [0.2 0.2 0.5]
                               (mapv #(double (get-in % [:scalars :mean])) [o1 o2 o3]))))
        (is (vector? (obs-bits max-obs :tile-mean)))))))

(deftest visual-input-validation
  (let [spec (visual-spec {})]
    (is (thrown? Exception (sensory/observe (sensory/open spec) [0.1])))
    (is (thrown? Exception (sensory/observe (sensory/open spec) (vec (repeat 48 Double/NaN)))))
    (is (thrown? Exception (sensory/observe (sensory/open spec)
                                            {:data (frame48 0.2) :width 9})))
    (is (thrown? Exception (visual/adapter {:width 8 :height 6 :grid [9 2]})))
    (is (thrown? Exception (visual/adapter {:width 8 :height 6 :buckets 1})))
    (is (thrown? Exception (visual/adapter {:width 8 :height 6 :pooling :median})))
    (is (thrown? Exception (visual/adapter {:width 8 :height 6 :value-range [1 1]})))
    (is (thrown? Exception (visual/adapter {:width 8 :height 6 :channels 0})))))

(defn- audio-spec [opts]
  (audio/adapter (merge {:id :mic :frame-size 32 :hop 16 :bands 4 :buckets 4
                         :sample-rate 8000 :max-amplitude 1.0} opts)))

(defn- tone [n f sr]
  (vec (for [i (range n)]
         (* 0.8 (Math/sin (/ (* 2.0 3.141592653589793 (double f) (double i))
                             (double sr)))))))

(deftest audio-framing-spectrum-onset-and-decode
  (let [spec (audio-spec {})
        i0 (sensory/open spec)
        [i1 o1] (sensory/observe i0 (vec (repeat 32 0.0)))
        sine (tone 32 440.0 8000)
        [i2 o2] (sensory/observe i1 sine)
        replay (run-observe spec [(vec (repeat 32 0.0)) sine])]
    (is (= (obs-summary o2) (obs-summary replay)))
    (is (= [:audio] (:modalities o2)))
    (is (empty? (obs-bits o1 :bands)))
    (is (empty? (obs-bits o1 :onset)))
    (is (seq (obs-bits o2 :bands)) "sine frame activates spectral band bits")
    (is (seq (obs-bits o2 :onset)) "onset frame activates onset bits")
    (is (pos? (double (get-in o2 [:scalars :rms]))))
    (is (some #(= :onset (:kind %)) (:events o2)))
    (is (= 3 (long (get-in i2 [:state :frames]))))
    (is (= 16 (count (get-in i2 [:state :pending]))))
    (let [decoded (sensory/decode i2 o2)]
      (is (pos? (double (:energy decoded))))
      (is (= 4 (count (:bands decoded))))
      (is (seq (:onsets decoded))))
    (testing "partial window buffers without emitting frame features"
      (let [[ib ob] (sensory/observe i0 (vec (repeat 8 0.1)))]
        (is (= 8 (long (get-in ob [:scalars :buffer-size]))))
        (is (= 0 (long (get-in ib [:state :frames]))))
        (is (empty? (obs-bits ob :energy)))))))

(deftest audio-input-validation
  (let [spec (audio-spec {})]
    (is (thrown? Exception (sensory/observe (sensory/open spec) [Double/NaN])))
    (is (thrown? Exception (sensory/observe (sensory/open spec)
                                            {:samples (vec (repeat 32 0.1))
                                             :sample-rate 16000})))
    (is (thrown? Exception (sensory/observe (sensory/open spec)
                                            {:samples (vec (repeat 32 0.1))
                                             :channels 2})))
    (is (thrown? Exception (audio/adapter {:frame-size 32 :hop 40})))
    (is (thrown? Exception (audio/adapter {:frame-size 0})))
    (is (thrown? Exception (audio/adapter {:frame-size 32 :bands 0})))
    (is (thrown? Exception (audio/adapter {:frame-size 32 :buckets 1})))
    (is (thrown? Exception (audio/adapter {:frame-size 32 :onset-threshold 2})))
    (is (thrown? Exception (audio/adapter {:frame-size 32 :channels 0})))
    (let [hero (sensory/open (audio-spec {:channels 2}))
          [_ o] (sensory/observe hero (vec (repeat 64 0.25)))]
      (is (= 2 (long (get-in o [:metadata :channels]))))
      (is (= 1 (long (get-in o [:scalars :frame-index])))))))

(defn- signal-spec [opts]
  (network/sample-adapter
   (merge {:id :sig :buckets 4 :value-range [0.0 10.0] :max-samples 4
           :change-threshold 0.1} opts)))

(deftest network-sample-stream-encoding-and-validation
  (let [spec (signal-spec {})
        i0 (sensory/open spec)
        [i1 o0] (sensory/observe i0 [2.0 4.0 6.0 8.0])
        [i2 o1] (sensory/observe i1 [10.0])
        replay (run-observe spec [[2.0 4.0 6.0 8.0]])]
    (is (= (obs-summary o0) (obs-summary replay)))
    (is (= 2 (first (obs-bits o0 :value))))
    (is (= 3 (first (obs-bits o0 :count))))
    (is (= 4 (first (obs-bits o0 :delta))))
    (is (empty? (:events o0)))
    (is (< (Math/abs (- 0.5 (double (get-in o0 [:scalars :mean])))) 1e-9))
    (is (zero? (double (get-in o0 [:scalars :delta]))))
    (is (= 3 (first (obs-bits o1 :value))))
    (is (= 5 (first (obs-bits o1 :delta))))
    (is (= 1 (first (obs-bits o1 :count))))
    (is (= :step-change (:kind (first (:events o1)))))
    (is (< (Math/abs (- 0.2 (double (get-in o1 [:scalars :delta])))) 1e-9))
    (is (= 5 (long (get-in i2 [:state :count]))))
    (let [dec (sensory/decode i2 o0)]
      (is (< (Math/abs (- (/ 2.0 3.0) (double (:mean dec)))) 1e-9))
      (is (< (Math/abs (double (:delta dec))) 1e-9)))
    (is (thrown? Exception (sensory/observe (sensory/open spec) [])))
    (is (thrown? Exception (sensory/observe (sensory/open spec) [Double/NaN])))
    (is (thrown? Exception (sensory/observe (sensory/open spec)
                                            {:samples [1.0] :value 2.0})))
    (is (thrown? Exception (network/sample-adapter {:buckets 1})))
    (is (thrown? Exception (network/sample-adapter {:value-range [1.0 1.0]})))
    (is (thrown? Exception (network/sample-adapter {:delta-range [1.0 -1.0]})))))

(defn- events-spec [opts]
  (network/event-adapter
   (merge {:id :flows :buckets 4 :classes [:open :close]
           :max-count 4 :max-bytes 100.0 :max-rate 10.0
           :inter-arrival-bins 4 :inter-arrival-max 1.0
           :time-window 1.0 :burst-count 2} opts)))

(defn- sample-event [t b k]
  {:time t :bytes b :kind k})

(deftest network-event-records-encoding-schema-and-errors
  (let [spec (events-spec {})
        i0 (sensory/open spec)
        batch [(sample-event 0.1 10 :open) (sample-event 0.2 20 :open)
               (sample-event 0.25 30 :close)]
        [i1 o1] (sensory/observe i0 batch)
        replay (run-observe spec [batch])]
    (is (= (obs-summary o1) (obs-summary replay)))
    (is (= 3.0 (double (get-in o1 [:scalars :count]))))
    (is (= 60.0 (double (get-in o1 [:scalars :bytes]))))
    (is (< (Math/abs (- 0.075 (double (get-in o1 [:scalars :mean-inter-arrival])))) 1e-9))
    (is (= :burst (:kind (first (:events o1)))))
    (is (seq (obs-bits o1 :delta-count)))
    (is (seq (obs-bits o1 :delta-bytes)))
    (is (some #{2} (obs-bits o1 :inter-arrival)))
    (is (= #{2 5} (set (obs-bits o1 :kinds))))
    (is (= {:open 2 :close 1} (get-in o1 [:metadata :class-counts])))
    (is (= 3 (long (get-in i1 [:state :prev-count]))))
    (let [[_ o2] (sensory/observe i1 [(sample-event 0.3 5 :open)])
          dec (sensory/decode i1 o1)]
      (is (neg? (double (get-in o2 [:scalars :delta-count]))))
      (is (= 1 (first (obs-bits o2 :count))))
      (is (empty? (:events o2)))
      (is (= {:open 2 :close 1} (:class-counts dec)))
      (is (seq (:inter-arrival-bins dec))))
    (testing "configurable event schema field names"
      (let [spec2 (events-spec {:time-field :ts :bytes-field :n :kind-field :type})
            [_ oc] (sensory/observe (sensory/open spec2)
                                    [{:ts 1.0 :n 5 :type :open}])]
        (is (= 1.0 (double (get-in oc [:scalars :count]))))
        (is (= 5.0 (double (get-in oc [:scalars :bytes]))))))
    (testing "malformed records and options rejected"
      (is (thrown? Exception (sensory/observe i0 [(sample-event 0.5 1 :open)
                                                 (sample-event 0.4 1 :open)])))
      (is (thrown? Exception (sensory/observe i1 [(sample-event 0.2 1 :open)])))
      (is (thrown? Exception (sensory/observe i0 [{:time Double/NaN}])))
      (is (thrown? Exception (sensory/observe i0 [{:time 1.0 :bytes -1}])))
      (is (thrown? Exception (sensory/observe i0 [{:time 1.0 :kind "open"}])))
      (is (thrown? Exception (network/event-adapter {:classes [:a :a]})))
      (is (thrown? Exception (network/event-adapter {:buckets 1})))
      (is (thrown? Exception (network/event-adapter {:inter-arrival-max 0}))))))

(deftest fusion-pipeline-context-and-feature-consumption
  (let [cam (visual-spec {})
        mic (audio-spec {})
        flows (events-spec {})
        pipe (sensory/make-pipeline
              [{:id :cam :adapter cam}
               {:id :mic :adapter mic}
               {:id :flows :adapter flows}])
        inputs {:cam (frame48 0.2)
                :mic (tone 32 440.0 8000)
                :flows [(sample-event 0.1 10 :open)]}
        [pipe1 fused] (sensory/pipeline-observe pipe inputs)
        ctx-obs (sensory/fuse-context
                 fused {:scalars {:need-level 0.75}
                        :events [{:kind :context :value 1}]
                        :blocks {:need-bits {:width 4 :sdr [1 2]}}
                        :metadata {:source :ctx}})
        space (features/make-space
               (sensory/observation->feature-blocks
                ctx-obs {:extra-blocks [{:id :need-level :kind :scalar
                                         :scalar {:min 0.0 :max 1.0 :w 5 :buckets 5}}]}))
        phi (sensory/observation->features ctx-obs space)
        flat (sensory/observation->flat-sdr ctx-obs)]
    (is (= [:audio :network :visual] (:modalities fused)))
    (is (some #{:cam/tile-mean} (:block-order fused)))
    (is (some #{:mic/energy} (:block-order fused)))
    (is (some #{:flows/count} (:block-order fused)))
    (is (some #{:cam/tile-mean} (sensory/modality-block-ids fused :visual)))
    (is (= #{:context} (set (keep (fn [[_ b]] (:modality b))
                                  (select-keys (:blocks ctx-obs) [:need-bits])))))
    (is (= 0.75 (double (get-in ctx-obs [:scalars :need-level]))))
    (is (= 1 (count (filter #(= :context (:kind %)) (:events ctx-obs)))))
    (is (= :pipeline (:sensor fused)))
    (is (every? #(< -1 (long %) (:n space)) phi))
    (is (= (vec (sort (distinct phi))) (vec phi)))
    (is (= (reduce + (map #(get-in ctx-obs [:blocks % :width]) (:block-order ctx-obs)))
           (:width flat)))
    (is (every? #(< -1 (long %) (:width flat)) (:bits flat)))
    (is (= 1 (:step fused)))
    (testing "pipeline reset, encode alias and close lifecycle"
      (let [[p2 fused2] (sensory/pipeline-encode pipe1 inputs)]
        (is (= 2 (:step fused2)))
        (is (:sensor fused2))
        (is (= 3 (count (sensory/pipeline-describe p2))))
        (is (= 0 (:step (sensory/pipeline-reset p2))))
        (let [p3 (sensory/pipeline-close p2)]
          (is (:closed? p3))
          (is (thrown? Exception (sensory/pipeline-observe p3 inputs)))
          (is (identical? p3 (sensory/pipeline-close p3))))))
    (testing "context block collisions and missing pipeline inputs fail"
      (is (thrown? Exception (sensory/fuse-context
                              ctx-obs {:blocks {:need-bits {:width 4 :sdr [0]}}})))
      (is (thrown? Exception (sensory/pipeline-observe pipe {:cam (frame48 0.2)}))))
    (testing "encoded features feed existing policy and loop agent APIs"
      (let [pol (policy/make-policy [{:id :act :actions 2}] (:n space)
                                     {:eta 0.05 :lambda 0.8 :gamma 0.95 :tau 1.0})
            [pol' out] (policy/act! pol phi nil)]
        (is (= 1 (count (:actions out))))
        (is (< (Math/abs (- 1.0 (reduce + (vec (first (:probs out)))))) 1e-9))
        (is (some? pol'))
        (let [env-inst (reify env/Env
                         (reset-env [_] {:sensory ctx-obs :features phi})
                         (step-env [_ _] {:observation {:sensory ctx-obs :features phi}
                                          :reward 1.0 :done? false}))
              agent (loop/make-agent env-inst
                                     {:groups [{:id :act :actions 2}]
                                      :n-inputs (:n space) :seed 1
                                      :feature-fn (fn [_ obs _] (sensory/observation->features
                                                                 (:sensory obs) space))})]
          (is (= :act (:id (first (:groups (:policy agent)))))))))))

(deftest what-is-covered-is-not-what-is-empty
  (doseq [[domain [here [covered empty]]] {"rooms" [{:lamp [1] :floor [0 3] :sound []} [:floor :sound]]
                                           "algebra" [{:sign [1] :digits [2 4] :rest []} [:digits :rest]]}]
    (testing domain
      (let [eye {:id :eye :observe (fn [_ hidden]
                                     {:blocks (into {} (for [[id bits] here]
                                                         [id (cond-> {:modality :seen :width 5 :sdr bits}
                                                               (= id hidden) (assoc :sdr [] :visible? false))]))})}
            hidden (fn [obs] (into {} (for [[id block] (:blocks obs) :when (contains? block :visible?)] [id (:visible? block)])))
            [shut one] (sensory/observe (sensory/open eye) covered)
            [_ other] (sensory/observe shut nil)
            [_ fused] (sensory/pipeline-observe (sensory/make-pipeline [[:eye eye] [:other eye]]) {:eye covered :other empty})]
        (is (= {covered false} (hidden one) (hidden (sensory/validate-observation one))))
        (is (= {} (hidden other)) "nothing is said of what can be seen, also if nothing is there")
        (is (= {(keyword "eye" (name covered)) false (keyword "other" (name empty)) false}
               (hidden fused) (hidden (sensory/fuse-context fused {}))))
        (is (= {covered false :when false} (hidden (sensory/fuse-context one {:blocks {:when {:width 2 :sdr [] :visible? false}}})))
            "nor of what is around it"))))
  (testing "whether something is covered is said by true or false"
    (is (= {:a true} (update-vals (:blocks (sensory/canonical-observation {:blocks {:a {:modality :m :width 2 :sdr [1] :visible? true}}} :s 0)) #(:visible? % true))))
    (doseq [told [nil 0 :no]]
      (is (thrown? Exception (sensory/canonical-observation {:blocks {:a {:modality :m :width 2 :sdr [] :visible? told}}} :s 0))))))

(deftest synthetic-sensory-performance-smoke
  (let [cam (sensory/open (visual-spec {}))
        frame (vec (for [i (range 48)] (/ (mod i 17) 16.0)))
        t0 (System/nanoTime)
        _ (reduce (fn [i _] (first (sensory/observe i frame))) cam (range 40))
        ms (/ (double (- (System/nanoTime) t0)) 1e6)
        mic (sensory/open (audio-spec {:frame-size 64 :hop 32}))
        tone64 (tone 64 440.0 8000)
        _ (reduce (fn [i _] (first (sensory/observe i tone64))) mic (range 40))]
    (is (< ms 5000.0) (str "40 visual observations took " ms " ms"))
    (is (some? cam))))

(deftest custom-adapter-composes-in-pipeline
  (let [closed (atom 0)
        pipe (sensory/make-pipeline
              [{:id :vis :adapter (visual-spec {})}
               {:id :custom :adapter (custom-spec closed)}])
        [_ fused] (sensory/pipeline-observe pipe {:vis (frame48 0.2) :custom 2})]
    (is (= [:custom :visual] (:modalities fused)))
    (is (some #{:custom/count} (:block-order fused)))
    (is (= [:custom/count] (sensory/modality-block-ids fused :custom)))
    (is (= 2.0 (double (get-in fused [:scalars :custom/value]))))
    (is (= [2] (obs-bits fused :custom/count)))))

(deftest visual-generic-channel-blocks-and-overlapping-codes
  (let [spec (visual/adapter {:id :cam :width 4 :height 4 :channels 3
                              :grid [2 2] :buckets 8 :pooling :mean
                              :active-bits 2 :event-threshold 0.1})
        [inst obs] (sensory/observe
                    (sensory/open spec)
                    (vec (mapcat (fn [_] [0.2 0.6 0.9]) (range 16))))
        mean-bits (fn [id] (vec (get-in obs [:blocks id :sdr])))]
    (is (every? #(contains? (:blocks obs) %)
                [:channel-0-mean :channel-1-mean :channel-2-mean
                 :channel-0-contrast :channel-2-change
                 :tile-mean :tile-contrast :tile-change])
        "each raw channel plane plus luminance gets separate generic blocks")
    (is (not= (mean-bits :channel-0-mean) (mean-bits :channel-1-mean)))
    (is (not= (mean-bits :channel-1-mean) (mean-bits :channel-2-mean)))
    (is (= 32 (get-in obs [:blocks :channel-0-mean :width]))
        "block width tiles*buckets")
    (let [decoded (sensory/decode inst obs)
          ch0 (:mean (first (:channels decoded)))
          ch1 (:mean (second (:channels decoded)))
          ch2 (:mean (nth (:channels decoded) 2))]
      (is (= 3 (count (:channels decoded))))
      (is (approx-num? (/ 1.0 6.0) (nth ch0 0)))
      (is (approx-num? (/ 4.0 6.0) (nth ch1 0)))
      (is (approx-num? (/ 5.0 6.0) (nth ch2 0))))
    (testing "nearby scalar values share sliding-window bits"
      (let [one (visual/adapter {:id :cam :width 4 :height 4 :channels 1
                                 :grid [1 1] :buckets 8 :active-bits 3})
            bits-for (fn [v]
                       (let [[_ o] (sensory/observe (sensory/open one)
                                                    (vec (repeat 16 v)))]
                         (vec (get-in o [:blocks :tile-mean :sdr]))))
            b0 (bits-for 0.20)
            b1 (bits-for 0.30)
            bf (bits-for 0.95)
            [_ od] (sensory/observe (sensory/open one)
                                    (vec (repeat 16 0.30)))]
        (is (= 3 (count b0)))
        (is (seq (clojure.set/intersection (set b0) (set b1)))
            "nearby values share code bits")
        (is (not= b0 b1))
        (is (empty? (clojure.set/intersection (set b0) (set bf))))
        (is (approx-num? (/ 2.0 5.0)
                         (first (:mean (sensory/decode (sensory/open one) od))))))
      (is (thrown? Exception (visual/adapter {:width 4 :height 4 :buckets 4
                                              :active-bits 4}))))
    (testing "luminance block is optional and channels stay independent"
      (let [no-luma (visual/adapter {:id :cam :width 4 :height 4 :channels 3
                                     :grid [2 2] :buckets 4 :luminance? false})
            [_ o] (sensory/observe (sensory/open no-luma)
                                   (vec (mapcat (fn [_] [0.2 0.6 0.9]) (range 16))))]
        (is (contains? (:blocks o) :channel-0-mean))
        (is (not (contains? (:blocks o) :tile-mean)))
        (is (contains? (:blocks o) :channel-2-change))))))
