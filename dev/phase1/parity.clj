;; the whole state after walks, what is foretold, and how long it took. The same text for both trees
(def api (if (.exists (java.io.File. "src/holon/columns/frame_api.clj")) 'holon.columns.frame-api 'holon.columns.frames))
(def t0 (System/nanoTime)) (require api) (binding [*out* *err*] (println "LOAD" (quot (- (System/nanoTime) t0) 1000000) "ms"))
(require 'holon.columns.elsewhere-test 'holon.columns.two-senses '[holon.columns.walks :as walks] 'holon.agent.place-plan-test '[holon.canonical :as canon])
(def f (fn [n] @(ns-resolve api n)))
(defn plain [x] (cond (map? x) (str "{" (apply str (sort (map (fn [[k v]] (str (plain k) " " (plain v) ",")) x))) "}") (set? x) (str "#{" (apply str (sort (map #(str (plain %) " ") x))) "}")
                      (or (sequential? x) (instance? java.util.Map$Entry x)) (str "[" (apply str (map #(str (plain %) " ") x)) "]") (fn? x) "fn" :else (pr-str x)))
(defn sum [x] (let [s (plain x)] [(count s) (canon/sha256 s)]))
(def ew (find-ns 'holon.columns.elsewhere-test))
(defn e [n] @(ns-resolve ew n))
(let [ready (e 'ready)]
  (doseq [[kind worlds] {:opens (e 'worlds) :levers (e 'levers) :chains (e 'chains)} name ["rooms" "algebra"]]
    (let [t (System/nanoTime) [state] (ready name 1 0 worlds) belief ((f 'place-belief) state) step (f 'generative-step) {:keys [signals]} (worlds name)
          thought (reduce (fn [b s] (:hypotheses (step state b s {}))) belief (take 4 (cycle signals)))
          frozen (reduce (fn [st s] (:state ((f 'observe-transition) st {:signal s} {:learn? false}))) state (take 3 signals))
          again (clojure.edn/read-string (pr-str (dissoc state :known)))]
      (println kind name "state" (sum state) "belief" (sum belief) "thought" (sum thought) "steps" (sum ((f 'steps) state (range 10 30))) "ways" (sum [((f 'ways) state) ((f 'outline) state) ((f 'parts) state) ((f 'links) state) ((f 'cells) state)]) "frozen" (sum frozen)
               "snapshot" (= (sum ((f 'place-belief) again)) (sum belief)))
      (binding [*out* *err*] (println kind name (quot (- (System/nanoTime) t) 1000000) "ms")))))
(System/exit 0)
