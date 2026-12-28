;; what the walks of the by-look worlds cost with all of the truth, with half of it, and by links: in both trees
(require '[holon.columns.guarded-test :as g] '[holon.columns.rules-by-look-test :as t] '[holon.columns.ordered :as ordered] '[holon.columns.walks :as walks] '[holon.columns.frame-api :as frames] '[holon.columns.frame-filing :as filing] '[holon.columns.frame-topology :as topology] '[holon.columns.frame-rules :as rules])
(doseq [kind [:algebra :places] [what walk] [["each once" (ordered/explored (ordered/by-look kind))] ["wandered 2 256" (walks/wandered (ordered/by-look kind) 2 256)] ["second half by chance, seed 1" (@#'t/walked-by-chance kind 1 256)]]]
  (let [world (ordered/by-look kind) state (@#'g/through (assoc frames/nothing :next-fit (count walk)) world walk) truth (@#'g/truth-as-seen kind state walk) [one half] (@#'t/half-by-chance kind) looks (@#'g/looks-of state world walk) others (into #{} (keep (fn [[shown look]] (when (= half (first shown)) look))) looks)
        half-known (topology/by-rules nil (remove (fn [{:keys [guard]}] (and (not= :all guard) (some others guard))) (topology/rules-of truth)) 3000)
        nats (fn [some] (first (@#'filing/with-rules (assoc state :others []) nil some nil)))]
    (println kind what "held" (cond (empty? (:held state)) "nothing" (and (= 1 (count (:held state))) (topology/same? truth (first (:held state)))) "truth" :else (map topology/says (:held state))) "in all" (filing/in-all state)
             "truth" (nats [truth]) "half" (nats [half-known]) "links" (nats [])) (flush)))
