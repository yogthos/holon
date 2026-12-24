(ns holon.columns.evidence
  "How reliably something happens, learned from every time it was tried.

  Whether it happened or not, each try adds to what is known. Two things are
  kept apart: how likely it is, `likely`, and how much experience that rests
  on, `experience`. What failed ten times of ten is as well known as what held
  ten times.

  The world may change. So several accounts are kept side by side: that it is
  as it always was, and that it became different at some try. Each is believed
  by how well it foretold what happened (Adams and MacKay, Bayesian online
  changepoint detection, arXiv 0710.3742). A well known thing that starts to go
  differently is relearned after a few tries, while one that was never reliable
  is not forgotten each time it fails.

  How often things change is not a setting: after n tries without a sign of
  it, a change is taken to have one chance in n + 2.")

(def ^:private accounts
  "How many to keep, those believed most."
  8)

(def nothing
  "Before the first try."
  {:tries 0.0 :accounts []})

(defn- chance
  "That it happens, by one account. Before any experience it is one in two."
  ^double [{:keys [yes no]}]
  (/ (+ 1.0 (double yes)) (+ 2.0 (double yes) (double no))))

(defn observe
  "It was tried, and happened with probability `p`: 1 or 0 where that is
  certain. `weight` is how much the try counts, 1 if not given."
  ([evidence p] (observe evidence p 1.0))
  ([{:keys [tries] old :accounts} p weight]
   (let [p (double p) weight (double weight)
         agrees (fn ^double [^double c] (Math/pow (+ (* p c) (* (- 1.0 p) (- 1.0 c))) weight))
         changes (/ 1.0 (+ 2.0 (double tries)))
         seen (fn [account belief] (-> account (update :yes + (* weight p)) (update :no + (* weight (- 1.0 p))) (assoc :belief belief)))
         fresh {:yes 0.0 :no 0.0}
         all (if (empty? old)
               [(seen fresh 1.0)]
               (conj (mapv (fn [{:keys [belief] :as a}] (seen a (* (double belief) (- 1.0 changes) (double (agrees (chance a)))))) old)
                     (seen fresh (* changes (double (agrees 0.5))))))
         kept (vec (take accounts (sort-by (comp - :belief) all)))
         total (double (reduce + 0.0 (map :belief kept)))]
     {:tries (+ (double tries) weight)
      :accounts (mapv #(update % :belief / total) kept)})))

(defn likely
  "How likely it is to happen the next time."
  ^double [{:keys [accounts]}]
  (if (empty? accounts)
    0.5
    (reduce + 0.0 (map (fn [{:keys [belief] :as a}] (* (double belief) (chance a))) accounts))))

(defn experience
  "How many tries the current belief rests on. It rises with every try, whether
  it happened or not, and falls when things seem to have changed."
  ^double [{:keys [accounts]}]
  (reduce + 0.0 (map (fn [{:keys [belief yes no]}] (* (double belief) (+ (double yes) (double no)))) accounts)))
