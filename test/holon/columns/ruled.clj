(ns holon.columns.ruled
  "Rules of a frame for tests, by how its signals move in a world that is laid out in
  coordinates, and where the places of that world are by these rules."
  (:require [holon.columns.frame-rules :as rules]
            [holon.columns.frame-topology :as topology]
            [holon.columns.grid-compiler :as compiler]
            [holon.columns.frame-topology :as topology]
            [holon.columns.frames :as frames]))

(def links-only (topology/by-rules nil))

(defn known-to
  "An agent that knows nothing yet but which rules a frame may have, and is not to look
  for others. As long as it did not come back to anywhere, a signal may as well have
  changed all on the spot, so it believes to begin with that they lead on."
  [& rulesets]
  (assoc frames/nothing :rulesets (vec rulesets) :usual (zipmap (mapcat :names rulesets) (repeat {:step 1 :same 1})) :next-fit 1000000))

(defn in-any-order
  "The rules that some words lead back, and that the order matters of none of these signals."
  [signals words]
  (let [signals (vec (sort-by str signals)) on (set (apply concat words))]
    (topology/by-rules nil (concat (compiler/in-any-order (map vec words)) (for [[a & more] (take-while seq (iterate rest signals)) b more :when (not (and (on a) (on b)))] (rules/either a b))) 1000)))

(defn- leading-back "The words of up to three signals that lead back, without their order." [moves]
  (let [signals (vec (sort-by str (keys moves))) back? (fn [word] (every? zero? (apply map + (map moves word))))
        more (fn [words] (for [word words signal (drop-while #(not= % (peek word)) signals)] (conj word signal)))]
    (filter back? (apply concat (take 3 (iterate more (map vector signals)))))))

(defn by-moves "The rules of a frame whose signals move like this, {signal [x y ..]}." [moves] (if (empty? moves) links-only (in-any-order (keys moves) (leading-back (update-vals moves #(mapv long %))))))

(defn places
  "What the places are called by the rules, {coordinates place}, as far as so many steps lead."
  [moves steps]
  (let [known (by-moves moves) moves (update-vals moves #(mapv long %)) start (mapv (constantly 0) (val (first moves)))]
    (loop [n 0 all {start (topology/origin known)} edge all]
      (if (= n steps) all
          (let [next (into {} (for [[at place] edge [signal move] moves :let [to (mapv + at move)] :when (not (contains? all to))] [to (topology/leads known place signal)]))] (recur (inc n) (into all next) next))))))
