(ns holon.sensorimotor.told-sensor
  "A sensor for worlds that tell the blocks themselves.")

(defn told
  "Gives the blocks that it is told, {block bits}, and one that only tells of a change. A block that is
  told to be :hidden is covered."
  [id widths]
  {:id id :adapter {:id id :observe (fn [_ told]
                                      {:blocks (into {:moved {:modality :change :width 2 :sdr [1] :change? true}}
                                                     (for [[block bits] told :let [hidden? (= :hidden bits)]]
                                                       [block {:modality id :width (widths block) :sdr (if hidden? [] bits) :visible? (not hidden?)}]))})}})
