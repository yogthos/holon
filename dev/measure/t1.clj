(require 'clojure.test)
(let [nss (map symbol *command-line-args*)] (apply require nss) (println "RESULT" (select-keys (apply clojure.test/run-tests nss) [:test :pass :fail :error])))
