(ns holon.store.sqlite
  "A live ModelStore over SQLite (system libsqlite3 through jolt-lang/db).

  Mapping pattern: two tables, model_parts (name, value as EDN text,
  saved_at) for parts and model_nodes (id, level, links as EDN text, data as
  a blob) for node rows. One connection, writes serialised by a lock, each
  write one transaction."
  (:require [db.jdbc]
            [holon.store :as store]
            [jdbc.core :as jdbc]
            [clojure.string :as str]))

(def model-schema
  ["create table if not exists model_parts (
      name text primary key,
      value text not null,
      saved_at integer not null)"
   "create table if not exists model_nodes (
      id text primary key,
      level integer not null,
      links text not null,
      data blob not null)"])

(def episodic-schema
  ["create table if not exists episodes (
      ep_id text primary key,
      level integer not null,
      cell_id integer,
      cell_p2 integer,
      cell_p1 integer,
      layout_epoch integer not null,
      regime_epoch integer not null,
      episode_number integer not null,
      start_tick integer not null,
      end_tick integer not null,
      time_bucket integer not null,
      state_id text,
      action_or_option text,
      outcome text,
      need_deltas text,
      duration real not null,
      reward real not null,
      damage real not null,
      failure_p integer not null,
      surprise real not null,
      salience real not null,
      repeat_count integer not null,
      recall_count integer not null,
      last_recalled_tick integer,
      cue_sdr text not null,
      payload text not null,
      landmark_p integer not null)"
   "create index if not exists episodes_level_cell_end
    on episodes (level, cell_id, end_tick)"
   "create index if not exists episodes_level_p2_end
    on episodes (level, cell_p2, end_tick)"
   "create index if not exists episodes_level_p1_end
    on episodes (level, cell_p1, end_tick)"
   "create index if not exists episodes_level_state_action_end
    on episodes (level, state_id, action_or_option, end_tick)"
   "create index if not exists episodes_level_p1_salience_end
    on episodes (level, cell_p1, salience, end_tick)"
   "create table if not exists episodic_cue_bits (
      level integer not null,
      bit_id integer not null,
      ep_id text not null,
      primary key (level, bit_id, ep_id))"
   "create index if not exists episodic_cue_bits_ep
    on episodic_cue_bits (ep_id)"])

(def schema (into model-schema episodic-schema))

(defn- now-ms [] (System/currentTimeMillis))

(defn open
  "Open a sqlite store at `path` (a file, or \":memory:\")."
  [path]
  (let [uri (if (re-find #"^sqlite:" path) path (str "sqlite:" path))
        conn (jdbc/connection uri)]
    (when-not (= ":memory:" path)
      (jdbc/fetch conn ["pragma journal_mode=wal"]))
    (doseq [stmt schema] (jdbc/execute! conn stmt))
    {:conn conn :lock (Object.)}))

(defn close [{:keys [conn]}] (.close conn))

(defn- row->node [r]
  {:id (:id r) :level (long (:level r)) :links (:links r) :data (:data r)})

(defn sqlite-store
  "A ModelStore over an open store map from `open`."
  [{:keys [conn lock]}]
  (reify store/ModelStore
    (read-part [_ part]
      (locking lock
        (some-> (jdbc/fetch-one conn ["select value from model_parts where name = ?" (store/key-name part)])
                :value store/<-text)))
    (read-nodes [_ ids]
      (locking lock
        (if ids
          (into [] (mapcat (fn [chunk]
                             (map row->node
                                  (jdbc/fetch conn (into [(str "select * from model_nodes where id in ("
                                                                (str/join ", " (repeat (count chunk) "?")) ")")]
                                                         chunk)))))
                (partition-all 500 ids))
          (mapv row->node (jdbc/fetch conn ["select * from model_nodes"])))))
    (node-ids [_]
      (locking lock
        (mapv :id (jdbc/fetch conn ["select id from model_nodes"]))))
    (write! [_ parts rows deleted]
      (locking lock
        (jdbc/atomic conn
          (doseq [[part v] parts]
            (jdbc/execute! conn ["insert or replace into model_parts (name, value, saved_at) values (?, ?, ?)"
                                 (store/key-name part) (store/->text v) (now-ms)]))
          (doseq [{:keys [id level links data]} rows]
            (jdbc/execute! conn ["insert or replace into model_nodes (id, level, links, data) values (?, ?, ?, ?)"
                                 id (long (or level 0)) (or links "{}") data]))
          (doseq [id deleted]
            (jdbc/execute! conn ["delete from model_nodes where id = ?" id]))))
      nil)))
