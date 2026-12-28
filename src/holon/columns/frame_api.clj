(ns holon.columns.frame-api
  "The world as frames and nothing else (#166). A room, a called function, the
  statements that rules lead to, what stands somewhere: each is a frame, and
  nothing here asks which of them it is. What is known is

  - frames, all in one `:memory`, a frame being {place what-is-there}. A place is
    where it lies on the grid of the frame;
  - what is at a place and comes of signals there, {[look signal] {outcome
    times}} (`place-rules`);
  - which frame stands there, and how it lies: what is at one place behaves as
    what is at others, and is the same frame then, wherever it stands;
  - where signals lead. Each outcome is a place: a look is the place of the frame
    that stands here which shows it, `:step` the one the grid foresees, `[:to
    frame place]` any other. A frame that stands somewhere is only told that the
    agent was gone, `:out`, and not where to: the next one like it may lead
    somewhere else.

  A piece of a way only tells what it found at a place, and how it left it. That
  it came back shows once it is known where all pieces are filed (`counted`).

  One question decides everything: to which frame does this piece belong, and how
  does it lie there, that it is least surprising, or is it a new one (`filed`). It
  is asked of what was met on a way and of what is at a place, by the same
  functions.

  A frame may lie in another one at several of its places, as a table does in a
  hall, and more than one at the same place, as a tray that is half on the table.
  That is not kept anywhere, it follows from what both show (`lying`), and tells
  what to expect at places that were not seen yet. What several tell of a place
  they tell together (`composition`).

  A signal may do something at a place where the agent is not, and what it does
  may depend on what another place shows. That such places have to do with each
  other is all that is kept, `:ties`. What it did is learned as all else is, by what
  the agent saw: what that place showed before, and what it shows when the agent
  comes back (`found-now`). Until then each look that it may show by now is believed
  (`by-now`), and none of that counts for anything that is known.

  A signal may bring something besides, as a meal, or the end of all. That is one more
  outcome of it, at the place where it was given, and nothing here asks what it is good for
  (`bringing`). If nobody saw where the signal led that is all there is to tell (`cut-off`).

  Where a signal leads into another frame, one piece ends and the next begins.
  The way there names the piece that began and where, not the frame, so it stays
  true when that piece is filed elsewhere (`resolved`).

  Where the agent is, is a guess, and what tells two places apart that look the
  same comes later, when the right guess may be gone. So a visit is read again now
  and then by what followed (`read-again`). That is one more guess, for the same
  prices as all others."
  (:require [holon.columns.frame-filing :as filing]
            [holon.columns.frame-generative :as generative]
            [holon.columns.frame-memory :as memory]))

(def nothing memory/nothing)
(def carried "How likely each of the senses tells of the agent itself and not of the place where it is." filing/carried)
(def observe-transition "Learns from what was sensed after a signal, {:signal s :shows {sense sensed} :agent {sense sensed} :outcome {what value}}." filing/observe-transition)
(def observe "`signal` led to `sensed`." filing/observe)
(def in-thought "The state to think ahead from." generative/in-thought)
(def place-ref "What a place is called now, that is told by any moment there or by an earlier name." generative/place-ref)
(def cells "Which place each number is of now, `:cell->key` {number [frame at]}, the other way round `:key->cell`, and which are one with an older one, `:merged` {number older}, by a `reading` of the `place-belief` or by the likeliest." generative/cells)
(def own-senses "Which senses tell of the agent itself and not of the place, by a `reading` of the `place-belief`." generative/own-senses)
(def explanations "The ways to explain what was sensed, the likeliest first, [{:own :ties :weight :asked} ..]: which senses tell of the agent itself, its `:own`, and which places have to do with each other, `:ties` #{[kind signal place there] ..}." generative/explanations)
(def steps "What came at some moments, as that is known now by a `:reading` of the `place-belief`, or by the likeliest one, [{:moment :from :shown :given :signal :to :shows} ..]: from which place the signal led to which, what the place and the agent showed when it came, {sense look}, and what they showed then, with what else it brought, `:outcome` {what value}, if that was told." generative/steps)
(def feature-rules "What signals change at a place that is told by its name (`place-ref`), or by a moment there, and of the agent there, [{:kind :feature :rule-id :signal :guard :effects :weight :readings} ..], the likeliest first." generative/feature-rules)
(def guarded-links "Where signals lead from a place that is told by its name, and what the agent has to have for that, as `feature-rules` but with the place that it leads `:to`." generative/guarded-links)
(def outcome-rules "What signals bring at a place that is told by its name, and what the agent has to have for that, as `feature-rules` but with `:brings` {what value}." generative/outcome-rules)
(def belief-keys "What it takes of a hypothesis to ask what comes next (`generative-step`)." generative/belief-keys)
(def place-belief "Where the agent may be, [{:place :weight :reading :features :overlay} ..], the weights adding up to one." generative/place-belief)
(def generative-step "What comes of a signal by a `belief` where the agent is (`place-belief`), and what is known." generative/generative-step)
(def available-links "Where signals lead from where a hypothesis has the agent, by what is shown there then and what the agent has, {[signal place] how-likely}." generative/available-links)
(def expected "What will most likely be sensed after the signal, nil if that is something never met there: by the only sense there is, or {sense sensation}." generative/expected)
(def outline "How many places each frame has, if it has more than one." generative/outline)
(def shows "What each frame shows where the agent has been, #{sensed ..} for each." generative/shows)
(def rulesets "The rules of each frame that the agent has been in, {id ruleset}." generative/rulesets)
(def grids "The grid of each frame that the agent has been in, {id {signal how far it leads}}." generative/grids)
(def links "What leads from one place to another that no step leads to." generative/links)
(def parts "Which frames lie in one another, and how: each as a `:frame`, the `:part` of it that is a frame as well, the place `:at` of the frame where the part has its origin, and how `:likely` that is, give or take what is `:left-out`." generative/parts)
(def ways "The map as it leads: where the agent is, `:here`, and `:ways` [[from signal to] ..], one for each row that has it, by a step or by a link." generative/ways)
