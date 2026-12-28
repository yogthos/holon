# Senses that go by each other (#182.5, blockers a and b of #236)

## What is wrong now
1. What several senses of a place tell is one joint look. With one sense gone for good no joint look is ever whole, so the place learns nothing.
2. The price of a new pair is charged for the joint look, but what only one sense tells shares that price: sums up to 1.035.
3. Senses of the agent are factors by themselves: three copies count three times.
4. While an own sense is missing, what it was foretold to show is not carried on (H9, H10).

## Proposal: no joint looks; each sense is a factor, and what it goes by is learned
P(all that is told | place, before, signal) = product over the senses that told something, in a fixed order, of
  P(v_k | ..) = sum over e of w_k(e) P_e(v_k)
with these ways e that sense k may go by:
- the place: rows [v_k signal had] of that place, as now
- another sense j that comes before it in the order and told something: one table v_j -> v_k for all places
- both: rows of the place that have v_j too (this is what a joint look says)
w_k(e) starts from a prior that says what it takes to name e, and goes by how well e foretold v_k so far (additive nats in the guess, so it can be taken back).

What follows by construction:
- each factor sums to one, so all does, with any senses missing. Nothing is clamped or scaled.
- a missing sense has no factor and is not counted; the others go on learning. If j is missing, e = j is left out of k's sum and w is taken among the rest.
- a copy costs the prior of naming e and its table, and then nothing more: 17 nats in 150 steps with four looks in the toy model below, less if tables learn how sharp they are. A shuffled copy goes by the place or by nothing, and never pays.
- "two of three go together", "right half of the time": mixtures, no single number.
- the same for the agent's senses.
- if a sense is missing, its value is a supposition of the guess with its chances (as for a place in the dark), and what goes by it sums over that.
- goes away: joint numbering (`as-one`, `in-part`, `:ids`, `:parts`, `new-together`), the search over views stays only for whose a sense is.

Senses that fail together: whether a sense is wrong goes by whether another one is, by the same sum.
Within one sense the same over inputs, each with a few candidates only; its own tranche, with the 24/29-nat cases and raw input as control.

## Tests first
sums exactly one (enumerated) with 1..3 senses, each missing in turn, after a part, own and place; learning goes on with one sense gone for good and now and then;
copied x2 x5 x20 against single, within a few nats and as sure as one; shuffled copies no gain; two of three together; H9, H10; two senses wrong at once;
all of that in rooms and in algebra; single-sense walks bit for bit as before.

## Toy model ($N/proto/factored.py: 6 places, 4 looks, 15 % noise that copies share, 150 steps learned, 12 seeds)
log loss of the right place by the looks alone, each sense alone -> mixture (one sense: .982)
copied x2 1.236 -> .982, x5 2.419 -> .982, x10 4.446 -> .982; half copied x5 1.350 -> .962; shuffled x5 1.123 -> .989;
two that tell different things .529 -> .528; two of three together .739 -> .528; first sense gone for good .529 -> .528; now and then .588 -> .545.
All that may be told adds up to 1 to 12 digits in each.

## Sensations that may be one look or another (soft likelihoods)
Same factor, one more sum: P(sensation_k | ..) = sum over looks v of P(sensation_k | v) sum over e of w_k(e) P_e(v), with v from `looks/doubts` (those within `far`) and :other.
A guess holds which v it took (`:as {[moment sense] v}`), so rows, `last` and filing go by the guess and not by the trail. With one candidate, the usual case, nothing changes.
Bad looks are one more v: told by nothing that is there. So `so-or-not` becomes a case of this and goes.
So I would build soft readings with the factors and not before: done on the joint look they would be thrown away.
