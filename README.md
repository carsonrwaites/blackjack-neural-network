Often when ML models are employed, they are treated as a black box mapping from input to output.
When concepts like feature importance are employed, they usually consider the inputs' effect on the outputs directly.
However, for a very simple ML model like a neural network with limited nodes in one layer, I believe the model parameters can be examined directly in light of the problem they're trying to solve.

**In this project, I demonstrate that for a simple game like blackjack, a very small neural network will not only learn the basic strategy, it will organize its hidden units and parameters in such a way that the strategy can be interpreted directly from them.**

_Note: I used Claude Code to help write and structure the code. This markdown and analysis was written entirely by me._

## Setup
### The Game
Blackjack as a game is very simple, and I make it even simpler here.
All the regular rules apply, except:
- Only hit/stand exist. No double down, split, surrender, or insurance.
- Naturals are discarded, not paid.
- Dealer stands on soft 17.

The result is a cleaner game with fewer decision points which maps to a cleaner training process.
The input vector describing the game is a 12-dimensional vector.
- Dimensions 1-10 are the dealer's upcard, one-hot encoded
- Dimension 11 is the player's hand total (pseudo-continuous)
- Dimension 12 is if the player's hand total is soft (includes an ace), one-hot encoded

This covers all the relevant information to make a decision.*

\* *Note: The above statement assumes there's no value in observing the actual cards themselves, only their values, and no value in seeing the cards of others at the table.
For a sufficiently large number of decks, this is true.
I use 6 decks here which makes any information from the cards themselves negligible (from a card-counting perspective).*

### The Model
I'm using a Deep Q-Network with two actions (i.e., two nodes on the output layer).
The network maps the inputs above through one hidden layer to two Q-values: $Q(stand)$ and $Q(hit)$.
These are the expected return of each action from that state.
The model plays greedily and simply chooses the action with the higher Q-value.

The model begins by playing mostly randomly to explore the state space.
Over the course of 100,000 episodes, it plays more and more toward its learned Q-values.

**Important note 1:** The model is never encoded with any strategy at all; it is forced to learn its Q-values only by playing the game and receiving rewards +1/0/-1 for winning/pushing/losing, respectively.

**Important note 2:** As important as parsimony is in modeling, it is of paramount importance here.
Because my final goal is ultimately to learn the strategy not from the model's playing but from its structure, extreme simplicity is desired.
There will be only one hidden layer, with as few hidden units as possible.

### Benchmarking Performance
I examine each strategy's performance via its net win rate:
$$\text{net}=\frac{\text{wins - losses}}{\text{total hands}}$$
In order to get a feel for what might be a successful strategy, I calculated the net of a strategy that randomly decides to hit or stand, in opposition to the below basic casino strategy:

**Soft totals** (hand contains an ace counted as 11):
  - Soft 19+: always stand
  - Soft 18: stand if dealer shows 2–8; hit if dealer shows 9, 10, or Ace
  - Soft 17 and below: always hit

**Hard totals**:
  - 17+: always stand
  - 13–16: stand if dealer shows 2–6 (dealer "bust cards"); hit if dealer shows 7–Ace
  - 12: stand only if dealer shows 4–6; hit otherwise (including 2, 3)
  - 11 and below: always hit

I simulated 200,000 hands for each strategy to anchor our expectation of the difference between random and informed play:
- Random net: -0.40
  - 95% CI: [-0.4058, -0.3980]
- Basic strategy net: -0.05
  - 95% CI: [-0.0562, -0.0479]

While both are still negative (the house always wins), there is a statistically significant advantage to some basic strategy.
(Of course there is, but it's nice to see.)

### Model Training
Asdf

## Interpretation


Because the only continuous input is total/21 and the dealer/softness inputs are one-hot/binary, each hidden unit's pre-activation is exactly affine in total for a fixed dealer rank: z_i = 
  (w_total_i/21)·total + w_soft_i·is_soft + w_dealer_i[rank] + b_i. Plotting z_i vs. total (one line per dealer rank, hard/soft split) shows literally what each of the 4 units has learned to fire on — e.g. "unit 2 turns on above total≈13
  against weak dealer cards, later against strong ones."

Closed-form threshold reconstruction. Since it's affine, you can solve z_i=0 for the exact total threshold where each unit flips, per (unit, dealer rank, softness) — no sweep needed. That gives a literal number table you can put
  side-by-side with basic strategy's textbook thresholds (stand-17, hit-≤11, stand-12-vs-4-6, etc.) to see if the model rediscovered them.


Correlation
Result: Spearman r = -0.976, Pearson r = -0.877. That's about as clean a confirmation as you could ask for — a single ReLU, with only one shared slope across all 10 dealer cards, still nearly perfectly recovers the true dealer-danger ordering
  just from the crossover-point shifts.

  The one wrinkle we flagged earlier holds up in the numbers but turns out to be tiny: dealer 6 (bust 42.2%) sits at threshold 1.6 — essentially "never fire" — while 4 and 5 (bust 39.6%/41.6%) sit around 10.4-10.8, both well above 2 (35.4%) and
  3 (37.3%) which sit at 14.8/16.4. So the rank order isn't perfectly monotonic (4 and 5 land more "hit-friendly" than their bust rates alone would predict), but the deviation is small relative to the overall spread, which is why the
  correlation still comes out at -0.98. Given a single unit can't fit a nonlinear relationship exactly, this looks like it found about as good a compromise fit as one straight line can offer.

  This is a solid empirical anchor for the "one unit really can capture dealer danger" claim.