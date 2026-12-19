## Summary

Often when ML models are employed, they are treated as a black box mapping 
from input to output. When concepts like feature importance are employed, 
they usually consider the inputs' effects on the outputs indirectly,
and cannot truly isolate them from each other. However, 
for a very simple ML model like a neural network with limited nodes in one 
layer, I believe the model parameters can be examined directly in light of 
the problem they're trying to solve.

**In this project, I demonstrate that for a simple game like blackjack 
with a small decision space, a 
very small neural network will not only learn the basic strategy, it can
naturally organize its hidden units and parameters in such a way 
that the strategy can be interpreted directly from them.**

![summary hero](figures/hero.png)

_Note: I used Claude Code to help write and structure the code. This Markdown 
and its analysis was written entirely by me._

## Setup
### The Game
Blackjack as a game is very simple, and I make it even simpler here.
All the regular rules apply, except:
- Only hit/stand exist. No double down, split, surrender, or insurance.
- Naturals are discarded, not paid. *(Naturals provide no decision points
for the player and are not useful from a modeling perspective when training.)*
- Dealer stands on soft 17.

The result is a cleaner game with fewer decision points 
which maps to a cleaner training process.
The input space describing the game is a 12-dimensional vector:
- Dimensions 1-10 are the dealer's upcard, one-hot encoded
- Dimension 11 is the player's hand total (pseudo-continuous)
- Dimension 12 is if the player's hand total is soft 
(includes an ace), one-hot encoded

This covers all the relevant information to make a decision.\*

\* _Note: The above statement assumes there's no value in observing the 
actual cards themselves, only their values, and no value in seeing the 
cards of others at the table (i.e., in 'counting cards').
For a sufficiently large number of decks, this is true.
I use 6 decks here which makes any information from the cards themselves 
statistically negligible. Some of the evaluation functions in use here
actually use infinite decks to make card counting completely irrelevant._

### Model Training
I'm using a Deep Q-Network with two actions (i.e., two nodes on 
the output layer).
The network maps the inputs above through one hidden layer to two Q-values:
$Q(stand)$ and $Q(hit)$.
These are the expected return of each action from that state.
_(On occasion I take one minus the other to encode both values into a single
number, where helpful.)_

**Important note 1:** The model is never encoded with any strategy at all; 
it is forced to learn its Q-values only by playing the game as detailed below.

**Important note 2:** As important as parsimony is in modeling, it is of 
paramount importance here.
Because my final goal is ultimately to learn the strategy not from the 
model's playing but from its structure, extreme simplicity is desired.
There will be only one hidden layer, with as few hidden units as possible.

Deep Q learning is a kind of reinforcement learning that propagates rewards
back through the chain of decisions that lead to them.
I give the model a reward of +1 for winning, of 0 for pushing, and
of -1 for losing a hand to the dealer.
But the only decisions that concretely link to rewards are the last ones
in a chain of decisions, and the model needs to know how to respond to decision
points that won't end the hand.

Reinforcement learning allows us to take the final reward and push it back 
through the chain of decisions, so that even early decisions can
be evaluated in light of final outcomes.

The model is randomly initiated (to a set seed) and then plays up to 200,000
hands of blackjack against a dealer. At the beginning of this training,
its play is 100% random, which allows it to explore the state 
space and generate lots of examples, both good and bad.
By the 100,000th hand, however, its play is 99% "greedy", meaning it is 
relying on its own calculation and choosing whichever of "hit" or "stand" looks
the best to it at that moment.

As it plays, it keeps a running memory of the last 10,000 decisions it made,
structured as pairs that include 1) the situation it started in, 2) the action
it took, 3) what reward it received, and 4) the resulting situation after 
its action. After each decision, it samples 64 of the decisions in its memory,
and uses those to adjust its weights using an Adam optimizer with a learning
rate that starts at 0.001 and decays to 0.0001 during training.

One problem that can arise with this kind of reinforcement 
learning is the model
"chasing its own tail", if it uses an example it just saw to calibrate its
treatment of that situation in the future; in order to mitigate this problem,
I save a copy of the model every 1,000 decisions, and use that frozen copy
to establish the targets for the next 1,000 calibration sessions, so the model
isn't chasing a moving target.
Over time, the true rewards at the end of the hand will propagate backward
through the decision chain, and the model should learn how early decisions
map to late-hand wins or losses.

Finally, I run a checkpoint on models every 5,000 hands, and save a snapshot.
The final model is the best snapshot taken over the training hands.


### Benchmarking Performance
I examine each model or strategy's performance via its net win rate:
$$\text{net}=\frac{\text{wins - losses}}{\text{total hands}}$$
In order to get a feel for what might be a successful strategy, 
I calculated the net of a strategy that randomly decides to hit or stand, 
in opposition to the below basic casino strategy:

**Soft totals** (hand contains an ace counted as 11):
  - Soft 19+: always stand
  - Soft 18: stand if dealer shows 2–8; hit if dealer shows 9, 10, or Ace
  - Soft 17 and below: always hit

**Hard totals**:
  - 17+: always stand
  - 13–16: stand if dealer shows 2–6 (dealer "bust cards"); hit if dealer shows 7–Ace
  - 12: stand only if dealer shows 4–6; hit otherwise (including 2, 3)
  - 11 and below: always hit

I simulated 200,000 hands for each strategy to anchor our expectation of 
the difference between random and informed play:
- Random net: $-0.40$
  - 95% CI: $[-0.4058, -0.3980]$
- Basic strategy net: $-0.05$
  - 95% CI: $[-0.0562, -0.0479]$

While both are still negative (the house always wins), there is a statistically 
significant advantage to some basic strategy.
(Of course there is, but it's nice to see.)

#### A Quick Aside on Dealer Asymmetry
Keep in mind that the house wins here only because of the 
player-can-bust-first asymmetry,
since natural blackjacks are not counted for player or dealer.
If the player used the same decision policy as the dealer,
agnostic to what card the dealer had, their win rate
would be $\approx -0.087$. This is the true disadvantage of being able to bust
before the dealer can. The $\approx 0.037$ 
difference in net win rate between this 
and the basic strategy is due to the ability to see what the dealer's 
upcard is, the only mitigating factor against the player's disadvantage.


## Interpretation
### Framework
Keep in mind that 10 of the model's 12 input variables are related to the 
dealer's upcard; since they are one-hot encoded, only one of these features
will be non-zero at any given time.
Because the only continuous input is $\textrm{total}/21$ and the dealer 
card/softness inputs are 
binary, each hidden unit $i$'s pre-activation is exactly affine in total _for 
a fixed dealer rank_ $r$:

$$z_{i,r} = 
w^{total}_i · (\textrm{total}/21)  + 
w^{soft}_i·\textrm{is_soft} + 
w^{dealer, r}_i + 
b_i$$

Why does this matter? 
Holding softness and dealer upcard constant locks down 11 of the 12 dimensions
of the input vector, and allows us to examine the activation threshold over
just a single variable, player total, which tells us what threshold 
each unit has learned to fire on. 
The small decision space of blackjack makes this possible.

ReLU activates at 0, so solving for $z_i=0$ gives a closed-form to determine the 
exact total threshold where each unit flips, per (unit, dealer rank, softness) 
grouping.
We will use this to try and determine strategy heuristics later.

$$\textrm{total}=
[z_{i.r}-b_i-w_i^{dealer,r}-
w_i^{soft}·\textrm{is_soft}]
·\frac{21}{w_i^{total}}$$

### Results
My constraint of parsimony was rewarded almost immediately.
We will look at three trained models here, all with only a single layer,
with 3, 4, and 6 hidden units each.
The only thing "deep" or non-linear about this structure
is just the non-linear activation function on each unit,
and as we will see, this is the exact mechanism that both gives the model
its power and its interpretability.

First, let's look at the learned strategy of each model:

![Heatmap strategy](figures/strategy_heatmaps.png)\

Each model's goal is to replicate the black line, which represents the
actual basic strategy decision point at which hitting should become standing,
per each row (dealer upcard), per player hard/soft total.
Ideally, boxes on the left of the line should be red (hit advantage)
and boxes on the right of the line should be blue (stand advantage).
Even with only three hidden units, the model learns the strategy 
extremely well, only misclassifying a handful of on-the-fence decisions.

The basic strategy's EV is around -0.0515. Each model is close behind it:

**Best EV (net) per model:**
- 3 hidden units: **-0.0542**
- 4 hidden units: **-0.0525**
- 6 hidden units: **-0.0518**

We will focus on the 3-hidden unit model ("h3") from here on out, because it
performs well and will aid us in our quest for parsimonious model
parameters. Its worst mistakes are standing on a hard 16 against
dealer 7, 8, and 9, which can _just_ be seen from the above heatmap.

Reading a neural network's parameters is a more complicated task than
reading off a linear regression's $\beta$. The point in our earlier
algebra was to use the affine structure of the network to avoid having
to look at $p\times h + h$ terms, which would typically be required
(number of input terms times a weight for each node plus a bias 
for each node.)

When we do this, we read off the activation points directly, and 
notice which direction (hit/stand) they point to:

![thresholds](figures/units_qnet_h3_2_thresholds.png)

Units 1 and 2 create an intuitive, almost dealer-invariant 
strategy--for a hard total, they
push the model to stand around a player total of 10/11, and they really push
the model to stand around 16/17. Additionally, they highlight the dealer
danger zone, when the dealer has anywhere from a 7 to an A, and push to hit
more at those points. For soft totals, they encode the "stand at 17" rule
fairly cleanly. These results are fascinating to me, because _no constraint on
the units was added_, so this strategy is actually learned by the units.

#### An Example of the Weights in Action
The above chart shows all the rules, but all at once, and in the abstract.
Let's consider two situations, both built on the same player total (hard 14).
Each unit on its own either pushes or pulls to or from standing or hitting.
Because the result is linear in the node outputs, we can break down
each unit's contribution based on dealer total:

![waterfall](figures/explain_waterfall.png)

#### Unit 0: Dealer Danger
Units 1 and 2 are easy to interpret, and related as a two-stage buffer system
slowing down the baseline "hit" inclination of the model. But Unit 0
does something very interesting as well--regardless of the player's total,
it identifies when the dealer's hand is least likely statistically to bust,
and it is a stark and clean separation:

![unit 0 dealer danger](figures/explain_dealer_danger.png)

## Conclusion
There's more to say here, and more to explore, but this is a promising
first pass into an interesting and unique niche of neural networks.