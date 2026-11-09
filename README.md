Often when ML models are employed, they are treated as a black box mapping 
from input to output. When concepts like feature importance are employed, 
they usually consider the inputs' effect on the outputs directly. However, 
for a very simple ML model like a neural network with limited nodes in one 
layer, I believe the model parameters can be examined directly in light of 
the problem they're trying to solve.

**In this project, I demonstrate that for a simple game like blackjack 
with a small decision space, a 
very small neural network will not only learn the basic strategy, it will 
organize its hidden units and parameters in such a way that the strategy 
can be interpreted directly from them.**

_Note: I used Claude Code to help write and structure the code. This markdown 
and analysis was written entirely by me._

## Setup
### The Game
Blackjack as a game is very simple, and I make it even simpler here.
All the regular rules apply, except:
- Only hit/stand exist. No double down, split, surrender, or insurance.
- Naturals are discarded, not paid. *(Naturals provide no decision points
for the player and are not useful from a modeling perspective when training.)*
- Dealer stands on soft 17.

The result is a cleaner game with fewer decision points which maps to a cleaner training process.
The input vector describing the game is a 12-dimensional vector.
- Dimensions 1-10 are the dealer's upcard, one-hot encoded
- Dimension 11 is the player's hand total (pseudo-continuous)
- Dimension 12 is if the player's hand total is soft (includes an ace), one-hot encoded

This covers all the relevant information to make a decision.\*

\* *Note: The above statement assumes there's no value in observing the 
actual cards themselves, only their values, and no value in seeing the 
cards of others at the table (i.e., in 'counting cards').
For a sufficiently large number of decks, this is true.
I use 6 decks here which makes any information from the cards themselves 
statistically negligible. Some of the evaluation functions in use here
actually use infinite decks to make card counting completely irrelevant.*

### The Model
I'm using a Deep Q-Network with two actions (i.e., two nodes on the output layer).
The network maps the inputs above through one hidden layer to two Q-values:
$Q(stand)$ and $Q(hit)$.
These are the expected return of each action from that state.
The model plays greedily and simply chooses the action with the higher Q-value.

The model begins by playing mostly randomly to explore the state space.
Over the course of 100,000 episodes, it plays more and more toward its learned Q-values.

**Important note 1:** The model is never encoded with any strategy at all; 
it is forced to learn its Q-values only by playing the game and receiving 
rewards +1/0/-1 for winning/pushing/losing, respectively.

**Important note 2:** As important as parsimony is in modeling, it is of 
paramount importance here.
Because my final goal is ultimately to learn the strategy not from the 
model's playing but from its structure, extreme simplicity is desired.
There will be only one hidden layer, with as few hidden units as possible.

### Benchmarking Performance
I examine each strategy's performance via its net win rate:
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
Keep in mind that the house wins here only because of the player-can-bust-first asymmetry,
since natural blackjacks are not counted for player or dealer.
If the player used the same decision policy as the dealer,
agnostic to what card the dealer had, their win rate
would be $\approx -0.087$. This is the true (dis)advantage of being able to bust
before the dealer can. The $\approx 0.037$ difference in net win rate with basic strategy
is due to the ability to see what the dealer's upcard is.

### Model Training
Asdf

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

Holding softness and dealer upcard constant allows us to examine the threshold 
across the full range of inputs, which tells us what threshold each unit has 
learned to fire on. The small decision space of blackjack makes this possible.

ReLU activates at 0, so solving for $z_i=0$ gives a closed-form to determine the 
exact total threshold where each unit flips, per (unit, dealer rank, softness).
We will use this to try and determine strategy heuristics later.

### Results

