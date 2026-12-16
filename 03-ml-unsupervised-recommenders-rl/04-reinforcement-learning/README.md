# 03-04: Reinforcement Learning — from Value Iteration to DQN

> No labels at all this time: an agent acts, the world responds with rewards, and the agent
> has to work out which actions lead to good outcomes. You start with the course's tiny
> Mars-rover world, where you can compute everything by hand, and build up through
> stochastic gridworlds with value iteration, policy iteration and Q-learning. Then you write
> a CartPole physics simulator from the equations of motion and train a deep Q-network on it
> with your own `nn_basic`, experience replay and a target network. As a stretch you build a
> small lunar lander and land it.

**Syllabus coverage:** ML 3, module 3 (rewards, return, policies, state-action values, Bellman
equation, stochastic environments, continuous state spaces, deep Q-learning, ε-greedy,
mini-batches, soft updates) · **Prerequisites:** 01-01 (`rng`, `plot`), 01-02 (`matrix`,
Gaussian elimination), 02-01 (`nn_basic`), 03-02 (`nn_basic` extensions and `adam_step`)
· **Dataset:** none; all environments are synthetic and written by you · **New in core/:**
`rl` (environment interface, tabular MDP solvers, replay buffer, ε-greedy helpers); `rng`
extended (discrete-distribution sampling); `nn_basic` extended (parameter copy, soft
update, Huber loss) · **Estimated time:** 2–3 weeks of evenings (~30–40 h; Part D adds
1–2 weeks) · **Core path:** ~30 h (all steps except 7, 8 and Part D); full: ~55 h

## What you will learn

- The vocabulary of RL: state, action, reward, return, discount factor $\gamma$, policy,
  terminal state, Markov decision process (MDP).
- The state-action value function $Q(s,a)$ and the Bellman equation, and how to solve it
  exactly when the model is known (value iteration, policy iteration).
- How randomness in the environment changes the objective to *expected* return.
- Learning $Q$ from samples without knowing the model (tabular Q-learning) and the
  exploration/exploitation trade-off (ε-greedy).
- Why continuous states need function approximation, and how a deep Q-network (DQN) is
  trained: experience replay, target networks, soft updates, mini-batches.
- How unstable deep RL is in practice, and how to measure it honestly.

## Background

### Return, policy and the Mars rover

The course's running example: a rover on a line of 6 states. States 1 and 6 are terminal,
with rewards 100 and 40; states 2–5 give reward 0. In every non-terminal state the rover can
go left or right. Starting in state $s_0$ and visiting $s_0, s_1, s_2, \dots$, the
**return** (course convention: you collect the reward of the state you are in) is

$$G = R(s_0) + \gamma R(s_1) + \gamma^2 R(s_2) + \cdots,\qquad 0 \le \gamma \le 1 .$$

The **discount factor** $\gamma$ makes the agent impatient: rewards sooner are worth more. A
**policy** $\pi(s)$ maps states to actions. The goal of RL is a policy that maximizes the
return.

### State-action value function and the Bellman equation

$Q(s,a)$ is the return if you start in state $s$, take action $a$ once, and then behave
optimally afterwards. If you know $Q$, the optimal policy is
$\pi(s) = \arg\max_a Q(s,a)$, and the best possible return from $s$ is $\max_a Q(s,a)$. The
**Bellman equation** for a deterministic environment where $a$ takes you from $s$ to $s'$:

$$Q(s,a) = R(s) + \gamma \max_{a'} Q(s',a') ,\qquad Q(s,a) = R(s) \text{ for terminal } s.$$

**Exercise (derive):** with $\gamma = 0.5$, compute $Q(s,\leftarrow)$ and $Q(s,\rightarrow)$
for states 2–5 of the rover by hand (work outwards from the terminals), and write down the
optimal policy. Then redo it for $\gamma = 0.9$.

<details><summary>Check your derivation</summary>

With $\gamma = 0.5$:

| State | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- |
| $Q(s,\leftarrow)$ | 50 | 25 | 12.5 | 6.25 |
| $Q(s,\rightarrow)$ | 12.5 | 6.25 | 10 | 20 |

Policy: left, left, left, right. With $\gamma = 0.9$ the 100 reward is worth chasing from
everywhere and the policy becomes left in all four states (e.g. $Q(5,\leftarrow) = 65.61$
versus $Q(5,\rightarrow) = 36$).
</details>

### Stochastic environments

If the rover sometimes slips (with probability $p$ it moves the opposite way), the return is a
random variable and you maximize its **expected value**:

$$Q(s,a) = R(s) + \gamma\, \mathbb{E}_{s'\sim P(\cdot\mid s,a)}\left[\max_{a'} Q(s',a')\right] = R(s) + \gamma \sum_{s'} P(s'\mid s,a)\max_{a'}Q(s',a').$$

**Value iteration** turns this equation into an update: start with $Q = 0$ and apply the
right-hand side repeatedly. For $\gamma < 1$ it is a contraction, so it converges to the
unique fixed point from any start.

**Exercise (derive):** show that the Bellman update $\mathcal{T}$ satisfies
$\lVert\mathcal{T}Q_1 - \mathcal{T}Q_2\rVert_\infty \le \gamma\lVert Q_1 - Q_2\rVert_\infty$.
Use it to bound the number of iterations needed to get within $\delta$ of $Q^*$.

<details><summary>Check your derivation</summary>

$|\max_{a'}Q_1(s',a') - \max_{a'}Q_2(s',a')| \le \max_{a'}|Q_1(s',a') - Q_2(s',a')| \le \lVert Q_1 - Q_2\rVert_\infty$,
and an expectation of quantities bounded by $c$ is bounded by $c$; the $R(s)$ terms cancel.
So after $k$ iterations from $Q_0 = 0$ the error is at most
$\gamma^k\lVert Q^*\rVert_\infty$, and $k \ge \log(\delta/\lVert Q^*\rVert_\infty)/\log\gamma$ suffices.
</details>

**Policy iteration** alternates: (1) *evaluate* the current policy exactly by solving the
linear system $V = R + \gamma P_\pi V$, i.e. $(I - \gamma P_\pi)V = R$, with your Gaussian
elimination from 01-02; (2) *improve* it by acting greedily with respect to $V$. It usually
converges in a handful of iterations.

### Learning from samples: Q-learning

Without a model of $P$, you can still estimate $Q$ from experienced transitions
$(s, a, r, s')$:

$$Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\right] .$$

The bracket is the **temporal-difference (TD) error**; $y = r + \gamma\max_{a'}Q(s',a')$ is
the **TD target** (just $r$ if $s'$ is terminal). To explore, act **ε-greedily**: with
probability $\varepsilon$ pick a random action, otherwise the greedy one. Start with a large
$\varepsilon$ and decay it.

Note the reward convention: Sutton & Barto (and most code) attach the reward to the
*transition* ($r$ is returned by the step). The course attaches it to the *state*. The two
are a bookkeeping shift of each other. In this project the model-based solvers (Parts A, B)
use the course convention, and anything that samples transitions uses the transition
convention.

### Continuous states and deep Q-networks

CartPole's state is $(x, \dot x, \theta, \dot\theta) \in \mathbb{R}^4$: no table can hold it.
The course's approach (following Mnih et al., 2015) is to approximate $Q(s,\cdot)$ with a
neural network that takes $s$ and outputs one Q-value per action. Training it as a
regression on TD targets is unstable for two reasons, each with a fix:

- **Consecutive samples are highly correlated.** Store transitions in a **replay buffer**
  (the last $N$ transitions) and train on random **mini-batches** from it.
- **The target moves with every update** (it is computed with the same network). Keep a
  **target network** $\hat Q$ with weights $w^-$ to compute $y$, and move it slowly:
  **soft update** $w^- \leftarrow \tau w + (1-\tau)w^-$ with small $\tau$ (e.g. 0.001–0.01),
  or copy $w$ every $C$ steps.

The loss for a mini-batch is $\frac{1}{B}\sum_b \left(y_b - Q(s_b, a_b; w)\right)^2$ with
$y_b = r_b + \gamma(1 - \text{done}_b)\max_{a'}\hat Q(s'_b, a'; w^-)$.

**Exercise (derive):** compute the gradient of this loss with respect to the network's
*output layer* for one example. Which output entries receive a gradient? What changes with
the Huber loss (quadratic for $|e| \le 1$, linear beyond)?

<details><summary>Check your derivation</summary>

Only the output for the action actually taken, $a_b$, appears in the loss. With
$e_b = Q(s_b, a_b) - y_b$, the gradient is $\frac{2}{B}e_b$ (or $\frac1B e_b$ with a ½ in
the loss) at position $(b, a_b)$ and **zero** for all other actions. $y_b$ is treated as a
constant: no gradient flows into the target network. With Huber loss the gradient is
$\frac1B\operatorname{clip}(e_b, -1, 1)$, which bounds the size of updates when TD errors
are large.
</details>

### CartPole dynamics

A pole hinged on a cart that moves on a frictionless track; you push the cart left or right
with a force of ±10 N. Standard parameters (Barto, Sutton & Anderson, 1983): $g = 9.8$,
cart mass $m_c = 1.0$, pole mass $m_p = 0.1$, pole **half**-length $l = 0.5$, uniform rod
(moment of inertia about its centre $m_p l^2/3$).

**Exercise (derive):** write the Lagrangian of the cart-pole (cart position $x$, pole angle
$\theta$ from vertical) and derive $\ddot\theta$ and $\ddot x$ as functions of the state and
force $F$, without friction. Florian (2007) points out that the friction terms in the
original paper are wrong. You can ignore friction, but compare your result with his paper.

<details><summary>Check your derivation</summary>

With $M = m_c + m_p$ and the sign convention used in most implementations:

$$\ddot\theta = \frac{g\sin\theta - \cos\theta\,\dfrac{F + m_p l\dot\theta^2\sin\theta}{M}}{l\left(\dfrac43 - \dfrac{m_p\cos^2\theta}{M}\right)},\qquad \ddot x = \frac{F + m_p l\left(\dot\theta^2\sin\theta - \ddot\theta\cos\theta\right)}{M}.$$

Integrate with explicit Euler and $\tau = 0.02$ s:
$x \mathrel{+}= \tau\dot x$, $\dot x \mathrel{+}= \tau\ddot x$, $\theta \mathrel{+}= \tau\dot\theta$,
$\dot\theta \mathrel{+}= \tau\ddot\theta$ (using the old velocities for the positions).
</details>

The episode starts with all four state variables uniform in $[-0.05, 0.05]$, gives +1
reward per step, and ends when $|\theta| > 12°$ or $|x| > 2.4$ (**terminated**) or after 500
steps (**truncated**).

## The data

There is no dataset. You write every environment, so correctness of the environments is
your responsibility. Each part starts with tests that pin down the environment before any
learning happens:

- **Mars rover:** 6 states in a line, terminal rewards 100 (state 1) and 40 (state 6).
- **4×3 gridworld** (Russell & Norvig, *AIMA*, Chapter 17): a wall at (2,2), terminals +1
  at (4,3) and −1 at (4,2), reward −0.04 in every other state, $\gamma = 1$. Each move goes
  in the intended direction with probability 0.8 and at right angles to it with probability
  0.1 each; bumping into a wall or the edge leaves you in place.
- **Cliff walking** (Sutton & Barto, Example 6.6): a 4×12 grid, start bottom-left, goal
  bottom-right, the cells between them on the bottom row are a cliff (reward −100 and back
  to start), −1 per step otherwise.
- **CartPole**, and optionally a **lunar-lander-lite** (Part D).

## Step-by-step

**Part A — Deterministic MDPs**

### Step 1: The `rl` module: tabular MDPs

**Goal:** a representation that every model-based solver can share.

```cpp
struct Transition { double p; int next; };
struct TabularMDP {
    int n_states, n_actions;
    std::vector<double> reward;                         // R(s), course convention
    std::vector<bool> terminal;
    std::vector<std::vector<std::vector<Transition>>> P; // P[s][a] -> list
};
```

Build the Mars rover as a `TabularMDP` (deterministic: one transition with $p = 1$). Add a
validator: probabilities in each `P[s][a]` sum to 1, next-state indices are in range.

✅ **Checkpoint:** the validator passes for the rover and fails for a hand-broken MDP.

### Step 2: Returns by hand and by code

**Goal:** make "return" concrete.

Write `episode_return(rewards, gamma)`. For the rover, compute the return of "always left"
and "always right" from every start state for $\gamma = 0.5$.

✅ **Checkpoint:** from state 4 with $\gamma = 0.5$: always left gives $0 + 0 + 0 + 0.125\cdot 100 = 12.5$;
always right gives $0 + 0 + 0.25\cdot 40 = 10$. These match the course's lecture tables.
`checks/03-04_mars_rover_q.txt` lists both returns for every start state (it numbers the
states 0–5, i.e. index 0 = course state 1; the file format is described in
`checks/README.md`).

### Step 3: Value iteration on Q

**Goal:** the Bellman equation as an algorithm.

Implement `value_iteration(mdp, gamma, tol)` returning the Q-table, the greedy policy and the
number of sweeps. Stop when the largest change in a sweep is below `tol`.

✅ **Checkpoint:** reproduces the $\gamma = 0.5$ table from the derivation exactly (it is
exact after a few sweeps here). Changing $\gamma$ to 0.9 flips state 5 to "left". Both
Q-tables are in `checks/03-04_mars_rover_q.txt`.

### Step 4: Explore the rover

**Goal:** intuition for $\gamma$ and rewards.

Sweep $\gamma$ from 0 to 1 and the right terminal reward from 0 to 100. For each pair, record
the policy. Render a "phase diagram" image with `plot`: one coloured cell per $(\gamma, R_6)$
pair, colour = number of states that go right.

✅ **Checkpoint:** with small $\gamma$ the rover goes to the nearest terminal; as $\gamma$ grows
or $R_6$ shrinks, more states go left. Write down one sentence explaining each boundary.

**Part B — Stochastic environments and learning from samples**

### Step 5: Misstep probability on the rover

**Goal:** expected return.

Add a misstep probability $p$ to the rover (with probability $p$ the rover moves in the
opposite direction). Extend `rng` with `sample_discrete(probs, rng)` and write a simulator
that rolls out the greedy policy from value iteration.

✅ **Checkpoint:** with $p = 0$ you recover Step 3. With $p = 0.1$ the optimal values
$\max_a Q(s,a)$ all drop a little (the course shows this), but the Q-value of a non-greedy
action can rise: $Q(2,\rightarrow)$ goes from 12.5 to 14.56 at $\gamma = 0.5$, because
slipping left now sometimes reaches the 100. Compare with the $p = 0.1$ tables in
`checks/03-04_mars_rover_q.txt`. The Monte-Carlo average return from state $s$ over 100k
rollouts matches $\max_a Q(s,a)$ to two or three significant digits.

### Step 6: The 4×3 gridworld

**Goal:** a classic with published answers.

Build the AIMA 4×3 world as a `TabularMDP`. AIMA writes cells as $(x, y)$ with $x = 1..4$
from left to right and $y = 1..3$ from bottom to top; the wall $(2,2)$ is not a state. Any
mapping to state ids works, but print values and policies laid out like the picture: a
3×4 array whose row 0 is the top row ($y = 3$) and whose column is $x - 1$, with the wall
cell written as 0. That is the layout of `checks/03-04_gridworld_4x3.txt` (policy codes there:
0 = up, 1 = right, 2 = down, 3 = left). Run value iteration with $\gamma = 1$. With $\gamma = 1$ the update is no longer a
contraction, but it still converges here because the negative living reward makes
wandering forever costly and the optimal policy reaches a terminal with probability 1. Add a
sweep cap anyway, and log the largest change per sweep.

✅ **Checkpoint:** the state values $V(s) = \max_a Q(s,a)$ match the utilities published in
AIMA to about three decimals (e.g. ≈ 0.705 for the bottom-left start, ≈ 0.388 for the
bottom-right corner). In the optimal policy the agent in the bottom row takes the long way
round on the left rather than passing next to the −1 square.

### Step 7: Policy iteration (optional)

**Goal:** a second exact method.

Implement policy evaluation by solving $(I - \gamma P_\pi)V = R$ with your 01-02 linear
solver (handle terminals by fixing $V(s) = R(s)$), then greedy improvement. With
$\gamma = 1$ the system is singular for a policy that never reaches a terminal (e.g. "always
walk into the wall"), so either start from a policy that does, or use $\gamma = 0.99$ for both
methods when comparing.

✅ **Checkpoint:** the same policy as value iteration in a handful of improvement steps
(often 3–6). Plot the number of iterations of each method in NOTES.md.

### Step 8: Render value heatmaps and policy arrows (optional)

**Goal:** a visualization you will use for every gridworld.

In `plot`, draw a grid of filled cells coloured by value (write a small linear
blue-white-red colour map), walls in black, terminals outlined, the value as text in each
cell, and an arrow for the greedy action. (A general heatmap helper arrives in 06-01; this
can become its first version.)

✅ **Checkpoint:** an image of the 4×3 world with values and arrows that you can check
against Step 6 at a glance. Re-render it for living rewards −0.01, −0.4 and −2 and describe
how the policy changes (from cautious detours to taking the shortcut to diving into −1).

### Step 9: Tabular Q-learning on the cliff

**Goal:** model-free learning and exploration.

Add an environment interface to `rl` that only exposes sampling:

```cpp
struct StepResult { std::vector<double> state; double reward; bool terminated, truncated; };
struct Env {
    virtual ~Env() = default;
    virtual std::vector<double> reset(Rng& rng) = 0;
    virtual StepResult step(int action, Rng& rng) = 0;
    virtual int num_actions() const = 0;
};
```

Implement cliff walking (state = cell index as a 1-element vector) and an
`epsilon_greedy(q_row, eps, rng)` helper. Run Q-learning with $\alpha = 0.5$,
$\varepsilon = 0.1$, $\gamma = 1$ for 500 episodes. Plot reward per episode (raw and a moving
average) and the learned greedy path.

✅ **Checkpoint:** the greedy path runs right along the edge of the cliff (the optimal path,
13 steps). The *online* reward per episode stays below −13 because ε-greedy exploration
occasionally walks off the cliff. Average 10+ seeds before comparing curves.

**Part C — Continuous states: CartPole and DQN**

### Step 10: CartPole environment and random baseline

**Goal:** a physics simulator you can trust.

Implement `CartPole : Env` with the equations from the derivation. Tests: with $\theta = 0$,
$\dot\theta = 0$ and $F = 0$ nothing moves; with a small positive $\theta$ and $F = 0$, $|\theta|$
grows; pushing right accelerates the cart right; the episode terminates at the exact
thresholds and truncates at 500. Compare single steps (accelerations, next state,
termination flag) with `checks/03-04_cartpole_step.txt`.

Then run 1000 episodes with a uniformly random policy.

✅ **Checkpoint:** the random policy lasts about 22 steps on average (median about 19, with a
long tail; over 1000 episodes your mean should land within about ±1 of that). A
hand-written rule such as "push in the direction the pole is falling" already does much
better: pushing by the sign of $\theta + \dot\theta$ lasts close to 500 steps on average,
while the sign of $\theta$ alone lasts only about 40. Record what you get.

### Step 11: Render episodes

**Goal:** see what the agent does.

Draw each step as a PPM frame: track, cart rectangle, pole as a thick line, step count as
text. Write `out/frames/ep_0000/frame_0000.ppm`, ... At $\tau = 0.02$ s the episode runs at
50 frames per second. Optional, outside your code:
`ffmpeg -framerate 50 -i frame_%04d.ppm cartpole.mp4`.

✅ **Checkpoint:** a random-policy episode visibly topples within about a second of
simulated time.

### Step 12: Replay buffer and `nn_basic` extensions

**Goal:** the DQN building blocks, each tested in isolation.

- `ReplayBuffer` in `rl`: fixed capacity ring buffer of
  $(s, a, r, s', \text{terminated})$; `sample(batch, rng)` uniformly with replacement.
- In `nn_basic`: copy all parameters from another network of the same shape;
  `soft_update(target, online, tau)`; a Huber-loss gradient helper. You already have
  `backward(upstream)` and Adam from 03-02.
- Linear and exponential ε schedules in `rl`.

✅ **Checkpoint:** buffer tests: size saturates at capacity, the oldest item is overwritten
first, sampled indices are uniform (chi-squared-ish check on a histogram). After
`soft_update` with $\tau = 1$ the target equals the online network; with $\tau = 0$ it is
unchanged.

### Step 13: DQN on CartPole

**Goal:** the course's deep RL algorithm, end to end.

Q-network 4 → 64 → 64 → 2 with ReLU and linear output; a target network copied from it.
Loop: act ε-greedily, store the transition, and every step (or every 4 steps, as in the
course's lab) sample a mini-batch of 64, compute targets with the target network, take one
Adam step on the taken-action outputs, and soft-update the target network.

Reasonable starting values (tune them): Adam lr $10^{-3}$, $\gamma = 0.99$, buffer
50,000, $\tau = 0.005$, ε from 1.0 decaying by ×0.995 per episode to 0.01, start learning
after 1,000 random steps. Scale inputs to roughly unit range (divide by typical magnitudes)
or not, and compare.

**Terminated vs truncated:** only *terminated* transitions get $y = r$. When an episode is cut
off at 500 steps, the pole was still up: bootstrap from $s'$ as usual.

✅ **Checkpoint:** your targets, TD errors, loss gradients (MSE and Huber) and soft update
match `checks/03-04_dqn_td_target.txt`. Then verify on a **tiny** case: with $\gamma = 0$
the network should learn
$Q(s,a) \approx 1$ for all states (the immediate reward). Then train. In a good run the
moving-average episode length climbs from ~20 to several hundred and episodes of 500 steps
appear within a few hundred episodes. Training to that point takes minutes, not hours,
because the network is tiny. Render a frame sequence of a 500-step episode.

### Step 14: Measure instability honestly

**Goal:** learn to report RL results.

Run DQN with 5 seeds. Plot each seed's 20-episode moving average on one chart, plus the mean
across seeds. Then evaluate each final network greedily ($\varepsilon = 0$) for 100 episodes.

✅ **Checkpoint:** the curves differ a lot between seeds. Some reach 500 and stay; some reach
it and then collapse ("catastrophic forgetting" after the buffer fills with only good
episodes); some learn slowly. This is normal for DQN. Keep the network that evaluates best
and save its weights (a simple binary dump; real serialization comes in 05-03).

**Part D (stretch, optional) — Lunar-lander-lite**

### Step 15: A 2-D lander environment (optional)

**Goal:** the course's final lab, rebuilt from scratch at small scale.

Write a rigid-body lander: position $(x, y)$, velocity, angle and angular velocity; gravity;
a main engine pushing along the body axis; two side engines producing torque and a small
lateral push; flat ground with a landing pad at $x = 0$; two legs whose contact you detect
geometrically. State (8-D, like the course): $x, y, \dot x, \dot y, \theta, \dot\theta$,
left leg contact, right leg contact. Actions: nothing, left engine, main engine, right
engine. Rewards (shaped, like the course's environment): + for moving towards the pad and
slowing down, − for tilting, + per leg contact, small − per frame of engine use, +100 for
a soft landing, −100 for a crash or leaving the screen.

✅ **Checkpoint:** with no thrust the lander falls and crashes; with the main engine always on
it flies away. A random policy scores clearly negative. Render frames.

### Step 16: DQN on the lander (optional)

Reuse Step 13 with a larger network (e.g. 8 → 64 → 64 → 4) and the course lab's defaults as a
starting point ($\gamma = 0.995$, lr $10^{-3}$, buffer 100,000, batch 64, update every 4
steps, $\tau = 10^{-3}$).

✅ **Checkpoint:** the average score improves from strongly negative to positive and the
lander learns to hover and descend. Whether it reaches consistent landings depends on your
physics and reward shaping; expect to iterate on both. Training takes much longer than
CartPole (tens of minutes to hours).

## Experiments

Answer in NOTES.md, with plots.

1. **Discount and misstep.** For the rover, plot $\max_a Q(s,a)$ for every state as the
   misstep probability goes from 0 to 0.5, for $\gamma = 0.5$ and for $\gamma = 0.9$. At what
   $p$ does the policy change, and in which state? Explain why. (Check: for $\gamma = 0.5$
   state 4 switches to "right" near $p \approx 0.24$; for $\gamma = 0.9$ state 5 switches to
   "right" only near $p \approx 0.45$.)
2. **Exploration.** On the cliff, compare constant ε = 0.1, ε = 0.01 and a decaying schedule.
   Plot online reward and final greedy-path length. Stretch: implement SARSA and reproduce
   Sutton & Barto's "safe path vs optimal path" comparison.
3. **Ablations.** Run DQN on CartPole (3+ seeds each) without the replay buffer (train on
   the latest transition only), without a target network (use the online network for
   targets), and with hard copies every 1,000 steps instead of soft updates. Which matters
   most here?
4. **Loss.** MSE versus Huber loss: compare learning curves and the size of TD errors.
5. **Network size.** 4 → 16 → 2, 4 → 64 → 64 → 2, 4 → 256 → 256 → 2. Effect on speed and
   stability?
6. **Truncation bug.** Deliberately treat truncation at 500 as terminal. Does it change
   anything visible? Explain what the network is now asked to predict for long-surviving
   states.

## Common pitfalls

- **Mixing reward conventions** (state reward versus transition reward) between the model-based
  and sampling code.
- **Terminal states in the Bellman update.** Their Q is $R(s)$ (or the TD target is just $r$).
  Bootstrapping past the end inflates values.
- **Gradients for all actions.** Only the taken action's output gets an error; the others
  get exactly zero.
- **Backpropagating into the target.** $y$ is a constant.
- **Degrees vs radians.** 12° is about 0.2095 rad.
- **Euler order.** Updating $\dot x$ before using it to update $x$ changes the integrator.
  Either is fine, but be consistent and know which you use.
- **Reading one seed.** A single DQN curve proves almost nothing. Plot several seeds and
  moving averages.
- **ε never decays** (or decays per step so fast it is 0.01 after one episode). Plot ε.
- **Evaluating with exploration on.** Final evaluation uses $\varepsilon = 0$.

## Stretch goals

- **Double DQN** (van Hasselt et al., 2016): pick the argmax action with the online network
  and evaluate it with the target network. Compare overestimation of Q-values on CartPole.
- **Prioritized replay** (Schaul et al., 2016) with a simple sum-tree.
- **REINFORCE** policy gradient on CartPole as a contrast to value-based learning.
- **Semi-implicit Euler or RK4** for CartPole, and a test showing energy drift is smaller.
- **Tile coding**: a linear Q-function on CartPole as a middle ground between tables and
  neural networks.
- Part D above, if you have not done it.

## Done when

- [ ] `core/rl` contains `TabularMDP`, value iteration (and policy iteration if you did
      Step 7), the `Env` interface, `ReplayBuffer` and ε-greedy helpers, with tests.
- [ ] Rover Q-table matches the hand derivation for $\gamma = 0.5$; $\gamma$/reward phase
      diagram rendered.
- [ ] 4×3 world values match AIMA (optional Step 8: heatmap-with-arrows renders for several
      living rewards).
- [ ] (Optional Step 7) Policy iteration agrees with value iteration.
- [ ] Q-learning finds the optimal cliff path; averaged learning curves plotted.
- [ ] CartPole passes physics tests; random baseline measured.
- [ ] DQN reaches 500-step episodes in at least some seeds; multi-seed curves plotted;
      a rendered successful episode.
- [ ] NOTES.md answers all experiment questions.

**Promote to `core/`:** `rl` (tabular MDP + solvers, `Env`, `ReplayBuffer`, ε schedules and
ε-greedy), `rng::sample_discrete`, the `nn_basic` copy/soft-update/Huber helpers, and, if
you did Step 8, the gridworld heatmap renderer in `plot` (06-01 builds a general heatmap
either way).

## Self-check quiz

**Before you start**

1. What is $\sum_{k=0}^{\infty}\gamma^k$ for $0 \le \gamma < 1$, and what does it say about the largest possible return with rewards bounded by $R_\text{max}$?
   <details><summary>Answer</summary>

   $1/(1-\gamma)$, so $|G| \le R_\text{max}/(1-\gamma)$. With $\gamma = 0.99$ and reward 1 per step that is 100, which is why CartPole Q-values near the 500-step limit stay well below 500.
   </details>

2. In your 02-01/03-02 network, how do you backpropagate when only one output unit enters the loss?
   <details><summary>Answer</summary>

   Set the upstream gradient to zero for every other output and to $\partial L/\partial(\text{that output})$ for the one used, then call the usual `backward(upstream)`. No special code is needed.
   </details>

3. When is the linear system $(I - \gamma P)V = R$ guaranteed to have a unique solution?
   <details><summary>Answer</summary>

   When $\gamma < 1$ and $P$ is a stochastic matrix: all eigenvalues of $\gamma P$ have modulus at most $\gamma < 1$, so $I - \gamma P$ is invertible. With $\gamma = 1$ it can be singular, e.g. for a policy that never reaches a terminal.
   </details>

**After you finish**

1. Why does state 5 of the rover go right with $\gamma = 0.5$ but left with $\gamma = 0.9$?
   <details><summary>Answer</summary>

   From state 5 the 40 is one step away and the 100 is four. With $\gamma = 0.5$: $0.5 \cdot 40 = 20 > 0.5^4 \cdot 100 = 6.25$. With $\gamma = 0.9$: $0.9 \cdot 40 = 36 < 0.9^4 \cdot 100 = 65.6$. The discount decides how far away a bigger reward may be and still win.
   </details>

2. Estimate how many value-iteration sweeps are needed to get within $10^{-6}$ of $Q^*$ for the rover with $\gamma = 0.9$ (values up to 100), using the contraction bound.
   <details><summary>Answer</summary>

   $k \ge \log(10^{-6}/100)/\log 0.9 \approx 175$ sweeps by the bound. In practice the deterministic rover is exact after a handful of sweeps, because values propagate one state per sweep and the line is short; the bound is a worst case.
   </details>

3. Why does Q-learning's greedy path hug the cliff while the online reward per episode stays below −13?
   <details><summary>Answer</summary>

   Q-learning learns the values of the greedy policy (the max in its target), so the greedy path is the optimal 13-step edge path. The agent, however, still explores with ε = 0.1, and next to the cliff a random step sometimes falls in, costing −100.
   </details>

4. Predict what happens if you treat the 500-step truncation as terminal.
   <details><summary>Answer</summary>

   States reached at step 500 get target $y = r = 1$ instead of $1 + \gamma\max Q$. The network sees the same kind of upright state with very different targets depending on the time, which it cannot observe, so values of good states become noisy and underestimated and learning can become less stable near the top.
   </details>

5. In a mini-batch of 64 transitions with 2 actions, how many of the 128 output entries receive a nonzero gradient, and why?
   <details><summary>Answer</summary>

   At most 64: one per transition, at the action actually taken. The loss contains no term for the other action, so its gradient is exactly zero.
   </details>

6. Predict what happens to DQN on CartPole if you remove the replay buffer and train on each transition as it arrives.
   <details><summary>Answer</summary>

   Consecutive updates use highly correlated states from the same few seconds of one episode, so the network overfits to the current trajectory and forgets the rest. Learning is much slower and less stable, and it often collapses after brief progress.
   </details>

7. With $\tau = 0.005$, roughly how many soft updates does it take for the target network to move about 63% of the way to a fixed online network?
   <details><summary>Answer</summary>

   The remaining gap shrinks by a factor $(1-\tau)$ per update, so after $1/\tau = 200$ updates it is $(0.995)^{200} \approx e^{-1} \approx 37\%$. The target lags the online network by a few hundred steps.
   </details>

## Further reading

- Machine Learning Specialization, Course 3, Week 3: *Reinforcement learning introduction*,
  *State-action value function*, *Continuous state spaces*, and the lunar lander lab.
- R. Sutton and A. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018:
  Chapters 3–4 (MDPs, dynamic programming) and 6 (TD learning, Q-learning, cliff walking).
- S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*, Chapter 17
  (sequential decision problems, the 4×3 world).
- A. Barto, R. Sutton and C. Anderson, "Neuronlike adaptive elements that can solve
  difficult learning control problems", *IEEE Trans. Systems, Man, and Cybernetics*, 1983.
- R. Florian, "Correct equations for the dynamics of the cart-pole system", technical
  report, Center for Cognitive and Neural Studies (Coneural), Romania, 2007.
- C. Watkins and P. Dayan, "Q-learning", *Machine Learning*, 1992.
- V. Mnih et al., "Human-level control through deep reinforcement learning", *Nature*, 2015.
- T. Lillicrap et al., "Continuous control with deep reinforcement learning", ICLR 2016
  (soft target updates).
- H. van Hasselt, A. Guez and D. Silver, "Deep Reinforcement Learning with Double
  Q-learning", AAAI 2016.
