# Reinforcement Learning — Foundations and Practice

**Clément Gicquel** · AI Solution Architect  
24 hours · Python · CPU only · open-source tools

## Course Map

| Day | Guiding question | Chapters |
|---|---|---|
| 1 | What makes a decision good when its consequences unfold over time? | [1. Interaction](#1-learning-through-interaction) · [2. MDPs](#2-sequential-decisions-and-markov-decision-processes) · [3. Values and Bellman equations](#3-value-functions-and-bellman-equations) · [4. Planning](#4-planning-with-a-known-model) |
| 2 | How do we learn values and improve decisions from experience? | [5. Monte Carlo and TD](#5-monte-carlo-and-temporal-difference-learning) · [6. SARSA and Q-learning](#6-learning-to-act-with-sarsa-and-q-learning) · [7. Exploration and rewards](#7-exploration-and-reward-design) · [8. Evaluation](#8-evaluating-a-reinforcement-learning-agent) |
| 3 | How can we share experience across states or learn action probabilities directly? | [9. DQN](#9-from-q-tables-to-deep-q-networks) · [10. Policy gradients](#10-learning-a-policy-directly) · [11. Actor–critic](#11-actor-critic-methods) · [12. Assessment](#12-experimental-review-and-assessment) |

[Course roadmap](#0-course-roadmap--learning-objectives) · [Mathematics in the course](#07-mathematics-in-the-course) · [Mathematical appendix](#mathematical-appendix) · [Method comparison](#method-comparison) · [Glossary](#glossary) · [References](#references-and-further-reading)

# 0. Course Roadmap & Learning Objectives

## 0.1 Why Learn Reinforcement Learning?

A game offers two moves. One earns two points and ends the game. The other earns nothing now and gives you another turn. Which move should you take?

You would probably ask what you can earn on the next turn. A more subtle question is **what you will actually do when you get there**. A second turn can be valuable for an experienced player and almost worthless for a beginner. In this course we will put a number on that difference, learn it from games and use it to change how we play.

In supervised learning, you may have learned to fit a function to examples with known targets. Here, your actions help determine which examples you see. You receive feedback about the action you took, and its most important consequence may occur many steps later. Even the targets used to fit a model may depend on earlier estimates of that same model.

> **Key idea.** Keep four questions beside every algorithm. What does it estimate? What experience does it use? What target or gradient changes the estimate? How would you establish that decisions improved?

## 0.2 Format and Breakdown

| Day | First block | Second block | Third block | Fourth block | Total |
|---|---|---|---|---|---:|
| 1 | Interaction and bandits · 1 h 30 | Sequential decisions · 2 h | Value functions · 2 h | Planning lab · 2 h 30 | 8 h |
| 2 | Prediction from experience · 2 h | Control lab · 2 h 30 | Exploration and rewards · 1 h 30 | Evaluation lab · 2 h | 8 h |
| 3 | Deep Q-learning · 2 h 30 | Policy gradients · 2 h | Actor–critic · 2 h | Individual assessment and team reviews · 1 h 30 | 8 h |

Chapter 0 is the orientation at the start of the first block. Each block includes discussion, a worked example, practical work and time to update the team project. **Going further** sections are optional.

Read the opening problem and predict an outcome before running code. Work the numerical example on paper. In the lab, change one choice and record what changed in the result. Open the exercise solutions after making an attempt.

## 0.3 Learning Objectives and Prerequisites

By the end of the course you should be able to:

- formulate a sequential decision problem and state the assumptions behind its state representation;
- compute returns, policy values and optimal actions in a small finite environment;
- implement value iteration, temporal-difference updates, SARSA and Q-learning;
- explain how exploration, reward design and data collection affect the learned behavior;
- trace a DQN update from a stored transition to a change in network parameters;
- derive a simple policy gradient and interpret an actor–critic update;
- compare frozen policies against a baseline using independent training runs and a reproducible evaluation protocol.

You need basic Python and NumPy, conditional probability, weighted averages, vectors and the idea of a derivative. Experience with regression and gradient descent helps in Chapter 9. We introduce the RL notation as it becomes useful.

## 0.4 Learning Environments

| Environment | What you can inspect | Main use |
|---|---|---|
| Three-armed bandit | The actions tried and the rewards obtained | Exploration and estimation |
| Two-step game | All possible endings and their probabilities | Exact values, Monte Carlo, TD and policy gradients |
| Six-cell Gridworld | A transition model, sampled trajectories and a map of decisions | Planning, tabular control, evaluation and DQN |
| Scientific drone swarm | Two simulated temperature observations requested together | Three short applications of state design, reward design and evaluation |

The game and Gridworld recur throughout the course. You can keep the task fixed while changing the way the agent learns. In the swarm illustration, one decision maker selects a pair of observations. The learning problem therefore has one policy.

## 0.5 Practical Setup

Use a Python notebook or a script. The examples were checked with Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8. In a fresh Python 3.12 environment, install the two packages with the following command.

```bash
python -m pip install numpy==2.3.5 matplotlib==3.10.8
```

Run the `python` blocks in Chapters 0–12 **in reading order in the same session**. The optional appendix checks reuse those definitions. Every environment, helper and model used by the labs is defined below. Matplotlib displays the plots. In a script, close each figure to continue. In the core labs, no external dataset or account is needed.

```python
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

print(sys.version.split()[0], np.__version__, matplotlib.__version__)
np.set_printoptions(precision=3, suppress=True)
```

To restart at a later chapter, rerun the preceding Python cells. Experiment on copies of the cells so the reference settings remain available. Assertions check identities and implementation details. Stochastic learning scores are observations to interpret.

## 0.6 Assessment and Group Project

The individual multiple-choice assessment covers the core material in Chapters 1–11. The mathematical appendix is optional study beyond the 24 hours. The team project builds a comparison on Gridworld over the three days. Its checkpoints form one notebook and a short decision report. Chapter 12 gives the project brief, a suggested rubric and practice questions with explanations.

| Milestone | Evidence to keep |
|---|---|
| End of Day 1 | A complete task description, a hand-written policy, a planning solution and one checked decision |
| End of Day 2 | A learned table, a diagnosis of one failure and a written evaluation protocol |
| End of Day 3 | A frozen comparison, a trajectory that explains a result and a recommendation with limits |

## 0.7 Mathematics in the Course

You will use three operations repeatedly. **Average** over possible outcomes. **Compare** actions using those averages. **Update** an estimate or a parameter using new evidence. For each equation, identify the quantity on the left, the information on the right and the assumptions linking them.

| Mathematical idea | Read it in plain language | First use |
|---|---|---|
| Expectation $\mathbb E[X]$ | Weight each possible outcome by its probability and add | Mean payoff of an arm |
| Conditioning $\mathbb E[X\mid s,a]$ | Average over what can happen after fixing this state and action | Action value |
| Variance $\operatorname{Var}(X)$ | Average squared distance from the mean | Noisy payouts and learning targets |
| Maximum and argmax | $\max$ gives a value. $\arg\max$ identifies the actions attaining it. | Greedy choice |
| Discounted sum | Count a reward $k$ steps later with weight $\gamma^k$ | Return |
| Vector and matrix product | Compute many weighted sums at once | Bellman backups |
| Gradient $\nabla_\theta f$ | Collect the partial derivatives of $f$ with respect to the parameters | DQN and policy updates |

**What to master in class.** Read a formula aloud, carry out one numerical update, find its counterpart in Python and explain one condition under which the calculation answers the question asked.

**What to study in depth.** The [mathematical appendix](#mathematical-appendix) gives proofs, counterexamples, worked checks and a reading map to Richard S. Sutton and Andrew G. Barto's *Reinforcement Learning: An Introduction*, second edition. Each chapter links to the relevant derivation. The book uses $v_\pi,q_\pi$ for true values. We write $V^\pi,Q^\pi$ for the same objects and $V,Q$ for current estimates when describing an update.

---

# 1. Learning Through Interaction

## 1.1 Which Button Would You Press?

Three buttons each pay either one point or nothing. They have different, unknown payout probabilities. You have 200 presses. After three presses, the first button has paid once and the others have paid nothing. Would you keep pressing the first button?

A reasonable answer depends on how many turns remain. If the next press is your last, learning about another button has little future value. With 197 presses left, an early experiment might improve many later decisions.

By the end of this chapter, you should be able to identify the agent's feedback, maintain an action-value estimate and explain the cost and benefit of exploration.

## 1.2 The Agent and Its Experience

**Reinforcement learning (RL)** is learning through interaction to choose actions that maximize expected cumulative reward. A single scalar reward provides feedback on what happened. The agent has to work out which choices lead to better outcomes over time.

The **agent** makes choices. The **environment** produces the consequences. A **policy** is a rule for choosing actions. A deterministic policy returns one action. A stochastic policy gives probabilities over possible actions.

```mermaid
flowchart LR
    A["Agent uses its policy"] -->|Action| E["Environment"]
    E -->|Reward and next observation| A
    E --> H["Recorded experience"]
    H --> U["Learning update"]
    U --> A
```

In a supervised table, an example may contain a correct label. Here, after pressing button 1, you learn its payout on this turn. The other buttons' payouts remain unobserved. Who chose the action therefore matters when you interpret the data.

A **stationary multi-armed bandit** isolates this issue. Each arm has a fixed reward distribution. Choosing an arm affects your information and your immediate reward. The payout distributions themselves stay the same. In Chapter 2, actions will also change the next situation.

## 1.3 Estimate First, Then Choose

Let $q(a)$ be the unknown mean reward for action $a$. If you have tried it $n$ times, call the sample mean $Q_n(a)$. After observing reward $r$ on its next trial,

$$
Q_{n+1}(a)=Q_n(a)+\frac{1}{n+1}\bigl[r-Q_n(a)\bigr].
$$

To see why, write the previous total as $nQ_n(a)$, add $r$, and divide by $n+1$. This gives the recurring pattern **old estimate + step size × (target − old estimate)**. Here the target is a single payout. Later, it will include the value of future decisions.

**Worked example.** An arm paid $1,0,1$. Its estimate is $2/3$. After a zero, its new estimate is $2/3+(0-2/3)/4=1/2$. The other arms keep their estimates.

### Mean and uncertainty

An arm paying 1 with probability $p$ and 0 otherwise has mean $p(1)+(1-p)(0)=p$. Its variance is the mean squared deviation from $p$, namely $p(1-p)^2+(1-p)p^2=p(1-p)$. For $p=0.5$, one payout has standard deviation 0.5. A mean of 100 independent trials of that arm has standard deviation 0.05. This is why two identical estimated means can carry very different amounts of evidence.

A **greedy** policy selects an action with the largest estimate. An **ε-greedy** policy acts greedily with probability $1-\epsilon$ and samples uniformly from all $k$ actions with probability $\epsilon$. Random selection can pick the greedy action too.

> **Stop and think.** With three arms, one unique greedy arm and $\epsilon=0.15$, how often is the greedy arm selected?
>
> **Answer.** With probability $0.85+0.15/3=0.90$. The two other arms each have probability $0.05$.

## 1.4 Guided Lab — The Price of an Early Mistake

**Question.** Can a lucky first reward lock a greedy agent into a mediocre arm?

The simulator knows the means. The learner only receives realized payouts. For comparison we compute **cumulative pseudo-regret**, the sum of the gaps between the best mean and each chosen arm's mean. This metric is available because we designed the simulator.

```python
def epsilon_greedy(values, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(len(values)))
    ties = np.flatnonzero(values == np.max(values))
    return int(rng.choice(ties))


def bandit_run(means, epsilon, seed, steps=200):
    rng = np.random.default_rng(seed)
    estimates = np.zeros(len(means))
    counts = np.zeros(len(means), dtype=int)
    gaps = []
    for _ in range(steps):
        action = epsilon_greedy(estimates, epsilon, rng)
        reward = float(rng.random() < means[action])
        counts[action] += 1
        estimates[action] += (reward - estimates[action]) / counts[action]
        gaps.append(means.max() - means[action])
    return np.cumsum(gaps), counts, estimates


means = np.array([0.25, 0.45, 0.65])
for epsilon in (0.0, 0.1, 1.0):
    curves = [bandit_run(means, epsilon, seed)[0] for seed in range(60)]
    plt.plot(np.arange(1, 201), np.mean(curves, axis=0), label=f"epsilon={epsilon}")
    print(epsilon, "example counts", bandit_run(means, epsilon, 7)[1])
plt.xlabel("Decision index")
plt.ylabel("Mean cumulative pseudo-regret (points)")
plt.legend()
plt.show()
```

**Reading the result.** The slope is the average opportunity cost of the next choice. A nearly flat stretch means that the best arm is often chosen. With uniform random play, the expected gap per turn is $0.65-(0.25+0.45+0.65)/3=0.20$. Compare the last point of that curve to 40. Then inspect an individual run where greedy play performs poorly.

**Common pitfall.** Always breaking ties in favor of index zero makes the order of the arms matter before there is any evidence. Our helper randomizes ties and is reused in the tabular labs.

## 1.5 Practice and Check Your Understanding

### Exercise 1.1 — Design a fair comparison

**Objective.** Separate learning from initialization. **Instructions.** Force one trial of each arm before greedy play. Predict one benefit and one remaining weakness. Count those trials in the 200-press budget.

<details>
<summary>Correction guidance</summary>

Every arm now has an observed payout. A single trial is still noisy. The best arm can return zero while a weaker one pays one and continues to attract all later choices. Compare the fraction of runs that finish with the best arm ranked first as well as cumulative regret.

</details>

### Exercise 1.2 — A changing arm

**Objective.** Interpret the step size. **Instructions.** An estimate is 0.8 after 99 trials. The next reward is 0. Compare the sample mean update with a constant step size of 0.2.

<details>
<summary>Solution</summary>

The sample mean becomes 0.792. The constant-step estimate becomes 0.64. The latter responds more quickly to recent evidence and also fluctuates more when the distribution is stable.

</details>

## 1.6 Project Checkpoint

Write one sentence each for the task, the experience and the performance measure. Sketch a hand-written rule. Identify an outcome the agent cannot observe after making a choice.

## 1.7 What You Should Remember

**Mini-glossary.** Exploration gathers information. Exploitation uses the current estimates. Pseudo-regret measures foregone expected reward against a reference with known means.

**Explain it in three sentences.** Why can the arm with the highest estimated mean be a poor choice? How does exploration help? What does exploration cost? For more depth, see [Sutton and Barto, Chapter 2](#references-and-further-reading).

**Mathematical appendix.** [A · Estimates and uncertainty](#a-probability-and-returns)

---

# 2. Sequential Decisions and Markov Decision Processes

## 2.1 When an Action Changes Your Next Choice

Return to the game in Chapter 0. You start at **Start**. You can collect two points and finish, or wait for a second decision at **Fork**. At Fork, you can take three points for certain or gamble. This small environment will let us calculate exactly what a learner should discover.

| Current state | Action index and name | Probability | Reward | Next state |
|---|---|---:|---:|---|
| Start | 0 · cash out | 1 | 2 | End |
| Start | 1 · wait | 1 | 0 | Fork |
| Fork | 0 · take three | 1 | 3 | End |
| Fork | 1 · gamble | 0.4 | 8 | End |
| Fork | 1 · gamble | 0.6 | −2 | End |

At Start, action 1 changes the set of future choices. Its immediate reward alone cannot tell us whether it is good. At Fork, our next move ends the game, so the distribution of its immediate reward is enough.

**Learning objectives.** Specify a finite Markov decision process, distinguish state from observation, and compute a discounted return along a trajectory.

## 2.2 What Information Belongs in a State?

At time $t$, the agent observes $O_t$ and chooses $A_t$. The environment produces $R_{t+1}$ and moves to $S_{t+1}$. Capital letters such as $S_t$ denote random quantities. Lowercase letters such as $s$ denote particular outcomes. The reward subscript indicates when the result of $A_t$ is received. A trajectory includes the sequence of states, actions and rewards.

A **state** is a description sufficient to predict the distribution of the next state and reward once the action is given. The Markov property says that the preceding history adds no predictive information under that condition. For a history $H_t$ ending in $S_t$,

$$
P(S_{t+1},R_{t+1}\mid H_t,A_t)
= P(S_{t+1},R_{t+1}\mid S_t,A_t).
$$

In the game, Start and Fork are sufficient labels. Suppose instead that the gamble pays differently after three previous losses. Two visits to Fork could then have different outcome distributions for the same action. Include the relevant loss count in the state or acknowledge that the label provides only a partial observation.

An **observation** is what the agent actually receives. The fully observed labs give it the state. In a partially observed task, a memory of past observations and actions may help infer missing information. A single sensor reading need not summarize everything that matters.

> **Stop and think.** A puzzle ends after exactly ten moves. A player can return to the same square. Is the square alone sufficient?
>
> **Answer.** If the remaining moves affect termination or the best choice, include the remaining time in the state, or index the policy and values by time.

## 2.3 The Decision Problem in Symbols

A **Markov decision process (MDP)** describes a task through its states, possible actions and probabilistic consequences. We specify the state space $\mathcal S$, available actions $\mathcal A(s)$, a joint model $p(s',r\mid s,a)$, an initial state distribution $\rho_0$ and an objective. We use finite states and actions, finite reward outcomes and a time-independent transition law in the labs. A task deadline can be encoded in the state. The model gives a probability for each possible pair of next state and reward. For any valid $(s,a)$ these probabilities sum to one. A policy $\pi(a\mid s)$ supplies a separate probability distribution over actions. Thus $\sum_a\pi(a\mid s)=1$ at each decision state.

**Two uses of the same model.** Sum the probabilities of all outcomes reaching $s'$ to obtain the transition probability $P(s'\mid s,a)$. Weight all possible rewards by their probabilities to obtain the mean reward $\bar r(s,a)$. For the gamble, $P(\text{End}\mid\text{Fork},1)=1$ and $\bar r(\text{Fork},1)=2$. The realized reward is always either 8 or −2. In Chapter 4, the arrays `P` and `R` store these transition probabilities and mean rewards.

For an episode ending at time $T$, define the **return** from time $t$ as

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k R_{t+k+1}
=R_{t+1}+\gamma G_{t+1},\qquad G_T=0.
$$

The **discount factor** $\gamma$ controls how much a later reward counts. A finite horizon bounds the number of rewards. A discount changes their weights. At $\gamma=0$ only the first counts. At $\gamma=1$ all count equally in our finite game. For continuing discounted tasks with bounded rewards, $0\leq\gamma<1$ keeps the sum bounded.

Our objective is $J(\pi)=\mathbb E_{\rho_0,\pi,p}[G_0]$. The expectation averages over initial states, policy choices and random consequences. Selecting a different start distribution can change which policy performs best on average.

### Worked example — How patient is the player?

At $\gamma=0.9$, cashing out yields 2. Waiting and taking three yields $0+0.9(3)=2.7$. Waiting and winning the gamble yields 7.2, while waiting and losing yields −1.8. The **expected** return of waiting and gambling is $0.4(7.2)+0.6(-1.8)=1.8$.

The threshold for waiting and taking three is $3\gamma>2$, or $\gamma>2/3$. At equality both plans have the same return. Notice how the same transitions can support different optimal choices when we change the objective.

## 2.4 Guided Lab — Reconstruct the Return

```python
GAME_DISCOUNT = 0.9
START, FORK, END = 0, 1, 2

def returns_to_go(rewards, gamma):
    result = np.zeros(len(rewards))
    future = 0.0
    for t in reversed(range(len(rewards))):
        future = rewards[t] + gamma * future
        result[t] = future
    return result


def game_step(state, action, rng):
    if state == START:
        return (END, 2.0) if action == 0 else (FORK, 0.0)
    if state == FORK:
        if action == 0:
            return END, 3.0
        return END, (8.0 if rng.random() < 0.4 else -2.0)
    raise ValueError("The episode has ended.")


def play_game(policy, rng):
    state = START
    episode = []
    while state != END:
        action = int(rng.choice(2, p=policy[state]))
        next_state, reward = game_step(state, action, rng)
        episode.append((state, action, reward, next_state))
        state = next_state
    return episode


uniform_game = np.full((2, 2), 0.5)
assert np.allclose(returns_to_go([0, 3], GAME_DISCOUNT), [2.7, 3.0])
rng = np.random.default_rng(12)
for _ in range(5):
    path = play_game(uniform_game, rng)
    gains = returns_to_go([row[2] for row in path], GAME_DISCOUNT)
    print(path, "returns", gains)
```

Read a row as `(state, action, reward, next_state)`. In a two-action episode, the second return equals the last reward. The first return incorporates it through one factor of $\gamma$. The reward for entering End is retained.

### Application 1 — Describing a scientific mapping task

Two simulated drones collect temperature readings in a bay. A single agent selects two zones at each round. Its action can be the pair $(A,B)$. If the objective depends on map freshness, a state might include the age of each zone's latest reading and the number of rounds remaining. Under a toy model with fixed measurement reliability and unrestricted access to zones, these quantities can be sufficient. If a hidden weather regime persists and affects reliability, the same ages may lead to different outcomes. Revisit the assumption before reusing the state.

## 2.5 Practice and Check Your Understanding

### Exercise 2.1 — Discount from the correct time

**Instructions.** For rewards $[2,-1,4]$ and $\gamma=0.5$, find $G_2$, $G_1$ and $G_0$. Check using the Python helper.

<details>
<summary>Solution</summary>

$G_2=4$, $G_1=-1+0.5(4)=1$ and $G_0=2+0.5(1)=2.5$. Each return starts with its own immediate reward at weight one.

</details>

### Exercise 2.2 — Find two indistinguishable histories

**Instructions.** A library agent chooses whether to order a copy of a book. It sees the number of copies on the shelf. Give two histories with the same observation that call for different decisions.

<details>
<summary>Correction guidance</summary>

The shelf is empty in both. In one history five orders are due tomorrow. In the other there are no pending orders. Pending quantities and delivery times affect future availability. Recording them could make the observation more informative.

</details>

## 2.6 Project Checkpoint

Specify the starting distribution, valid actions, feedback timing and episode ending. Write one transition and one two-step return. List an assumption under which your state description is sufficient.

## 2.7 What You Should Remember

The environment describes possible consequences. The policy describes how choices are made. The objective ranks the resulting trajectories in expectation. Keep all three visible as we introduce value functions.

**Explain it in three sentences.** Give two histories that lead to the same observation. What would make their futures differ? What information would you add to the state?

**Mathematical appendix.** [A · The trajectory law and finite horizons](#a-probability-and-returns)

---

# 3. Value Functions and Bellman Equations

## 3.1 How Much Is a Second Turn Worth?

Two players start at the same Fork. One always takes three. The other always gambles. Their expected scores from that state are 3 and 2. The word **value** therefore needs a qualifier. We must name the policy used after reaching the state.

**Learning objectives.** Compute state and action values, derive a Bellman expectation equation and distinguish policy evaluation from optimal control.

## 3.2 From One Trajectory to an Expected Return

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid S_t=s],
\qquad
Q^\pi(s,a)=\mathbb E_\pi[G_t\mid S_t=s,A_t=a].
$$

For $V^\pi$, let the policy pick the first action and every later action. For $Q^\pi$, commit to the specified first action, then follow $\pi$. The conditional-expectation notation assumes the conditioning event is possible. For an unvisited state or an action of zero probability, define the value by starting at $s$, forcing $a$ for the action value and then following $\pi$.

The state value is a weighted average of action values,

$$
V^\pi(s)=\sum_a \pi(a\mid s)Q^\pi(s,a).
$$

For example, if the player takes three with probability 0.8, then $V^\pi(\text{Fork})=0.8(3)+0.2(2)=2.8$. The **advantage** $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ compares one action with the current policy's average at that state. Taking three has advantage $0.2$. Gambling has advantage $-0.8$.

> **Stop and think.** What is the advantage averaged over the policy's own actions?
>
> **Answer.** Zero. Here $0.8(0.2)+0.2(-0.8)=0$. In general the weighted mean of $Q^\pi$ is exactly $V^\pi$.

## 3.3 Derive the Bellman Relationship

1. Split the trajectory return into $R_{t+1}+\gamma G_{t+1}$.
2. Condition on the immediate reward and next state. Under the Markov assumption, the expected remaining return after arrival is $V^\pi(s')$.
3. Average over all possible outcomes of the chosen action.

$$
Q^\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V^\pi(s')\bigr].
$$

Averaging over the first action gives the **Bellman expectation equation**,

$$
V^\pi(s)=\sum_a \pi(a\mid s)\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V^\pi(s')\bigr].
$$

At a terminal state the continuation value is zero. A **backup** uses possible next outcomes and their continuation values to update the current estimate.

```mermaid
flowchart TD
    S["State"] --> A["First action"]
    S --> B["Second action"]
    A --> C["Certain outcome"]
    B --> D["Possible outcome 1"]
    B --> E["Possible outcome 2"]
    D --> F["Average using outcome probabilities"]
    E --> F
    C --> G["Compare or average action values"]
    F --> G
```

### Two different averages

Define $V^\star(s)=\max_\pi V^\pi(s)$ and $Q^\star(s,a)=\max_\pi Q^\pi(s,a)$. For our finite discounted task, one deterministic policy can attain $V^\star$ at every state. At each state it picks any maximizing action in $Q^\star$. Several actions can tie.

At a chance event, use the environment's probabilities. At an action choice, use the policy's probabilities to evaluate that policy. To compute optimal values, select the best **expected** action value at each choice,

$$
V^\star(s)=\max_a\sum_{s',r}p(s',r\mid s,a)
\bigl[r+\gamma V^\star(s')\bigr].
$$

For optimal action values the equivalent form is

$$
Q^\star(s,a)=\sum_{s',r}p(s',r\mid s,a)
\left[r+\gamma\max_b Q^\star(s',b)\right],
$$

with zero continuation at a terminal next state. The position of the maximum matters. The first action is chosen before its random outcome is observed. At the next state, the next action can depend on which state was reached.

## 3.4 Worked Example — Evaluate, Then Improve

Use the uniform policy and $\gamma=0.9$. Work backwards from End.

| Quantity | Calculation | Value |
|---|---|---:|
| $Q^\pi(\text{Fork},\text{gamble})$ | $0.4(8)+0.6(-2)$ | 2 |
| $V^\pi(\text{Fork})$ | $0.5(3)+0.5(2)$ | 2.5 |
| $Q^\pi(\text{Start},\text{wait})$ | $0+0.9(2.5)$ | 2.25 |
| $V^\pi(\text{Start})$ | $0.5(2)+0.5(2.25)$ | 2.125 |
| $V^\star(\text{Start})$ | $\max(2,0.9\max(3,2))$ | 2.7 |

Waiting under the uniform continuation has value 2.25. Waiting under the optimal continuation has value 2.7. Improving the second decision changes the value of an earlier decision even though its immediate reward remains zero.

## 3.5 Guided Lab — Build a Reference Calculation

```python
def game_values(policy, gamma=GAME_DISCOUNT):
    q = np.zeros((2, 2))
    q[FORK] = [3.0, 0.4 * 8.0 + 0.6 * (-2.0)]
    fork_value = policy[FORK] @ q[FORK]
    q[START] = [2.0, gamma * fork_value]
    v = np.sum(policy * q, axis=1)
    return v, q


uniform_v, uniform_q = game_values(uniform_game)
improved_game = np.eye(2)[uniform_q.argmax(axis=1)]
improved_v, improved_q = game_values(improved_game)
print("Uniform values", uniform_v, "improved values", improved_v)
assert np.allclose(uniform_v, [2.125, 2.5])
assert np.allclose(improved_v, [2.7, 3.0])
assert np.allclose((uniform_game * (uniform_q - uniform_v[:, None])).sum(1), 0)
```

**Why NumPy here?** Each row is a state and each column an action. The dot product is the weighted average in the equation. `np.eye(2)[indices]` turns an action index into a row with probability one on that action. A single improvement reaches the optimum in this example. In other problems, several evaluation and improvement cycles may be needed.

## 3.6 Practice and Check Your Understanding

### Exercise 3.1 — A change of policy

**Instructions.** Take three with probability 0.2 at Fork. Calculate the value of waiting. Would a greedy first move wait if that continuation were fixed?

<details>
<summary>Solution</summary>

The value of Fork is $0.2(3)+0.8(2)=2.2$. Waiting yields $0.9(2.2)=1.98$, so cashing out wins by 0.02. Changing the continuation can reverse the ranking at Start.

</details>

### Exercise 3.2 — An impossible player

**Instructions.** Someone values Fork at $0.4\max(8,3)+0.6\max(-2,3)=5$. What information has this calculation given the player?

<details>
<summary>Solution</summary>

It lets the player see the gamble result before deciding whether to gamble. In the stated game, the best expected value is $\max(0.4(8)+0.6(-2),3)=3$.

</details>

## 3.7 Project Checkpoint

Draw one action choice followed by a chance event. Label which probabilities belong to the agent and which belong to the environment. Explain where a maximum can legitimately appear.

## 3.8 What You Should Remember

**Mini-glossary.** A return belongs to a trajectory. A value averages possible returns. An advantage compares an action to the policy's state value. A Bellman equation states a consistency relationship between consecutive decisions.

**Explain it in three sentences.** Why can a zero-reward action be the best first move? Why is the answer policy dependent? Which calculation changes when we seek optimality?

**Mathematical appendix.** [B · From expectations to Bellman operators](#b-bellman-operators-and-planning)

---

# 4. Planning with a Known Model

## 4.1 What Happens When Decisions Form a Loop?

The game had a last decision we could solve first. A grid can bring you back to a square you visited earlier. The value of one square may depend on its neighbor, whose value in turn depends on the first square. Where should we start?

Suppose we approximate all future values by zero. One backup then sees one reward ahead. A second round sees two rewards ahead. Repeating the process carries information about distant consequences back toward the start. This is **dynamic programming**.

**Learning objectives.** Evaluate a fixed policy, distinguish policy iteration from value iteration, implement a Bellman backup and verify a computed solution.

## 4.2 The Six-Cell Gridworld

Try [Microduck Gridworld](https://clmntgq.github.io/Reinforcment-learning/microduck/), a separate 4 × 4 environment. Play one episode with zero slip, then repeat with slip enabled. On a purple tile, compare the action you chose with the direction the robot actually moved. Then train the Q-learning agent and compare its policy under both settings. The worked example below uses the six-cell model.

| Row | Left | Middle | Right |
|---|---|---|---|
| Top | 0 · Start | 1 | 2 · Pit |
| Bottom | 3 | 4 | 5 · Goal |

The actions are up, right, down and left. A move into a wall leaves the player in the same square. With probability $1-p$ the requested move is executed. With probability $p$ the environment draws a direction uniformly from all four. The default $p=0.2$ gives the intended direction total probability $0.85$.

Entering Goal earns $+1$ and ends the episode. Entering Pit earns $-1$ and ends it. Every other transition, including a blocked move, costs $0.04$. The discount is $0.95$. The terminal reward replaces the usual step cost. For matrix calculations only, terminal states repeat forever with zero further reward.

> **Stop and think.** A student models an attempted move into the top wall as a missing transition. Where does its probability mass go?
>
> **Answer.** It must go back to the current square. If several outcomes reach the same square, add their probabilities.

### A model and a sampler

A **model** exposes the distribution of consequences. A **sampler** draws one consequence. The planner reads all probabilities. From Chapter 6 onward, learners receive just a state, an action's realized reward and the next state. We keep an exact model for independent checks.

```python
UP, RIGHT, DOWN, LEFT = range(4)
PIT, GOAL = 2, 5
LIVE = np.array([0, 1, 3, 4])
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
GAMMA = 0.95

def grid_outcome(state, direction):
    if state in (PIT, GOAL):
        return state, 0.0
    row, col = divmod(state, 3)
    dr, dc = MOVES[direction]
    row = min(1, max(0, row + dr))
    col = min(2, max(0, col + dc))
    destination = 3 * row + col
    if destination == GOAL:
        return destination, 1.0
    if destination == PIT:
        return destination, -1.0
    return destination, -0.04


def grid_model(slip=0.2):
    transitions = np.zeros((6, 4, 6))
    rewards = np.zeros((6, 4))
    for s in range(6):
        for a in range(4):
            for direction in range(4):
                probability = slip / 4 + (1 - slip) * (direction == a)
                destination, r = grid_outcome(s, direction)
                transitions[s, a, destination] += probability
                rewards[s, a] += probability * r
    return transitions, rewards


def grid_step(state, action, rng, slip=0.2):
    # Draw both quantities every step to keep paired evaluations aligned.
    override = rng.random() < slip
    random_direction = int(rng.integers(4))
    direction = random_direction if override else action
    destination, reward = grid_outcome(state, direction)
    terminated = destination in (PIT, GOAL)
    return destination, reward, terminated


P, R = grid_model()
assert np.allclose(P.sum(axis=2), 1.0)
assert np.allclose(R[[PIT, GOAL]], 0.0)
assert grid_outcome(0, UP) == (0, -0.04)
assert grid_outcome(4, RIGHT) == (GOAL, 1.0)
```

`P[s, a, j]` is the probability of landing at state `j`. `R[s, a]` is already the **expected** immediate reward. The backup can therefore add this reward to a weighted average of future values. Linearity of expectation allows that split even when the immediate reward depends on the destination.

## 4.3 Three Planning Procedures

| Procedure | What stays fixed during a backup? | What changes? |
|---|---|---|
| Policy evaluation | The policy $\pi$ | Its estimated value $V$ |
| Policy iteration | The policy during evaluation, then the evaluated values during improvement | Alternate until the policy stabilizes |
| Value iteration | The environment model and objective | Apply the optimality backup to all values and extract a greedy policy |

For a deterministic policy with selected-action transition matrix $P_\pi$ and expected reward vector $r_\pi$, its Bellman equation is $V^\pi=r_\pi+\gamma P_\pi V^\pi$. Rearranging gives a linear system,

$$
(I-\gamma P_\pi)V^\pi=r_\pi.
$$

On a small grid we can solve this system directly. The independent solution will help catch mistakes in the iterative planner.

**Policy improvement.** If we know $Q^\pi$ exactly, choosing greedily with respect to it in every state gives a policy at least as good as $\pi$ everywhere. This is why policy iteration alternates evaluation and improvement. Using an approximate action ranking can break that guarantee.

Value iteration uses the previous sweep's values,

$$
V_{k+1}(s)=\max_a\left[R(s,a)+\gamma\sum_j P(j\mid s,a)V_k(j)\right].
$$

**Worked example.** Initialize all values to zero. At state 4, requesting right reaches Goal with probability 0.85. The three other directions each cost 0.04. The first right-action backup is $0.85(1)+0.15(-0.04)=0.844$. At state 0, every action still has value $-0.04$ after this first sweep. Later sweeps propagate the value from 4 to 3 and then to 0.

## 4.4 Guided Lab — Implement and Check Value Iteration

**Before revealing the implementation**, write three lines of pseudocode. First compute a value for every action. Then select a value for each state. Finally measure the largest change. Which axis in the array corresponds to each operation?

```python
def action_values(values, transitions, rewards, gamma):
    return rewards + gamma * (transitions @ values)


def evaluate_exact(policy, transitions, rewards, gamma=GAMMA):
    states = np.arange(len(policy))
    p_policy = transitions[states, policy]
    r_policy = rewards[states, policy]
    return np.linalg.solve(np.eye(len(policy)) - gamma * p_policy, r_policy)


def value_iteration(transitions, rewards, gamma=GAMMA, tolerance=1e-11):
    values = np.zeros(len(rewards))
    for sweep in range(10_000):
        q = action_values(values, transitions, rewards, gamma)
        updated = q.max(axis=1)
        residual = np.max(np.abs(updated - values))
        if residual < tolerance:
            return values, q, sweep + 1
        values = updated
    raise RuntimeError("Value iteration did not reach the requested tolerance.")


def show_policy(policy):
    symbols = np.array(["↑", "→", "↓", "←"])
    labels = symbols[policy].copy()
    labels[PIT], labels[GOAL] = "×", "★"
    for row in labels.reshape(2, 3):
        print("  ".join(row))


# A fixed rule follows the top row until state 1, then turns down.
baseline = np.array([RIGHT, DOWN, UP, RIGHT, RIGHT, UP])
v_star, q_star, sweeps = value_iteration(P, R)
planner = q_star.argmax(axis=1)
v_rule = evaluate_exact(baseline, P, R)
print("Sweeps", sweeps, "start values", v_rule[0], v_star[0])
show_policy(planner)
assert np.isclose(R[4, RIGHT], 0.844)
assert np.allclose(evaluate_exact(planner, P, R), v_star)
assert np.all(v_star >= v_rule - 1e-8)
```

`transitions @ values` sums over the six destinations and returns a `(6, 4)` array. `max(axis=1)` compares the four actions. `argmax` returns their indices, with the first index winning an exact tie. Terminal entries are placeholders and never used for play.

**Check your output.** At the default settings, the start value is about **0.680** for the fixed rule and **0.762** for the planner. The planner starts by moving down. From state 1 it also requests down. From 3 and 4 it requests right.

**Interpret the policy.** Compare starting right with starting down. Both can reach Goal in three intended moves. State 1 sits beside Pit, so a random direction there can be expensive. Inspect `q_star[0]`, then repeat the calculation with `grid_model(slip=0.0)`. A different arrow at equal value can simply reflect a tie.

### How accurate is the computed answer?

The code stops when no component would change by more than the tolerance in one more backup. For this finite discounted model, the maximum value error is at most the largest such change divided by $1-\gamma$. With $\gamma=0.95$ and tolerance $10^{-11}$, this gives $2\times10^{-10}$ in exact arithmetic. This is a bound on numerical planning error for the given model.

## 4.5 Practice and Check Your Understanding

### Exercise 4.1 — Two blocked moves

**Instructions.** At state 0, request up. With $p=0.2$, calculate the probabilities of landing at 0, 1 and 3. Verify with `P[0, UP]`.

<details>
<summary>Solution</summary>

Up and left are blocked. Up contributes 0.85 and left contributes 0.05, so the probability of staying is 0.90. Right and down contribute 0.05 each.

</details>

### Exercise 4.2 — Implement policy iteration

**Instructions.** Begin with `baseline.copy()`. Alternate `evaluate_exact` and `action_values`. Stop when the greedy choice stabilizes. How should you compare your output to value iteration?

<details>
<summary>Solution</summary>

Keep the current action whenever it is tied for best, to avoid needless policy changes. Compare state values and the value of each selected action. Two optimal policies can differ at tied states.

```python
policy = baseline.copy()
for _ in range(100):
    v = evaluate_exact(policy, P, R)
    q = action_values(v, P, R, GAMMA)
    greedy = q.argmax(axis=1)
    tied = np.isclose(q[np.arange(6), policy], q.max(axis=1), atol=1e-12, rtol=0)
    greedy[tied] = policy[tied]
    if np.array_equal(policy, greedy):
        break
    policy = greedy
assert np.allclose(evaluate_exact(policy, P, R), v_star)
```

</details>

## 4.6 Project Checkpoint — Day 1

Keep the Gridworld specification, policy map and both start values. Choose a state where the baseline and planner differ. Write the expected immediate reward and the expected continuation term separately. Explain which term determines the choice.

## 4.7 What You Should Remember

Planning computes the consequences of choices using a model. The exact reference now gives us a way to evaluate learning from sampled experience. In the next chapter, the learner will have to estimate an expectation without reading any transition probabilities.

**Explain it in three sentences.** State what goes into a backup, what changes during a sweep and how you know the values are accurate enough.

**Mathematical appendix.** [B · Contraction, stopping and policy improvement](#b-bellman-operators-and-planning)

---

# 5. Monte Carlo and Temporal-Difference Learning

## 5.1 When Can We Learn from a Game?

You play one episode of the two-step game. You wait, then take three. At what point can you update your estimate of Start? You could wait for the final score. You could also revise it as soon as you arrive at Fork, using what you already believe a turn there is worth.

For this chapter, keep the uniform policy fixed. We are solving a **prediction** problem. The agent's goal is to estimate what this policy earns. Its observations are sampled episodes. It has no access to `game_values` during learning.

**Learning objectives.** Build two targets from the same experience, distinguish sampling from bootstrapping and handle an episode boundary correctly.

## 5.2 Monte Carlo Prediction

A complete episode yields an observed return $G_t$ for every visited step. If the policy is fixed and the state is sufficient, a return sampled from a visit to $s$ has conditional expectation $V^\pi(s)$. Monte Carlo (MC) uses the return as the target,

$$
V(S_t)\leftarrow V(S_t)+\alpha\bigl[G_t-V(S_t)\bigr].
$$

With step size $1/n$ on visit $n$, this is the running average from Chapter 1. **First-visit MC** uses the first occurrence of a state in each episode. **Every-visit MC** uses every occurrence. The choices coincide in our two-step game because no state repeats. In a grid, returns from repeated visits within one episode can be strongly correlated.

An early action inherits the randomness of every later outcome in its return. If the gamble wins, a Monte Carlo update for Start uses 7.2 even though the expectation under the uniform policy is only 2.125. One unusually high target is compatible with a correct implementation.

## 5.3 Temporal-Difference Prediction

A one-step temporal-difference learner, TD(0), replaces the unknown tail of the return with a current estimate,

$$
Y_t=R_{t+1}+\gamma V(S_{t+1}),\qquad
\delta_t=Y_t-V(S_t),\qquad
V(S_t)\leftarrow V(S_t)+\alpha\delta_t.
$$

Here $V$ is the current estimate and $\delta_t$ is the **TD error**. Using one estimate inside the target for another is **bootstrapping**. If the next state is terminal, its continuation value is zero.

| Method | Where do the outcomes come from? | Where does the remaining value come from? |
|---|---|---|
| Iterative policy evaluation | Average using the known model | Current value estimates |
| Monte Carlo | Sampled episode | Rewards through the end |
| TD(0) | Sampled transition | Current value of the next state |

A TD update can be made immediately and can have less sampling variance. With an exact continuation value, the TD target has conditional mean $V^\pi(s)$ under policy $\pi$. An inaccurate continuation estimate can shift this mean. The relative benefit depends on the task, representation and step sizes.

### Worked example — Give both methods the same experience

Initially $V(\text{Start})=1$, $V(\text{Fork})=2$ and $\alpha=0.5$. Observe wait, then take three. Process TD in chronological order.

| Method | Start target | New Start estimate | New Fork estimate |
|---|---:|---:|---:|
| MC | $0+0.9(3)=2.7$ | $1+0.5(2.7-1)=1.85$ | $2+0.5(3-2)=2.5$ |
| TD(0) | $0+0.9(2)=1.8$ | $1+0.5(1.8-1)=1.4$ | $2+0.5(3-2)=2.5$ |

> **Stop and think.** Why does TD use 2 at Fork even though its new estimate is 2.5?
>
> **Answer.** When TD processes the first transition, the second transition has yet to occur. The new estimate of Fork can influence a later visit to Start.

## 5.4 Guided Lab — Learn from Identical Episodes

```python
def compare_prediction(episodes=4000, seed=22):
    rng = np.random.default_rng(seed)
    mc = np.zeros(3)
    td = np.zeros(3)
    visits = np.zeros(3, dtype=int)
    history = []
    for _ in range(episodes):
        episode = play_game(uniform_game, rng)
        gains = returns_to_go([row[2] for row in episode], GAME_DISCOUNT)
        for t, (state, action, reward, next_state) in enumerate(episode):
            visits[state] += 1
            alpha = 1.0 / visits[state]
            mc[state] += alpha * (gains[t] - mc[state])
            target = reward + GAME_DISCOUNT * td[next_state]
            td[state] += alpha * (target - td[state])
        history.append((mc[START], td[START]))
    return mc[:2], td[:2], np.asarray(history)


mc_v, td_v, prediction_history = compare_prediction()
print("Reference", uniform_v, "MC", mc_v, "TD", td_v)
assert np.isclose(mc_v[FORK], td_v[FORK])
for column, name in enumerate(("MC", "TD(0)")):
    plt.plot(np.arange(1, len(prediction_history) + 1),
             prediction_history[:, column], label=name)
plt.axhline(uniform_v[START], linestyle="--", color="black", label="Exact")
plt.xscale("log")
plt.xlabel("Episodes observed")
plt.ylabel("Estimated value of Start")
plt.legend()
plt.show()
```

MC and TD use separate arrays. For convenience we store each episode first, then apply TD in forward order using only its current transition. End starts at zero and is never updated. Fork has the same target in both methods on every visit. The two curves at Start need not rank the same way across seeds.

### Episode endings and collection limits

A **termination** is an ending defined by the task. A **truncation** occurs when data collection stops for an external reason, such as a notebook's step limit. Both may require a reset. For a one-step target, remove the future term only at termination. At truncation, use the actual last observation before reset. This distinction is also used by Gymnasium. [Handling time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

If a deadline is genuinely part of the task, include time remaining and treat reaching the deadline as termination. If an MC episode is cut short externally, its partial sum omits the unobserved tail. State explicitly how such episodes enter the analysis.

## 5.5 Practice and Check Your Understanding

### Exercise 5.1 — The last observation

**Instructions.** The reward is −1, the next value is 5 and $\gamma=0.9$. Compute the target for a true ending and for an external cutoff.

<details>
<summary>Solution</summary>

At termination the target is −1. At a cutoff the target is $-1+0.9(5)=3.5$. Using the reset observation in the second calculation would assign the continuation of a different episode.

</details>

### Exercise 5.2 — Between MC and TD

**Instructions.** Construct a two-step target using two observed rewards and one value estimate. What happens if the second reward ends the task?

<details>
<summary>Solution</summary>

The target is $R_{t+1}+\gamma R_{t+2}+\gamma^2V(S_{t+2})$. If the second reward ends the task, the final term vanishes. This is an example of an $n$-step return.

</details>

## 5.6 Project Checkpoint

Annotate a short trajectory with a return and a one-step TD target. Write down the rule for resetting the environment separately from the rule for zeroing the continuation.

## 5.7 What You Should Remember

Sampling chooses a realized outcome. Bootstrapping substitutes an estimate for part of the future. TD does both. Always ask which policy supplied the experience and which policy's value is being estimated.

**Explain it in three sentences.** Explain how two algorithms can observe the same transition yet move their estimates toward different numbers.

**Mathematical appendix.** [C · Bias, variance and multistep returns](#c-prediction-and-multistep-returns)

---

# 6. Learning to Act with SARSA and Q-Learning

## 6.1 Which Next Action Belongs in the Target?

At the next state, the current action estimates are 5 and −1. During exploration, the player chooses the second action. Should the previous choice be credited with a continuation value of 5 or −1?

Each answer corresponds to a different learning target. To choose between them, distinguish the **behavior policy**, which collects data, and the **target policy**, whose decisions the update evaluates or improves.

**Learning objectives.** Implement two one-step control rules, distinguish on-policy from off-policy learning, and explain how exploration can change the value of a route.

## 6.2 From Prediction to Control

Prediction estimates the value of a fixed policy. **Control** uses estimates to improve the policy. In tabular control, a row of $Q$ contains an estimate for each action. After a value update, a greedy or ε-greedy policy based on that row can make a different choice. Evaluation and improvement are now interleaved.

Both methods update $Q(S_t,A_t)$ by moving it toward a target $Y_t$,

$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+\alpha
\bigl[Y_t-Q(S_t,A_t)\bigr].
$$

For a nonterminal transition the targets are

$$
Y_t^{\text{SARSA}}=R_{t+1}+\gamma Q(S_{t+1},A_{t+1}),
$$

$$
Y_t^{\text{Q-learning}}=R_{t+1}+\gamma\max_b Q(S_{t+1},b).
$$

At a true terminal transition both reduce to the immediate reward.

- **SARSA** uses the action actually selected by the current behavior policy for the next state. Its name records the five quantities state, action, reward, next state, next action. In our lab it is on-policy.
- **Q-learning** takes the largest next-action estimate even when behavior explores. The target uses a greedy continuation while the data may come from a different policy. This is off-policy control.

**Why can a one-step Q-learning target use an exploratory transition?** Once the current state and action are given, the environment's transition law is the same whichever policy selected that action. The sampled reward and next state therefore supply a sample of the corresponding backup. The learner still needs experience with enough different state–action pairs.

Off-policy describes the relation between two policies. Offline learning describes learning from a fixed dataset without further interaction. Q-learning in this chapter is off-policy and collects fresh transitions online.

## 6.3 Worked Example — Same Transition, Different Update

Take current $Q=2$, reward $-1$, $\gamma=0.9$, $\alpha=0.2$ and the two next-action values from the opening question.

| Method | Target | TD error | Updated estimate |
|---|---:|---:|---:|
| SARSA, next action worth −1 | $-1+0.9(-1)=-1.9$ | −3.9 | 1.22 |
| Q-learning | $-1+0.9(5)=3.5$ | 1.5 | 2.30 |

The update changes direction. In a state where one exploratory choice is very costly, a policy that keeps exploring can have a much lower value than a greedy continuation.

> **Stop and think.** If the sampled next action is greedy, do the two formulas differ on this transition?
>
> **Answer.** With the same table and step size, they give exactly the same update. Their tables may already differ because of earlier experience.

## 6.4 Guided Lab — Implement the Two Targets

Start with the update inside the loop. Cover the reference and implement the terminal case, the SARSA case and the Q-learning case. Check the arithmetic above before training.

```python
def control_target(reward, terminated, next_values, next_action, method, gamma):
    if terminated:
        return reward
    if method == "sarsa":
        return reward + gamma * next_values[next_action]
    if method == "q_learning":
        return reward + gamma * next_values.max()
    raise ValueError("Unknown control method")


example = np.array([5.0, -1.0])
assert np.isclose(control_target(-1, False, example, 1, "sarsa", 0.9), -1.9)
assert np.isclose(control_target(-1, False, example, 1, "q_learning", 0.9), 3.5)
assert control_target(-1, True, example, None, "q_learning", 0.9) == -1
```

We give both agents the same **interaction budget**. One call to `grid_step` uses one interaction. Long unsuccessful episodes otherwise give some methods more experience per episode than others. We reset after 60 moves for practical collection and preserve the bootstrap for this cutoff.

```python
def train_table(method, seed, budget=3000, epsilon=0.2, alpha=0.15,
                slip=0.2, save_every=300):
    rng = np.random.default_rng(seed)
    q = np.zeros((6, 4))
    visits = np.zeros_like(q, dtype=int)
    checkpoints = {0: q.copy()}
    s, length = 0, 0
    a = epsilon_greedy(q[s], epsilon, rng)

    for step in range(1, budget + 1):
        next_s, reward, terminated = grid_step(s, a, rng, slip)
        length += 1
        visits[s, a] += 1
        next_a = None
        if method == "sarsa" and not terminated:
            next_a = epsilon_greedy(q[next_s], epsilon, rng)
        target = control_target(reward, terminated, q[next_s],
                                next_a, method, GAMMA)
        q[s, a] += alpha * (target - q[s, a])

        if step % save_every == 0 or step == budget:
            checkpoints[step] = q.copy()
        if terminated or length == 60:
            s, length = 0, 0
            a = epsilon_greedy(q[s], epsilon, rng)
        else:
            s = next_s
            a = next_a if method == "sarsa" else epsilon_greedy(q[s], epsilon, rng)

    return q, visits, checkpoints


for method in ("sarsa", "q_learning"):
    learned_q, visits, saved = train_table(method, seed=24)
    policy = learned_q.argmax(axis=1)
    print(method, "visits at state 1", visits[1])
    print("Greedy policy start value", evaluate_exact(policy, P, R)[0])
    show_policy(policy)
    assert visits.sum() == 3000
    assert np.allclose(learned_q[[PIT, GOAL]], 0)
```

### How to read the loop

For SARSA we sample the next action **once** before the update and then carry it forward. At an external cutoff it supplies a sampled continuation for the target even though collection restarts. For Q-learning, the target needs no sampled next action. Both methods choose a fresh action after a reset.

The printed value evaluates the **greedy policy extracted after training**. With fixed exploration, the SARSA estimates reflect exploratory behavior during learning. Compare the actual greedy policies through `evaluate_exact`. Comparing the maximum entries of the two learned tables would mix different targets and estimation errors.

### What does a stable table tell us?

The classical tabular Q-learning guarantee concerns unlimited repeated sampling of each relevant state–action pair and suitably decreasing step sizes. Here the budget is finite and the step size is constant. Test the extracted policy against the planning solution and report variation over runs. Matching the planner's decisions can occur well before the table is numerically accurate.

## 6.5 Practice and Check Your Understanding

### Exercise 6.1 — Average over the exploring policy

**Instructions.** With next values $[5,-1]$, two actions and $\epsilon=0.2$, compute the Expected SARSA target for reward −1 and $\gamma=0.9$.

<details>
<summary>Solution</summary>

The action probabilities are 0.9 and 0.1. The expected continuation is $0.9(5)+0.1(-1)=4.4$. The target is $-1+0.9(4.4)=2.96$. This removes the randomness of drawing the next action from the target while retaining the effect of exploration.

</details>

### Exercise 6.2 — When changing a table changes nothing

**Instructions.** A learned row is $[0.1,0.4,0.2,0.3]$ and the reference row is $[0.6,0.9,0.7,0.8]$. Compare the numerical errors and the decisions.

<details>
<summary>Solution</summary>

Every estimate is 0.5 too low. Both greedy policies select action 1. Conversely, a tiny numerical error can change a decision when two actions are nearly tied. Report a policy metric alongside value error.

</details>

## 6.6 Project Checkpoint

Run both methods under a fixed budget. Save visit counts and greedy actions. Select one disagreement or one close call and examine the action gap, next-state outcomes and frequency of visits.

## 6.7 What You Should Remember

**Explain it in three sentences.** Name the policy that generated the next action, the policy represented in the target and the policy used for final evaluation. Those three statements make a comparison of SARSA and Q-learning interpretable.

**Mathematical appendix.** [D · Control targets, coverage and importance sampling](#d-off-policy-learning-and-convergence)

---

# 7. Exploration and Reward Design

## 7.1 Two Ways to Learn the Wrong Behavior

Imagine that our game player always cashes out. A teammate proposes doubling the reward for reaching Fork. Before changing the game, ask two questions.

1. How many times did the agent try waiting and then taking three?
2. Under the reward already implemented, which plan has the highest expected return?

If the answer to the first is zero, the learner may lack useful experience. If the calculation in the second favors cashing out, the agent may be doing exactly what its objective asks.

**Learning objectives.** Diagnose limited coverage, distinguish a sparse signal from a misleading one and test whether a reward modification changes the preferred policy.

## 7.2 Exploration Over Several Decisions

An exploratory move can be valuable because it reaches a state where further choices become possible. This makes exploration over a long horizon harder than exploring three buttons. If a useful path requires four consecutive nongreedy choices and each is independently selected with probability 0.05, following that particular path from its start has probability $0.05^4=0.00000625$.

A large ε promotes broad sampling but can disrupt a promising sequence. A small ε exploits discoveries but may miss them altogether. A schedule can reduce ε over time. To judge a schedule, inspect **state–action visit counts** alongside reward. A heatmap full of empty cells tells a different story from a well-covered table whose policy optimizes an undesirable behavior.

**Sparse reward** means informative rewards are infrequent. **Delayed reward** means a consequence arrives after intervening decisions. **Credit assignment** asks which earlier decisions helped produce that consequence. A signal can be sparse, delayed, or both.

## 7.3 Guided Lab — Change Exploration Alone

Initialize cashing out at 0.1 and the other values at zero. Keep the game's rewards, estimator and budget fixed. Predict the number of times a purely greedy agent will reach Fork.

```python
def explore_game(epsilon, budget=1200, seed=30):
    rng = np.random.default_rng(seed)
    q = np.zeros((3, 2))
    q[START, 0] = 0.1
    visits = np.zeros((3, 2), dtype=int)
    s = START
    for _ in range(budget):
        a = epsilon_greedy(q[s], epsilon, rng)
        next_s, reward = game_step(s, a, rng)
        visits[s, a] += 1
        target = control_target(reward, next_s == END, q[next_s],
                                None, "q_learning", GAME_DISCOUNT)
        q[s, a] += (target - q[s, a]) / visits[s, a]
        s = START if next_s == END else next_s
    greedy = np.eye(2)[q[:2].argmax(axis=1)]
    return visits[:2], game_values(greedy)[0][START]


for epsilon in (0.0, 0.1, 0.5):
    counts, score = explore_game(epsilon)
    print("epsilon", epsilon, "counts", counts.tolist(), "exact value", score)
assert explore_game(0.0)[0][FORK].sum() == 0
```

The greedy learner sees a reward of 2 after cashing out. Its estimated value for waiting remains zero. No amount of repeating those same greedy choices reveals what the second turn offers. Inspect both counts at Fork under exploration. How much evidence supports the estimate for the noisy gamble?

## 7.4 Application 2 — A Reward That Counts Twice

A scientific survey needs new temperature information. In one round, two drones can request observations of zones A and B. The information values for the round are 8 and 6 points respectively. Assume a second simultaneous reading of the same zone adds no information. The pairs are unordered because the two instruments are interchangeable.

A programmer first adds the advertised zone value for **every reading**. The scientific objective counts **each distinct zone once**. Before training anything, list the complete action space.

| Pair | Reward per reading | Useful information | Duplicate readings |
|---|---:|---:|---:|
| A, A | 16 | 8 | 1 |
| A, B | 14 | 14 | 0 |
| B, B | 12 | 6 | 1 |

The first reward prefers A, A. Improving the agent's ability to maximize it can make the scientific result worse. This is **reward misspecification**. The simplest diagnosis is to find two feasible outcomes that the reward and intended metric rank in opposite orders.

```python
pairs = (("A", "A"), ("A", "B"), ("B", "B"))
information = {"A": 8, "B": 6}

def survey_scores(pair, weights):
    per_reading = sum(weights[z] for z in pair)
    useful = sum(weights[z] for z in set(pair))
    duplicates = len(pair) - len(set(pair))
    return per_reading, useful, duplicates


scores = np.array([survey_scores(pair, information) for pair in pairs])
assert pairs[scores[:, 0].argmax()] == ("A", "A")
assert pairs[scores[:, 1].argmax()] == ("A", "B")
```

A single-round enumeration suffices to expose the error. A sequential model becomes useful when earlier measurements change the value or availability of later ones. If independent repeated readings reduce noise, their marginal value may be positive. Define that value from the measurement task.

### Does extra feedback change what is optimal?

A bonus for every step can make a loop more attractive than finishing. To check a proposed change, calculate the new return for two competing trajectories from the same start. A change that adds exactly the same total to every trajectory from that start preserves their ranking. Appendix E shows how to construct such a change.

## 7.5 Practice and Check Your Understanding

### Exercise 7.1 — A tempting loop

**Instructions.** In a game with $\gamma=0.9$, finishing now pays 1. A repeatable move pays 0.2 and returns to the same state. What does the discounted objective prefer?

<details>
<summary>Solution</summary>

Looping forever yields $0.2/(1-0.9)=2$. Even looping once and then finishing yields $0.2+0.9(1)=1.1$. If quick completion matters, the reward ranks these options incorrectly.

</details>

### Exercise 7.2 — Diagnose before tuning

**Instructions.** One team reports zero visits to an important state. Another reaches it reliably and repeatedly collects a bonus without completing the game. Propose one controlled test for each team.

<details>
<summary>Correction guidance</summary>

For the first, increase exploration while keeping the reward fixed and compare visit counts. For the second, calculate the discounted returns of completing and collecting the bonus repeatedly. Remove the bonus in a second run and compare completion rates under the same evaluation metric.

</details>

## 7.6 Project Checkpoint

Save an episode that gave your agent poor results. State which observation would distinguish insufficient exploration from a problem with the reward. Change one factor, then repeat the comparison with the original external metric.

## 7.7 What You Should Remember

The training reward determines what success means to the learner. Visit counts tell you what it had a chance to discover. An independently defined outcome metric lets you test whether those discoveries serve the intended goal.

**Explain it in three sentences.** Describe one failed behavior, a plausible cause and the single intervention that would test your explanation.

**Mathematical appendix.** [E · Potential-based reward shaping](#e-reward-transformations-and-evaluation)

---

# 8. Evaluating a Reinforcement Learning Agent

## 8.1 Which Score Are We Talking About?

One team trains a cautious, exploratory policy. Another quickly finds a profitable route and exploits it. At the end, their frozen greedy policies are identical. Are their results the same?

For an application that pays for mistakes during learning, the rewards collected during training matter. For a policy trained in simulation and used later, the performance of the frozen policy may matter more. The question determines what to measure.

**Learning objectives.** Separate training, validation and test, compare equal interaction budgets, and distinguish variation across training runs from variation across evaluation episodes.

## 8.2 Three Questions, Three Measurements

| Question | Measurement | What must be specified? |
|---|---|---|
| How much reward did the agent collect while learning? | Realized reward or return under the changing behavior policy | Exploration, resets and time spent interacting |
| How quickly did it learn useful decisions? | Evaluate frozen checkpoints against training interaction count | Common checkpoint schedule and validation conditions |
| How well does the final policy work? | Return and task outcomes over held-out episodes | Start distribution, action selection, horizon and test conditions |

With a model we can compute $V^\pi(0)$ exactly for each frozen grid policy. This eliminates rollout noise for that particular model. It leaves training variability and uncertainty about whether the model represents another setting.

When only a simulator is available, estimate the expected return for each training run separately. With $M$ independently trained policies and $K$ evaluation episodes per policy, define

$$
\bar G_i=\frac{1}{K}\sum_{j=1}^K G_{ij},
\qquad
\bar G=\frac{1}{M}\sum_{i=1}^M \bar G_i.
$$

Episodes sharing a learned policy have a common source of variation. Increasing $K$ helps estimate one policy's performance. Increasing $M$ reveals how reliably the training procedure finds good policies.

### Worked example — The unit of replication

Three independent training runs have mean test returns 0.4, 0.7 and 0.7. The mean is 0.6 and the sample standard deviation across runs is about 0.173. If each policy played 100 episodes, there were still only three independent training runs. Reporting the best of the three would hide the weak run.

> **Stop and think.** What if every one of the 300 episodes starts from the same deterministic state and follows exactly the same path for its policy?
>
> **Answer.** Replaying a deterministic trajectory adds no information about unfamiliar starts or training variability. Vary the source of uncertainty relevant to the claim.

## 8.3 Guided Lab — Validation Curves

We give each method 3,000 interactions. At each saved checkpoint, freeze the table and use its greedy policy. Compare exact values under the training dynamics. These are **validation curves**. The planner and the hand-written rule are references. The planner has privileged access to the model.

```python
BUDGET = 3000
DEV_SEEDS = range(10, 16)

def validation_curve(checkpoints):
    steps = sorted(checkpoints)
    values = [
        evaluate_exact(checkpoints[n].argmax(axis=1), P, R)[0]
        for n in steps
    ]
    return np.array(steps), np.array(values)


for method in ("sarsa", "q_learning"):
    rows = []
    for seed in DEV_SEEDS:
        _, _, checkpoints = train_table(method, seed, budget=BUDGET)
        steps, values = validation_curve(checkpoints)
        rows.append(values)
    runs = np.array(rows)
    mean = runs.mean(axis=0)
    spread = runs.std(axis=0, ddof=1)
    line, = plt.plot(steps, mean, label=method)
    plt.fill_between(steps, mean - spread, mean + spread,
                     alpha=0.18, color=line.get_color())
plt.axhline(v_rule[0], color="gray", linestyle=":", label="Rule")
plt.axhline(v_star[0], color="black", linestyle="--", label="Planner")
plt.xlabel("Training interactions")
plt.ylabel("Exact start value of frozen greedy policy")
plt.legend()
plt.show()
```

The band shows one sample standard deviation across training runs. It describes dispersion and can extend above the optimum. The initial table is tied everywhere and evaluation uses the first maximizing action. The starting point therefore measures a specific tie rule. If the lines overlap, inspect per-run policies and the first few hundred interactions.

## 8.4 Evaluate Episodes and Inspect Failures

A trajectory can explain a difference hidden in average return. The next evaluator records the actual rewards, whether the player reached Goal or Pit, and whether the collection limit was reached.

```python
def rollout(policy, seed, slip=0.2, limit=100):
    rng = np.random.default_rng(seed)
    s = 0
    episode = []
    for _ in range(limit):
        a = int(policy[s])
        next_s, reward, terminated = grid_step(s, a, rng, slip)
        episode.append((s, a, reward, next_s))
        s = next_s
        if terminated:
            break
    result = "goal" if s == GOAL else "pit" if s == PIT else "cutoff"
    observed_return = returns_to_go([row[2] for row in episode], GAMMA)[0]
    return observed_return, result, episode


def evaluate_rollouts(policy, seeds, slip):
    outcomes = [rollout(policy, seed, slip) for seed in seeds]
    mean_return = np.mean([g for g, _, _ in outcomes])
    goal_rate = np.mean([label == "goal" for _, label, _ in outcomes])
    cutoff_rate = np.mean([label == "cutoff" for _, label, _ in outcomes])
    return np.array([mean_return, goal_rate, cutoff_rate])


validation_scenarios = range(1000, 1200)
for label, policy in (("Rule", baseline), ("Planner", planner)):
    print(label, "return, goal, cutoff",
          evaluate_rollouts(policy, validation_scenarios, 0.2))

for seed in validation_scenarios:
    score, outcome, trace = rollout(baseline, seed)
    if outcome == "pit":
        print("Example failure", seed, trace, round(score, 3))
        break
```

**Interpretation.** A cutoff leaves an observed prefix of the discounted return. Report its rate. With bounded absolute reward of 1, the omitted tail after 100 steps is at most $\gamma^{100}/(1-\gamma)$ in absolute value. For complete episodes there is no missing tail. Exact values always refer to the full discounted task.

**Trace a failure.** In validation scenario 1020 the rule requests right at 0 and lands at 1. It then requests down but lands in Pit. Its return is $-0.04+0.95(-1)=-0.99$. Distinguish the action requested at state 1 from the realized move. Now replay `rollout(planner, 1020)` and compare the first choice.

**Pairing.** Give competing frozen policies the same episode seeds. Our sampler draws the same underlying random events at each step even if states differ. A slip can still have different consequences for different actions. Compare per-run differences and inspect both traces for one shared seed.

## 8.5 A Protocol to Freeze Before the Final Test

1. Choose the deployment policy, including its tie rule and whether exploration stays active.
2. Select hyperparameters and checkpoints using development runs. Keep track of trials and their cost.
3. Reserve fresh training seeds and evaluation scenarios. Test nominal dynamics and a named change in slip probability separately.
4. Report interaction counts, run-level scores and a failure metric alongside the average. Add runtime if computational cost matters.
5. If test results lead to a design change, treat them as development evidence and use a fresh test for the revised claim.

On our grid the planner gives a known reference for each slip rate. A change in slip tests robustness to changed transitions. Generalization to larger grids, new tasks or different state encodings would require additional experiments. For a discussion of aggregate scores and uncertainty across RL benchmarks, see [Agarwal et al., 2021](https://arxiv.org/abs/2108.13264).

## 8.6 Practice and Check Your Understanding

### Exercise 8.1 — A good-looking learning curve

**Instructions.** A team trains with decreasing ε and plots the rewards collected during training. The curve rises. Give two explanations and one experiment that distinguishes them.

<details>
<summary>Solution</summary>

The action rankings may have improved. The agent may also have become less random while preserving the same rankings. Evaluate saved policies using an identical greedy selection rule and the same validation scenarios at every checkpoint.

</details>

### Exercise 8.2 — Paired outcomes

**Instructions.** Across four independent runs, method A minus method B yields $[0.10,0.08,-0.06,0.00]$. Summarize the evidence.

<details>
<summary>Solution</summary>

The mean difference is 0.03. Two runs favor A, one favors B and one ties. The direction varies, and four observations support only a limited claim. Show the individual differences and examine the negative case.

</details>

## 8.7 Project Checkpoint — Day 2

Write the protocol before opening Chapter 12's final comparison. Include the metric, budget, seeds, baseline, cutoff rule and one reason a higher average might be unacceptable. Decide which training choices you will select using validation.

## 8.8 What You Should Remember

Name the policy being measured, the situations it encounters and the source of each error bar. A training curve, an exact model value and a held-out episode average answer different questions.

**Explain it in three sentences.** What would 1,000 more episodes tell you? What would ten more training runs tell you? Which expense matches your uncertainty?

**Mathematical appendix.** [E · Performance gaps and uncertainty across runs](#e-reward-transformations-and-evaluation)

---

# 9. From Q-Tables to Deep Q-Networks

## 9.1 What Should Change in a State We Have Never Visited?

A table stores a separate number for every state–action pair. Improve one entry and the others stay exactly as they were. What if two states have something in common?

Suppose a state contains six quantities, each recorded in 20 bins. Four actions require $4\times20^6=256$ million table entries. Many combinations may never occur during training. We would like experience in one state to influence estimates in related states.

In supervised regression you chose features and a function family. We make the same choice here for $Q_\theta(s,a)$. Nearby feature vectors may then share information. A wall or a sudden change in reward can make two neighboring states behave very differently.

**Learning objectives.** Explain parameter sharing, construct a DQN regression target, identify which parameters receive gradients, and test the effect of replay and target updates.

## 9.2 From One Table Entry to Shared Parameters

A gradient collects one derivative per adjustable weight. For a small parameter change $\Delta\theta$, the first-order change in a prediction $f_\theta$ is approximately $(\nabla_\theta f_\theta)^\top\Delta\theta$. Following the negative loss gradient locally reduces the loss for a sufficiently small step when the gradient is nonzero. Following the positive objective gradient locally increases the objective under the same conditions.

Start with a linear estimate $Q_\theta(s,a)=\theta_a^\top x(s)$. Holding a scalar target $y$ fixed, the loss is $\frac12(Q_\theta(s,a)-y)^2$. Gradient descent gives

$$
\theta_a\leftarrow\theta_a+\alpha\bigl[y-Q_\theta(s,a)\bigr]x(s).
$$

After one update, the change at another state $u$ for that action is

$$
\Delta Q_\theta(u,a)=\alpha\bigl[y-Q_\theta(s,a)\bigr]x(s)^\top x(u).
$$

**Worked example.** Let $x(s)=(1,0.5)$, $x(u)=(1,0)$, error $y-Q=2$ and $\alpha=0.1$. The weight change is $(0.2,0.1)$. The estimate changes by $0.25$ at $s$ and $0.2$ at $u$, even if $u$ was absent from the training batch.

> **Stop and think.** What happens when each state has its own one-hot feature vector?
>
> **Answer.** Distinct vectors have dot product zero. In this linear model with separate action weights and no shared bias, the update is exactly tabular.

## 9.3 The DQN Learning Problem

A **Deep Q-Network** produces one estimated value per discrete action. The policy can explore using these values during collection and choose a greedy action during evaluation. The learning target comes from a one-step Q-learning backup.

Store transitions $(s_i,a_i,r_i,s'_i,d_i)$, with $d_i=1$ at a true termination and zero otherwise. For a batch of $B$ transitions,

$$
y_i=r_i+\gamma(1-d_i)\max_b Q_{\bar\theta}(s'_i,b),
$$

$$
L(\theta)=\frac{1}{2B}\sum_{i=1}^{B}
\bigl[Q_\theta(s_i,a_i)-y_i\bigr]^2.
$$

The **online network** has weights $\theta$. The **target network** has a periodically refreshed copy $\bar\theta$. During the update, treat the target as a constant. This is a **semi-gradient** update. Our demonstration uses squared error and plain gradient descent.

| Problem in online training | Mechanism | Trade-off |
|---|---|---|
| Consecutive samples come from the same short trajectory | Random minibatches from a replay buffer | Older experience can remain influential |
| Every update can immediately change the next regression target | A separate target network copied at intervals | Targets may lag behind current estimates |
| Only one action was tried in each transition | Gather the output for the recorded action in the loss | Shared hidden weights can still affect other outputs |

```mermaid
flowchart TD
    E["Collect a transition"] --> B["Replay buffer"]
    B --> X["Sample a minibatch"]
    X --> P["Online values for recorded actions"]
    X --> T["Targets from rewards and frozen network"]
    P --> L["Regression loss"]
    T --> L
    L --> U["Update online weights"]
    U -->|Periodic copy| T
```

Replay and target networks were central to the DQN experiments of [Mnih et al., 2015](https://doi.org/10.1038/nature14236). Our small implementation keeps the mechanism visible on CPU. It uses coordinates and a multilayer perceptron.

### Worked example — Follow one output

For action 1, the online estimate is 0.2. The reward is −0.04, the largest target-network estimate at the next state is 0.8 and $\gamma=0.95$. The target is $-0.04+0.95(0.8)=0.72$. The prediction error in the loss is $0.2-0.72=-0.52$, so a descent step pushes the selected output upward. At termination the same reward would give target −0.04.

## 9.4 Guided Lab — Trace a Small DQN

Keep the grid fixed so we can check the learned decisions against the exact planner. The network is deliberately larger than a six-cell table. The experiment illustrates how fitting changes when states share parameters. It also lets us measure whether the extra complexity buys anything here.

### Part A — Read the shapes

Encode each square by its row and column scaled to $[-1,1]$. For a batch of $B$ states, the shapes are $(B,2)$, $(B,16)$, $(B,16)$ and $(B,4)$. Hidden layers use $\tanh$. The last layer is linear because action values can be negative and need not sum to one.

```python
GRID_FEATURES = np.array([[2 * (s // 3) - 1, (s % 3) - 1]
                          for s in range(6)], dtype=float)

def make_network(rng):
    return {
        "w1": rng.normal(0, 0.5, (2, 16)), "b1": np.zeros(16),
        "w2": rng.normal(0, 0.25, (16, 16)), "b2": np.zeros(16),
        "w3": rng.normal(0, 0.10, (16, 4)), "b3": np.zeros(4),
    }


def copy_network(weights):
    return {name: array.copy() for name, array in weights.items()}


def forward(weights, x):
    h1 = np.tanh(x @ weights["w1"] + weights["b1"])
    h2 = np.tanh(h1 @ weights["w2"] + weights["b2"])
    q = h2 @ weights["w3"] + weights["b3"]
    return q, h1, h2
```

### Part B — Trace one gradient

`d_out` contains a zero for every output with no direct target in the sample. The derivative of $\tanh(z)$ is $1-\tanh^2(z)$. Each matrix multiplication below applies the chain rule to one layer. Read the first five lines carefully. The backpropagation details can be studied independently after class.

```python
def regression_gradient(weights, x, actions, targets):
    q, h1, h2 = forward(weights, x)
    rows = np.arange(len(actions))
    errors = q[rows, actions] - targets
    d_out = np.zeros_like(q)
    d_out[rows, actions] = errors / len(actions)
    d2 = (d_out @ weights["w3"].T) * (1.0 - h2**2)
    d1 = (d2 @ weights["w2"].T) * (1.0 - h1**2)
    gradients = {
        "w3": h2.T @ d_out, "b3": d_out.sum(axis=0),
        "w2": h1.T @ d2, "b2": d2.sum(axis=0),
        "w1": x.T @ d1, "b1": d1.sum(axis=0),
    }
    return 0.5 * np.mean(errors**2), gradients


weights = make_network(np.random.default_rng(5))
frozen = copy_network(weights)
x = GRID_FEATURES[[0]]
actions = np.array([RIGHT])
targets = np.array([0.72])
before, gradient = regression_gradient(weights, x, actions, targets)
for name in weights:
    weights[name] -= 0.01 * gradient[name]
after, _ = regression_gradient(weights, x, actions, targets)
assert after < before
assert not np.shares_memory(weights["w1"], frozen["w1"])
print("Fixed-target loss", before, "to", after)
```

### Part C — Collect, replay, fit and refresh

The buffer keeps the latest 1,000 transitions. After 64 initial interactions, the model takes one gradient step every four interactions. Refresh intervals are measured in **environment steps**. Replay samples include the true termination flag, and a cutoff still keeps the pre-reset next state.

```python
def train_dqn(seed, budget=3000, sync_every=100, replay=True, slip=0.2):
    rng = np.random.default_rng(seed)
    online = make_network(rng)
    target_net = copy_network(online)
    capacity, batch_size = 1000, 32
    memory = np.empty((capacity, 5))
    checkpoints = {0: forward(online, GRID_FEATURES)[0]}
    s, length = 0, 0

    for step in range(1, budget + 1):
        values = forward(online, GRID_FEATURES[s])[0]
        a = epsilon_greedy(values, 0.2, rng)
        next_s, reward, terminated = grid_step(s, a, rng, slip)
        memory[(step - 1) % capacity] = (s, a, reward, next_s, terminated)
        length += 1

        if step >= 64 and step % 4 == 0:
            if replay:
                indices = rng.choice(min(step, capacity), batch_size, replace=False)
            else:
                indices = np.arange(step - batch_size, step) % capacity
            states, acts, rewards, successors, ends = memory[indices].T
            features = GRID_FEATURES[states.astype(int)]
            next_features = GRID_FEATURES[successors.astype(int)]
            next_q = forward(target_net, next_features)[0]
            targets = rewards + GAMMA * (1.0 - ends) * next_q.max(axis=1)
            loss, gradients = regression_gradient(
                online, features, acts.astype(int), targets
            )
            if not np.isfinite(loss):
                raise FloatingPointError("Non-finite DQN loss")
            for name in online:
                online[name] -= 0.04 * gradients[name]

        if step % sync_every == 0:
            target_net = copy_network(online)
        if step % 300 == 0 or step == budget:
            checkpoints[step] = forward(online, GRID_FEATURES)[0]
        if terminated or length == 60:
            s, length = 0, 0
        else:
            s = next_s

    return checkpoints[budget], checkpoints


dqn_values, dqn_history = train_dqn(seed=10, budget=BUDGET)
tab_values, _, tab_history = train_table("q_learning", seed=10, budget=BUDGET)
for name, saved in (("DQN", dqn_history), ("Table", tab_history)):
    steps, values = validation_curve(saved)
    plt.plot(steps, values, marker=".", label=name)
plt.axhline(v_star[0], color="black", linestyle="--", label="Planner")
plt.xlabel("Training interactions")
plt.ylabel("Exact start value of frozen greedy policy")
plt.legend()
plt.show()
print("State 0", "DQN", dqn_values[0], "table", tab_values[0], "exact", q_star[0])
```

**Read the result.** A low regression loss can coexist with a poor policy if the buffer rarely visits an important action. A good policy can coexist with imperfect values. Compare the top two actions, the exact value of the induced policy and the training cost.

**Example from the reference run.** At state 0 the network ranks down first and the table ranks right first. Under optimal continuation those actions are worth about 0.762 and 0.691. This gap describes a first-move choice. To value each whole policy, evaluate what it actually does on later moves too.

**Controlled experiment.** Compare `sync_every=1` with `sync_every=100` across the development seeds. In a separate run, set `replay=False` to use the latest contiguous minibatch, keeping the batch size and update frequency fixed. This second intervention changes both temporal correlation and the age of the samples. Identify the evidence you would need to distinguish their effects.

## 9.5 Practice and Check Your Understanding

### Exercise 9.1 — Find the accidental shared weights

**Instructions.** A student writes `target_net = online.copy()`. Why might the target change after every gradient step?

<details>
<summary>Solution</summary>

The dictionary is new but its arrays are shared. In-place updates mutate those same arrays. Copy every array and check that it shares no memory with its online counterpart.

</details>

### Exercise 9.2 — A small maximum with a large bias

**Instructions.** Two actions both have true value zero. Each estimate independently equals +1 or −1 with equal probability. Find the expected maximum of the two estimates.

<details>
<summary>Solution</summary>

Only the pair $(-1,-1)$ has maximum −1. The other three pairs have maximum +1. The expected maximum is $0.75-0.25=0.5$. Even unbiased estimates can yield an upward-biased maximum. Double DQN separates action selection by the online network from evaluation of that selected action by the target network.

</details>

## 9.6 Project Checkpoint

Compare the table and network at a fixed interaction budget. Include the parameter counts, one action ranking and the cost of final inference. Decide whether this experiment supports using the network on this grid.

## 9.7 What You Should Remember

A shared function changes many predictions together. Replay changes the samples used for updates. A target network changes how fast regression targets move. Off-policy learning, bootstrapping and function approximation together can lead to unstable estimates. Inspect policy behavior even when the loss looks well behaved.

**Explain it in three sentences.** Trace a stored transition through the target network, the selected online output and the gradient step.

**Mathematical appendix.** [F · Semi-gradients and instability](#f-function-approximation-and-stability)

---

# 10. Learning a Policy Directly

## 10.1 What If the Model Outputs Action Probabilities?

So far we have used a value estimate to decide which move to take. Suppose a model instead says, “Wait with probability 0.6.” After a successful episode, how should that probability change? How much of the success belongs to the first decision?

A **policy gradient** changes parameters in the direction of increasing expected return. We will build a policy with just two parameters and verify its gradient against the exact answer from Chapter 3.

**Learning objectives.** Parameterize a stochastic policy, derive a score-function update, compute a REINFORCE step and explain why a state-dependent baseline can help.

## 10.2 A Policy With Two Parameters

At each state of the two-step game, let $\theta_s$ be a scalar **logit**. The sigmoid maps it to the probability of taking action 1,

$$
p_s=\pi_\theta(1\mid s)=\frac{1}{1+\exp(-\theta_s)},
\qquad \pi_\theta(0\mid s)=1-p_s.
$$

At Start, action 1 means wait. At Fork, it means gamble. Setting both logits to zero gives the uniform policy. For more than two actions, a common choice is softmax over one logit per action.

For sampled action $a\in\{0,1\}$, the log probability is $a\log p_s+(1-a)\log(1-p_s)$. Because $dp_s/d\theta_s=p_s(1-p_s)$, differentiation yields

$$
\frac{\partial}{\partial\theta_s}\log\pi_\theta(a\mid s)=a-p_s.
$$

This derivative tells us how to change the logit to make the recorded choice more likely. For action 1 it is positive. For action 0 it is negative. A second quantity must tell us whether making that choice more likely would be useful.

## 10.3 The REINFORCE Update

We want to maximize $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[G_0]$. Keep the policy fixed while sampling an episode. At each visited state, multiply the direction that makes the observed action more likely by the return from that point. Add these contributions and take a small ascent step.

In our finite game, the environment and start distribution are independent of the policy parameters. The following random vector has mean $\nabla_\theta J$ when the trajectory is drawn from the current differentiable policy,

$$
\hat g=\sum_{t=0}^{T-1}\gamma^t
\nabla_\theta\log\pi_\theta(A_t\mid S_t)\,G_t,
\qquad
\theta\leftarrow\theta+\alpha\hat g.
$$

This is a REINFORCE update for the discounted start-state objective used here. The outer $\gamma^t$ weights the decision's time from the start. The discounts inside $G_t$ weight future rewards relative to that decision. In a finite undiscounted game both factors become one. [Williams, 1992](https://doi.org/10.1007/BF00992696)

### Worked example — One trajectory can mislead

Start with $p_s=0.5$ at both states. Wait and take three. The returns are $(2.7,3)$. With step size 0.1, the changes in the two logits are

- **Start** gains $0.1(1-0.5)(2.7)=0.135$.
- **Fork** gains $0.1(0.9)(0-0.5)(3)=-0.135$.

Waiting and taking three both become more likely. Now suppose the player gambled and won. That episode would increase the probability of gambling even though the gamble is inferior in expectation. The justification for the method concerns the average gradient over trajectories.

## 10.4 Reduce Variance With a Baseline

Subtract a reference $b(s)$ from the observed return at state $s$. The actor now uses the signal $G_t-b(S_t)$. For our binary policy the score $A_t-p_s$ averages to zero at state $s$. The score multiplied by a fixed number $b(s)$ also averages to zero. Subtracting this reference therefore preserves the mean update.

An action-independent baseline can reduce variance. A common choice estimates the state's usual return. It gives the update a relative interpretation. The same positive payoff can be disappointing in a valuable state and encouraging in a difficult one.

> **Stop and think.** The player gambles and receives −2. What happens if the baseline is set equal to the observed return on every step?
>
> **Answer.** Every difference becomes zero. Use a state baseline fixed before the current action is sampled. In our code, read the old estimate before using the episode to update it.

## 10.5 Guided Lab — Check the Gradient Before Training

For an exact check, write $p$ for the probability of waiting and $q$ for the probability of gambling. The value of Fork is $3-q$. The start objective is

$$
J=2(1-p)+0.9p(3-q).
$$

At $p=q=0.5$, the derivatives with respect to the **logits** are

$$
\frac{\partial J}{\partial\theta_{\text{Start}}}
=p(1-p)[0.9(3-q)-2]=0.0625,
$$

$$
\frac{\partial J}{\partial\theta_{\text{Fork}}}
=-0.9p\,q(1-q)=-0.1125.
$$

The factor $p$ in the second derivative reflects the probability of reaching Fork. We can independently approximate both derivatives by perturbing one parameter at a time.

```python
def game_policy(logits):
    p = np.exp(-np.logaddexp(0.0, -np.asarray(logits)))
    return np.column_stack((1.0 - p, p))


def objective(logits):
    values, _ = game_values(game_policy(logits))
    return values[START]


def reinforce_gradient(episode, probabilities, reference):
    gains = returns_to_go([row[2] for row in episode], GAME_DISCOUNT)
    gradient = np.zeros(2)
    for t, (state, action, reward, next_state) in enumerate(episode):
        signal = gains[t] - reference[state]
        score = action - probabilities[state, 1]
        gradient[state] += GAME_DISCOUNT**t * score * signal
    return gradient, gains


origin = np.zeros(2)
h = 1e-5
numerical = np.array([
    (objective(origin + h * axis) - objective(origin - h * axis)) / (2 * h)
    for axis in np.eye(2)
])
assert np.allclose(numerical, [0.0625, -0.1125])

# Enumerate all four episodes under the uniform policy.
wait_move = (START, 1, 0.0, FORK)
paths = [
    (0.50, [(START, 0, 2.0, END)]),
    (0.25, [wait_move, (FORK, 0, 3.0, END)]),
    (0.10, [wait_move, (FORK, 1, 8.0, END)]),
    (0.15, [wait_move, (FORK, 1, -2.0, END)]),
]
for reference in (np.zeros(2), uniform_v):
    average = np.zeros(2)
    second_moment = np.zeros(2)
    for probability, episode in paths:
        g, _ = reinforce_gradient(episode, uniform_game, reference)
        average += probability * g
        second_moment += probability * g**2
    print("Mean", average, "variance", second_moment - average**2)
    assert np.allclose(average, numerical)
```

**Read the check.** The finite difference, analytical derivative and probability-weighted sample gradient agree. Inspect the two variance vectors. They show the effect of using the exact state value as a baseline at this particular policy.

### Learn from sampled trajectories

The next learner uses a moving estimate of the state return. The known model is used only for the evaluation curve. The policy is held fixed while a complete episode is sampled and its gradient computed.

```python
def train_reinforce(seed, episodes=2500, use_baseline=True):
    rng = np.random.default_rng(seed)
    logits = np.zeros(2)
    reference = np.zeros(2)
    history = [(0, objective(logits))]
    steps = 0
    for _ in range(episodes):
        probabilities = game_policy(logits)
        episode = play_game(probabilities, rng)
        gradient, gains = reinforce_gradient(episode, probabilities, reference)
        logits += 0.06 * gradient
        if use_baseline:
            for t, (state, action, reward, next_state) in enumerate(episode):
                reference[state] += 0.05 * (gains[t] - reference[state])
        steps += len(episode)
        history.append((steps, objective(logits)))
    return game_policy(logits), np.array(history)


pg_policy, pg_history = train_reinforce(seed=42)
print("Probability of waiting and gambling respectively", pg_policy[:, 1])
print("Expected return of stochastic policy", pg_history[-1, 1])
```

Here we evaluate the stochastic policy as trained. Replacing each row by its most likely action would evaluate a different policy. In particular, a deterministic greedy version can already choose the optimal pair of moves while the stochastic version still occasionally gambles.

## 10.6 Practice and Check Your Understanding

### Exercise 10.1 — Baseline arithmetic

**Instructions.** Repeat the wait-and-take-three update with baselines 2.125 and 2.5, step size 0.1 and both probabilities equal to 0.5.

<details>
<summary>Solution</summary>

The Start change is $0.1(0.5)(2.7-2.125)=0.02875$. The Fork change is $0.1(0.9)(-0.5)(3-2.5)=-0.0225$. Both changes are smaller than in the uncentered example.

</details>

### Exercise 10.2 — A different game

**Instructions.** Keep the uniform policy, but lower the discount to 0.5. What happens to the sign of the Start derivative?

<details>
<summary>Solution</summary>

It becomes $0.25[0.5(2.5)-2]=-0.1875$. Waiting becomes less attractive. The objective changed while the transition and reward model stayed fixed.

</details>

## 10.7 Project Checkpoint

Keep one exact gradient check from the game. In your project notes, explain the difference between a network that outputs four action values and one that outputs four action probabilities. Give a concrete rule for turning each output into a decision.

## 10.8 What You Should Remember

REINFORCE increases or decreases action probabilities using observed returns. Its gradient estimate can be noisy. A state baseline can center the signal while preserving the expected gradient. The next chapter asks what happens when we also use a value estimate for the future.

**Explain it in three sentences.** Explain why a gradient can be estimated without differentiating the environment. What is random? What does the baseline change?

**Mathematical appendix.** [G · Policy gradient theorem and baselines](#g-policy-gradients-and-baselines)

---

# 11. Actor-Critic Methods

## 11.1 Can the Player Update Before the Episode Ends?

REINFORCE with a state baseline still waits for the observed return. TD(0) already taught us how to estimate the continuation after one step. Combining the two ideas gives an **actor–critic** method.

The **actor** is the policy $\pi_\theta$. The **critic** estimates the value of following that policy, here $V_w$. The critic is learning a moving target because the actor changes which actions are taken.

**Learning objectives.** Relate a TD error to advantage, distinguish the actor update from the critic update and recognize the cost of relying on an inaccurate critic.

## 11.2 One Transition, Two Updates

For a transition with true termination indicator $d$, compute

$$
\delta_t=R_{t+1}+\gamma(1-d)V_w(S_{t+1})-V_w(S_t).
$$

For the one-step method in this course, the updates are

$$
w\leftarrow w+\beta\delta_t\nabla_w V_w(S_t),
$$

$$
\theta\leftarrow\theta+\alpha\gamma^t\delta_t
\nabla_\theta\log\pi_\theta(A_t\mid S_t).
$$

Here $\alpha$ and $\beta$ are the actor and critic step sizes. The critic adjusts its prediction toward the TD target. The actor uses the same error as an estimate of how much better or worse the chosen action was than expected. Both use the error calculated **before** either parameter update. The critic target and the actor's advantage estimate are treated as constants in their respective gradients.

### Why is a TD error an advantage estimate?

Assume the policy is fixed for this calculation and $V_w=V^\pi$. Condition on the current state and action,

$$
\mathbb E[\delta_t\mid S_t=s,A_t=a]
=Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a).
$$

The equality follows from the Bellman equation in Chapter 3. A single TD error still contains environmental noise. With an approximate critic, even its conditional mean can differ from the true advantage.

```mermaid
flowchart TD
    S["Current state"] --> A["Actor selects an action"]
    A --> E["Reward and next state"]
    S --> V["Critic estimates current value"]
    E --> W["Critic estimates continuation"]
    E --> D["Compute TD error"]
    W --> D
    V --> D
    D --> C["Update value estimate"]
    D --> P["Update action probabilities"]
```

## 11.3 Worked Example — First Move, Immediate Feedback

At the uniform policy, the exact Start and Fork values are 2.125 and 2.5. After waiting, the reward is zero. The TD error is $0+0.9(2.5)-2.125=0.125$. With $\alpha=0.1$ and $\beta=0.2$, the Start logit increases by $0.1(0.5)(0.125)=0.00625$ and the Start value estimate increases by 0.025.

If the player had cashed out, the TD error would be $2-2.125=-0.125$. The log-probability derivative of action 0 is $-0.5$. The product again increases the probability of waiting. At this particular state, with this exact critic, both possible observations point the actor in the same direction.

> **Stop and think.** Suppose the critic initially assigns Fork value zero. What signal does waiting produce if the Start estimate is already 2.125?
>
> **Answer.** The error is −2.125. An inaccurate continuation estimate pushes the actor away from waiting. The critic needs visits to Fork to correct the error, and the actor influences how often those visits occur.

## 11.4 Guided Lab — Observe the Actor and the Critic

The critic has one scalar per state, with End fixed at zero. The actor uses the two logits from Chapter 10. Its step size is smaller than the critic's. That choice gives the value estimates time to adjust in this example.

```python
def train_actor_critic(seed, episodes=2500, alpha=0.04, beta=0.12):
    rng = np.random.default_rng(seed)
    logits = np.zeros(2)
    critic = np.zeros(3)
    history = [(0, objective(logits))]
    steps = 0
    for _ in range(episodes):
        state = START
        discount_weight = 1.0
        while state != END:
            probabilities = game_policy(logits)[state]
            action = int(rng.choice(2, p=probabilities))
            next_state, reward = game_step(state, action, rng)
            error = reward + GAME_DISCOUNT * critic[next_state] - critic[state]
            score = action - probabilities[1]
            critic[state] += beta * error
            logits[state] += alpha * discount_weight * error * score
            discount_weight *= GAME_DISCOUNT
            steps += 1
            state = next_state
        history.append((steps, objective(logits)))
    return game_policy(logits), critic[:2], np.array(history)


ac_policy, critic_v, ac_history = train_actor_critic(seed=42)
actual_v, _ = game_values(ac_policy)
print("Critic predictions", critic_v)
print("Exact values of current actor", actual_v)
print("Critic error", critic_v - actual_v)

common_end = min(pg_history[-1, 0], ac_history[-1, 0])
for name, history in (("REINFORCE + baseline", pg_history),
                      ("One-step actor-critic", ac_history)):
    keep = history[:, 0] <= common_end
    plt.plot(history[keep, 0], history[keep, 1], label=name)
plt.axhline(improved_v[START], color="black", linestyle="--", label="Optimal")
plt.xlabel("Training interactions")
plt.ylabel("Exact start value of stochastic policy")
plt.legend()
plt.show()
```

The trajectories can have different lengths. Plot against interactions and compare the shared range. The curve shows the value of the **actor**. The printed error compares the critic to the current actor's exact values. An actor can make good choices while its critic temporarily overestimates a state after a lucky outcome.

**Try it.** Repeat with `beta=0.005` and then `beta=0.5`, keeping the actor step size fixed. Compare several seeds. Plot or record critic error and the frequency of visiting Fork. Is the critic lagging, fluctuating or lacking data?

## 11.5 Going Further — From One Step to PPO

A one-step advantage estimate relies heavily on the critic. A full return minus a state baseline relies on more observed rewards. Between these extremes, one can accumulate several TD errors or use a multi-step return.

**Proximal Policy Optimization (PPO)** uses data from a recent policy and compares the probability of each recorded action under the updated and collection policies. In PPO-Clip, a clipped surrogate objective limits the incentive to change some probability ratios too far in the direction favored by an estimated advantage. The clipping acts on the objective. The size of the actual policy change still needs to be measured. [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)

A separate extension is **multi-agent RL**. Several interacting decision makers may each use a policy and have access to different observations. If one agent changes its policy, another may experience different outcomes for the same local choice. Our single-agent exercises isolate value estimation and control before introducing that complication.

## 11.6 Practice and Check Your Understanding

### Exercise 11.1 — A surprising success

**Instructions.** The player gambles at Fork and wins 8. The exact uniform-policy critic at Fork is 2.5. Calculate the sampled TD error and the true advantage of gambling.

<details>
<summary>Solution</summary>

The sampled error is $8-2.5=5.5$. The true advantage is $2-2.5=-0.5$. Averaging over winning and losing gives $0.4(5.5)+0.6(-4.5)=-0.5$. A positive update on one sampled win is compatible with a negative expected advantage.

</details>

### Exercise 11.2 — Two learned baselines

**Instructions.** Two implementations both learn a state value. The first updates the actor using $G_t-V_w(S_t)$. The second uses the one-step TD error. Which one requires future rewards from the episode? Which one depends on the critic at the next state?

<details>
<summary>Solution</summary>

The first needs the complete reward-to-go and uses the value at the current state for centering. The second uses the next state's estimated value and can update after one transition. A poor next-state estimate can bias its actor signal.

</details>

## 11.7 Project Checkpoint

Annotate one game transition with the critic prediction, TD error, sign of the actor update and exact advantage. Explain any disagreement between the sampled signal and expected advantage.

## 11.8 What You Should Remember

The critic estimates the consequences of following the current policy. The actor changes that policy. A good explanation of an actor–critic update identifies which quantities are sampled, which are estimated and which are held fixed when gradients are computed.

**Explain it in three sentences.** Why can one sampled TD error have the opposite sign to the true advantage? What error would remain even with an exact critic?

**Mathematical appendix.** [H · Critic error and actor bias](#h-actor-critic-and-policy-updates)

---

# 12. Experimental Review and Assessment

## 12.1 The Question Your Team Must Answer

**Given 3,000 interactions with the six-cell Gridworld, which method would you choose to learn a policy, and how reliably does it improve on the hand-written rule?**

Assume the learner can query the environment for sampled transitions during training. The exact model is available to the teaching team for analysis. Include a separate recommendation for the case where the full model is cheap and available to the decision maker.

By the end of the review, you should be able to defend a choice using the learning mechanism, experimental results and an example of a decision that mattered. Teams can earn full credit for recommending a simple rule or a planner.

## 12.2 Group Project Brief

Work in teams. Divide responsibility for the environment, the updates, the evaluation and the interpretation. Rotate the person explaining the code. Each member should be able to reconstruct one update without the notebook.

| Required item | What it should contain |
|---|---|
| Reproducible notebook | Setup, seeds, environment, baselines, training and evaluation cells in reading order |
| Decision table | Results for the fixed rule, model-based reference, tabular Q-learning and DQN under each test condition |
| One controlled experiment | Change exploration, sampling from replay, target refresh or the interaction budget on development cases |
| Annotated episode | State, action, reward, next state, a target calculation and an explanation of an alternative action |
| One-page recommendation | Preferred method, practical cost, one observed limitation and a test that could change the recommendation |

**Suggested 90-minute review.** Spend 20 minutes on individual questions, 15 on the frozen comparison, 40 on short team reviews and 15 on a class discussion. Prepare the notebook and the controlled experiment at the preceding checkpoints.

## 12.3 Guided Lab — The Frozen Comparison

This reference protocol uses six fresh training runs per learned method. It evaluates each frozen policy on 200 fresh episodes in each of two conditions. In the second condition, the probability of a random move increases from 0.20 to 0.35. The learned policies stay fixed. We also report the optimum recalculated for each condition as a reference bound.

In your own project, keep a fresh test set if you have already inspected these example seeds while designing a method. Use independent training seeds for selection and final fitting. Keep the final scenario list common across methods.

The exact value and the observed return complement one another. The first isolates policy quality for a specified model. The second comes from the same trials as the success and cutoff rates. Compute the standard deviation of the **exact values across training runs**. A fixed reference has no training variability.

```python
final_policies = {"Q-learning": [], "DQN": []}
for seed in range(700, 706):
    table, _, _ = train_table("q_learning", seed, budget=BUDGET)
    network, _ = train_dqn(seed, budget=BUDGET)
    final_policies["Q-learning"].append(table.argmax(axis=1))
    final_policies["DQN"].append(network.argmax(axis=1))

test_seeds = range(5000, 5200)
for slip in (0.20, 0.35):
    test_p, test_r = grid_model(slip)
    optimum, _, _ = value_iteration(test_p, test_r)
    methods = {"Rule": [baseline], "Nominal planner": [planner], **final_policies}
    print(f"\nSlip {slip:.2f} | model optimum {optimum[0]:.3f}")
    print("Method            Exact    SD    Sample   Goal     Pit  Cutoff")
    for name, policies in methods.items():
        exact = np.array([
            evaluate_exact(pol, test_p, test_r)[0] for pol in policies
        ])
        sampled = np.array([
            evaluate_rollouts(pol, test_seeds, slip) for pol in policies
        ])
        average, goal, cutoff = sampled.mean(axis=0)
        pit = 1.0 - goal - cutoff
        sd = f"{exact.std(ddof=1):.3f}" if len(policies) > 1 else "  —  "
        print(f"{name:16s} {exact.mean():6.3f}  {sd}  {average:6.3f}"
              f"  {goal:6.3f}  {pit:6.3f}  {cutoff:6.3f}")
        if len(policies) > 1:
            print("  Individual exact values", exact)
        assert np.all(exact <= optimum[0] + 1e-8)
```

### What to look for

- Under nominal conditions, the nominal planner's exact value should match the optimum. Its sample average can exceed or fall below it by chance.
- Under changed conditions, the nominal planner keeps its original actions. Its value can change even if those actions are still optimal.
- Identical policies produce identical outcomes on the shared random scenarios. Small score differences between learners can come from just one different decision in a subset of training runs.
- The same 200 scenarios are reused across methods and training runs for comparison. The reported spread excludes rollout uncertainty. It describes performance variation over fits for this specific model.
- The network has 388 trainable parameters and a second set of target weights during training. The allocated Q-table has 24 entries, of which 16 concern live states. For final use on a fixed finite grid, either method can export four greedy actions. Distinguish training cost from the cost of executing the exported policy.

### Check the action that actually changed

```python
for run, (tab, net) in enumerate(zip(final_policies["Q-learning"],
                                      final_policies["DQN"])):
    different = LIVE[tab[LIVE] != net[LIVE]]
    if len(different):
        state = int(different[0])
        print("Training run", run, "state", state)
        print("Chosen indices", tab[state], net[state])
        print("Optimal continuation values", q_star[state])
        break
else:
    print("All paired greedy policies agree on the four live states.")
```

If the learners agree, inspect the first disagreement with the hand-written rule. For a frozen policy $\pi$, calculate the regret of its action under an optimal continuation as $V^\star(s)-Q^\star(s,\pi(s))$. This measures a single local choice. The full performance gap $V^\star(0)-V^\pi(0)$ also reflects how often the policy visits different states and what it does afterwards.

<details>
<summary>Worked interpretation of the reference experiment</summary>

With the supplied seeds and package versions, the mean exact start values in the nominal condition are about 0.680 for the rule, 0.756 for Q-learning and 0.762 for DQN. With more frequent random moves they are 0.548, 0.671 and 0.683. These numbers summarize six training runs for each learner.

Inspect seed 701. Both learners start by going down. At state 1 the table sends the player left and the network sends it down. State 1 is off the intended bottom-row route, yet a slip can take the player there. In the nominal model, left and down have optimal-continuation values of about 0.610 and 0.765 at that state. This explains how two policies that appear identical on a typical successful episode can have different expected returns.

The nominal test episodes show no Pit visits for the planner. The task model still assigns positive probability to two consecutive slips to the right from Start. Zero observed failures in 200 trials gives a limited statement about rare failures.

</details>

### Application 3 — Would the survey recommendation transfer?

A team extended the distinct-zone reward from Chapter 7 to a multi-round survey and reports high training scores on sunny days. For an evaluation, freeze the learned policy and compare it to a fixed split of the zones. Reserve both ordinary days and days with less reliable observations. Measure the age of the oldest reading on the map, the average age and the number of duplicate requests.

**Discussion.** Suppose the average improves while the oldest zone goes unmeasured for longer. Which objective did the study establish? What requirement on the oldest reading would change your recommendation? The answer depends on the survey's use of the map. One summary statistic cannot settle that trade-off.

**Mathematical appendix.** [E · From local action gaps to the full policy gap](#e-reward-transformations-and-evaluation)

## 12.4 Suggested Project Rubric

| Criterion | Points | Evidence of understanding |
|---|---:|---|
| Problem and objective | 3 | State sufficiency, reward timing, discount and endings are explicit |
| Planning and learning | 5 | A correct reference solution, tabular updates and a traced DQN target |
| Experimental design | 5 | Separate development and test, fixed budgets, repeated training and at least one controlled change |
| Interpretation | 5 | Correct reading of variability, one explained trajectory and a justified decision |
| Reproducibility and communication | 2 | A clean rerun and a clear answer from each team member |
| **Total** | **20** | |

## 12.5 Individual Practice Questions

Choose one answer per question. These are practice items with explanations for self-study.

**1.** With four actions, one unique greedy action and $\epsilon=0.20$, what is the probability that ε-greedy selects the greedy action?

A. 0.20 · B. 0.75 · C. 0.80 · D. 0.85

**2.** A game ends after ten moves. Which feature most directly distinguishes otherwise identical board positions near the start and near the deadline?

A. The random seed · B. Remaining moves · C. Previous episode return · D. Learning rate

**3.** Under a fixed policy, two actions have values 2 and 6 and probabilities 0.75 and 0.25. What is the state value?

A. 3 · B. 4 · C. 6 · D. 8

**4.** A planner knows the outcome probabilities. When choosing an action before a random event, which quantity does an optimality backup maximize?

A. The most favorable single outcome  
B. The observed return of the last episode  
C. The expected immediate reward plus discounted optimal continuation for each action  
D. The mean over actions sampled by the current policy

**5.** A transition has reward 1, next-state estimate 4 and $\gamma=0.5$. Collection stops at an external cutoff. What is the one-step TD target?

A. 1 · B. 2 · C. 3 · D. 5

**6.** What makes one-step Q-learning off-policy when behavior is ε-greedy?

A. It uses the greedy continuation in its target.  
B. It always trains from a fixed dataset.  
C. It ignores the sampled next state.  
D. It requires a second agent.

**7.** The agent reliably repeats a move to collect a bonus while never finishing. Which check is most informative first?

A. Double the training data.  
B. Calculate the discounted return for repeating versus finishing.  
C. Remove the evaluation episodes.  
D. Use a larger neural network.

**8.** One trained agent plays 1,000 test episodes. Which uncertainty remains especially poorly measured?

A. Return variation between episodes of that agent  
B. Its rate of reaching the goal  
C. Its frequency of hitting the step limit  
D. Variation across independent training runs

**9.** During one DQN gradient step, which quantity is held fixed?

A. Every online parameter · B. The target computed from the target network · C. The online prediction for the chosen action · D. The replay buffer for the rest of training

**10.** Why may we subtract a state baseline in REINFORCE?

A. It guarantees a positive update.  
B. It sets the variance to zero.  
C. Its contribution to the expected score-function gradient is zero.  
D. It removes the need to sample actions.

**11.** With an exact value critic and a fixed policy, what is the conditional expectation of a one-step TD error given a state and action?

A. The action's advantage · B. The immediate reward · C. The optimal value · D. Zero for every action

**12.** A learned policy matches the planner's greedy actions on all live states of this grid. Which conclusion follows?

A. Every learned action value is exact.  
B. The policy generalizes to larger grids.  
C. The training procedure will repeat this result for every seed.  
D. With the same dynamics and starting conditions, these actions induce the same return distribution.

<details>
<summary>Answers and explanations</summary>

| Item | Answer | Reason |
|---|---|---|
| 1 | D | The random choice contributes another $0.20/4$ to the greedy probability 0.80. |
| 2 | B | Time remaining affects continuation and termination. |
| 3 | A | $0.75(2)+0.25(6)=3$. |
| 4 | C | The player chooses the action and the environment draws the outcome. |
| 5 | C | The task continues in principle, so the target is $1+0.5(4)=3$. |
| 6 | A | The greedy continuation can differ from the next action selected during exploration. |
| 7 | B | The objective itself may prefer the repeated bonus. |
| 8 | D | There is only one training run. |
| 9 | B | The selected online prediction moves toward a detached target. |
| 10 | C | At a given state the score averages to zero under the policy. |
| 11 | A | The conditional mean is $Q^\pi(s,a)-V^\pi(s)$. It averages to zero over policy actions. |
| 12 | D | An identical action mapping gives the same distribution of trajectories under the same model. |

</details>

## 12.6 Final Reflection

Pick one update from your notebook. Explain it to a classmate without naming the algorithm. State the information available, the unknown quantity you want to estimate, the target or gradient you use, and the experiment that would reveal an error. Ask your classmate to identify the algorithm from your explanation.

---

# Method Comparison

The targets below assume a nonterminal next state. At termination, the continuation is zero. In the policy-gradient rows, the signal multiplies the log-probability gradient and the time weight for our discounted objective.

| Method | Learned or computed object | Source of experience | Update target or actor signal |
|---|---|---|---|
| Bandit sample mean | Mean reward per arm | One observed payout | $r$ |
| Value iteration | Optimal state values and a greedy policy | Full transition and reward model | $\max_a\mathbb E[r+\gamma V(s')\mid s,a]$ |
| Monte Carlo prediction | Value of a fixed policy | Complete episodes | $G_t$ |
| TD(0) prediction | Value of a fixed policy | One transition | $r+\gamma V(s')$ |
| SARSA | Action values for on-policy control | Transition and chosen next action | $r+\gamma Q(s',a')$ |
| Q-learning | Action values for greedy control | One transition | $r+\gamma\max_b Q(s',b)$ |
| DQN | Shared action-value function | Minibatch of stored transitions | $r+\gamma\max_b Q_{\bar\theta}(s',b)$ |
| REINFORCE | Parameters of a stochastic policy | On-policy episode | $G_t-b(s_t)$ |
| One-step actor–critic | Policy and state-value estimate | On-policy transition | $r+\gamma V_w(s')-V_w(s)$ |

**A useful distinction.** A model-based method uses a model of what follows an action. It can be supplied, as in Chapter 4, or learned. A model-free update can use experience collected in a simulator without using the simulator's transition probabilities. The agent's access to information determines which description applies.

# Glossary

| Term | Meaning in this course |
|---|---|
| Action value $Q^\pi(s,a)$ | Expected return after choosing $a$ in $s$ and following $\pi$ thereafter |
| Actor and critic | A policy and an estimate of the consequences of following it |
| Advantage $A^\pi(s,a)$ | Difference between an action value and the policy's state value |
| Baseline | A reference policy in experiments, or an action-independent centering term in a policy gradient |
| Bellman backup | Combination of immediate reward and continuation values to update a current estimate |
| Bootstrapping | Using an estimated value inside a learning target |
| Control | Finding or improving a policy |
| Credit assignment | Relating later outcomes to earlier decisions |
| Discount $\gamma$ | Weight applied to each additional step into the future |
| Episode | A trajectory from the initial state to an ending |
| Exploration | Choosing actions to gather information about their consequences |
| Horizon | Number of decision steps considered, possibly unbounded |
| Interaction budget | Number of environment transitions available to a learner |
| Markov state | Information sufficient for the conditional distribution of the next state and reward given the action |
| Off-policy learning | Learning about a target policy that can differ from the behavior policy |
| On-policy learning | Learning about the policy that generates the actions |
| Policy $\pi(a\mid s)$ | Conditional distribution over available actions |
| Prediction | Estimating the value of a given policy |
| Replay buffer | Stored experience from which training samples can be drawn again |
| Reward $R_{t+1}$ | Scalar feedback produced after action $A_t$ |
| Return $G_t$ | Discounted sum of rewards starting with $R_{t+1}$ |
| State value $V^\pi(s)$ | Expected return from state $s$ under policy $\pi$ |
| Target network | A separately maintained parameter copy used to construct learning targets |
| TD error $\delta_t$ | Difference between a bootstrapped target and the current estimate |
| Termination and truncation | An ending defined by the task and an external stop in collection |

# Mathematical Appendix

## How to Use the Appendix

Each section starts from a question raised in a lab. Work through the derivation, check it on the game or grid, then try the short problem before revealing the answer. The numerical checks use definitions from the core course. They can be run independently of other appendix sections.

### Reading map

Section numbers in the last column refer to [Sutton and Barto, *Reinforcement Learning: An Introduction*, second edition (2018)](https://mitpress.mit.edu/9780262039246/reinforcement-learning/). The derivations and numerical checks below use this course's notation and environments. Additional sources are linked where a result extends beyond those sections.

| Appendix | Main question | Course chapters | Related book sections |
|---|---|---|---|
| [A. Probability and returns](#a-probability-and-returns) | What randomness are we averaging over? | 1–3 | 2.2, 2.4–2.5, 3.1, 3.3–3.5 |
| [B. Bellman operators and planning](#b-bellman-operators-and-planning) | Why does planning converge and when can we stop? | 3–4 | 3.5–3.6, 4.1–4.4, 4.6 |
| [C. Prediction and multistep returns](#c-prediction-and-multistep-returns) | How does estimation error enter a TD target? | 5, 11 | 5.1, 6.1–6.3, 7.1, 12.1–12.2 |
| [D. Off-policy learning and convergence](#d-off-policy-learning-and-convergence) | When can one policy supply experience for another? | 5–6 | 5.5–5.6, 6.4–6.6 |
| [E. Reward transformations and evaluation](#e-reward-transformations-and-evaluation) | How do individual choices affect a whole-policy score? | 7–8, 12 | 3.2–3.6, 4.2 for the underlying value identities |
| [F. Function approximation and stability](#f-function-approximation-and-stability) | What gradient does DQN actually compute? | 9 | 6.7, 9.3–9.4, 11.1–11.3 |
| [G. Policy gradients and baselines](#g-policy-gradients-and-baselines) | Why can we optimize a policy without differentiating the environment? | 10 | 13.1–13.4 |
| [H. Actor–critic and policy updates](#h-actor-critic-and-policy-updates) | Which critic errors affect the actor? | 11 | 13.4–13.5 |

### Conventions and scope

Use finite sets of states and available actions, bounded rewards and a Markov policy. For matrix proofs we use stationary dynamics and $0\leq\gamma<1$. A terminal state is absorbing with zero later rewards and zero continuation value. For sums over actions there, use a single dummy action. Extending an episode this way leaves its return unchanged.

The two-step game also admits finite-horizon arguments at $\gamma=1$. For those arguments use time-indexed values or augment the state with remaining time. Average-reward continuing tasks require a different objective and different arguments.

Vectors of values and initial probabilities are columns. $P_\pi(s,j)$ is a row-stochastic matrix entry. The initial mean value is $\rho_0^\top V^\pi$. Write $u\leq v$ for a componentwise inequality and $\|v\|_\infty=\max_s\lvert v(s)\rvert$ for the largest absolute component.

## A. Probability and Returns

[Back to interaction](#1-learning-through-interaction) · [Back to MDPs](#2-sequential-decisions-and-markov-decision-processes)

### A.1 How much evidence is in a bandit estimate?

Fix an arm and a sample count $n$ in advance. Suppose $X_1,\ldots,X_n$ are independent payouts from that arm with common mean $\mu$ and finite variance $\sigma^2$. For the sample mean $\bar X_n$,

$$
\mathbb E[\bar X_n]=\mu,\qquad
\operatorname{Var}(\bar X_n)
=\frac{1}{n^2}\sum_{i=1}^n\operatorname{Var}(X_i)
=\frac{\sigma^2}{n}.
$$

Linearity of expectation gives the first identity. Independence makes the covariance terms disappear in the second. The standard deviation drops as $1/\sqrt n$. Halving it requires four times as many observations.

An adaptive sampling policy determines how often to play an arm using previous rewards. Conditioning on a final visit count can select unusually lucky or unlucky histories. For example, stop sampling a fair arm immediately after a first win and otherwise sample it twice. Conditional on exactly one sample, the mean is always 1. In this experiment the unconditional expected sample mean is $0.5(1)+0.5(0.25)=0.625$. The fixed-count argument does not apply to this stopping rule.

### A.2 What does a constant step size remember?

Unroll $Q_n=(1-\alpha)Q_{n-1}+\alpha X_n$ with $0<\alpha<1$,

$$
Q_n=(1-\alpha)^nQ_0+
\sum_{i=1}^n\alpha(1-\alpha)^{n-i}X_i.
$$

Each earlier observation loses a fraction $\alpha$ of its weight on every update. For a deterministic initial estimate and independent stationary payouts, sum the squared observation weights to obtain

$$
\operatorname{Var}(Q_n)
=\frac{\alpha\sigma^2}{2-\alpha}
\bigl[1-(1-\alpha)^{2n}\bigr].
$$

The initial bias decays, while the variance approaches $\alpha\sigma^2/(2-\alpha)$. This explains why a constant step size can track a changing process and keep fluctuating in a stationary one. This calculation concerns independent payouts. TD targets share learned estimates and need their own analysis.

### A.3 From the joint model to a trajectory

For discrete rewards define

$$
P(j\mid s,a)=\sum_r p(j,r\mid s,a),
\qquad
\bar r(s,a)=\sum_{j,r}r\,p(j,r\mid s,a).
$$

For a trajectory $\tau=(s_0,a_0,r_1,s_1,\ldots,a_{T-1},r_T,s_T)$ that ends under the task's stopping rule, apply the probability chain rule and the Markov property,

$$
p_\pi(\tau)=\rho_0(s_0)
\prod_{t=0}^{T-1}\pi(a_t\mid s_t)\,p(s_{t+1},r_{t+1}\mid s_t,a_t).
$$

The distinction between the two factors matters. A change of policy alters which transitions are observed. The environment still has the same conditional law for a fixed $(s,a)$.

**Check on the game.** Under the uniform policy, the chance of waiting, gambling and winning is $(1/2)(1/2)(0.4)=0.10$. The four possible episode probabilities are $0.50,0.25,0.10,0.15$. Multiplying by returns $2,2.7,7.2,-1.8$ and summing gives 2.125. Chapter 3 obtained the same number by averaging locally at each state.

### A.4 Why can the averages be nested?

The **law of total expectation** says $\mathbb E[X]=\mathbb E[\mathbb E[X\mid Y]]$. For discrete outcomes, multiply each conditional mean by the probability of its group $Y=y$. Since $P(x\mid y)P(y)=P(x,y)$, summing over groups counts each joint outcome with its correct probability.

Starting at $s$ and fixing $a$, group returns by next state and reward. The expected future return within each group is $V^\pi(j)$ by the Markov property. This gives

$$
Q^\pi(s,a)=\bar r(s,a)+\gamma\sum_j P(j\mid s,a)V^\pi(j).
$$

No independence of reward and destination is required. Their dependence matters for other quantities such as the variance of the return.

### A.5 A hard deadline

With $h$ decisions left, define $V^\star_0(s)=0$ and work backwards,

$$
V^\star_h(s)=\max_{a\in\mathcal A(s)}
\left[\bar r(s,a)+\gamma\sum_jP(j\mid s,a)V^\star_{h-1}(j)\right].
$$

This recursion also works for $\gamma=1$ and a finite horizon. The zero boundary assumes any final payoff is included in the last transition reward.

**Check A.** The player is at Start with one move left. Any unused opportunity expires. How does the maximizing action change with two moves left and $\gamma=0.9$?

<details>
<summary>Solution</summary>

One move gives $\max(2,0)=2$ and cash out wins. Two moves give $\max(2,0.9\times3)=2.7$ and wait wins. “Start” alone cannot distinguish these two problems. The pair of location and remaining time can.

</details>

## B. Bellman Operators and Planning

[Back to values](#3-value-functions-and-bellman-equations) · [Back to planning](#4-planning-with-a-known-model)

### B.1 Operators and fixed points

An **operator** maps a whole candidate value vector to another vector. For a stationary stochastic policy,

$$
P_\pi(s,j)=\sum_a\pi(a\mid s)P(j\mid s,a),\qquad
r_\pi(s)=\sum_a\pi(a\mid s)\bar r(s,a).
$$

Define the policy operator $T_\pi$ and the optimality operator $T_\star$ by

$$
T_\pi v=r_\pi+\gamma P_\pi v,
\qquad
(T_\star v)(s)=\max_a\left[\bar r(s,a)+\gamma\sum_jP(j\mid s,a)v(j)\right].
$$

A **fixed point** is unchanged by an application of the operator. The Bellman equations say $V^\pi=T_\pi V^\pi$ and $V^\star=T_\star V^\star$. The first is a linear system after rearrangement. The maximum in the second makes it nonlinear.

### B.2 The discounted contraction argument

Consider arbitrary finite vectors $u,v$ and write $D=\|u-v\|_\infty$. For each state and action,

$$
\left|\gamma\sum_jP(j\mid s,a)(u(j)-v(j))\right|
\leq\gamma\sum_jP(j\mid s,a)D=\gamma D.
$$

Averaging over actions preserves this bound. Maximizing does too, because $\lvert\max_a x_a-\max_a y_a\rvert\leq\max_a\lvert x_a-y_a\rvert$. To see the latter, take a maximizing index of $x$ and compare both vectors at that index. Exchange $x$ and $y$ for the reverse inequality.

Thus for either operator $T$,

$$
\|Tu-Tv\|_\infty\leq\gamma\|u-v\|_\infty.
$$

For $\gamma<1$ the successive differences in $v_{k+1}=Tv_k$ are bounded by $\gamma^k\|v_1-v_0\|_\infty$. Their tail sum tends to zero, so the sequence converges in finite-dimensional Euclidean space. By continuity its limit is a fixed point. Two distinct fixed points would have a positive distance at most $\gamma$ times that same distance, an impossibility.

For $T_\pi$ the limit is $V^\pi$. For $T_\star$, let the limit be $u$ and choose a policy greedy in the backup of $u$. Then $T_\pi u=T_\star u=u$, hence $u=V^\pi$. For any other stationary policy $\mu$, $T_\mu u\leq u$. Applying $T_\mu$ repeatedly preserves the inequality since its probabilities are nonnegative. Its limit $V^\mu$ is at most $u$. This establishes optimality among stationary Markov policies.

**Could a policy with memory do better?** At each decision, $u(s)$ bounds the expected one-step reward plus $\gamma u(S_{t+1})$ for every action. Condition on the full history before the choice and apply the bound repeatedly. For any history-dependent policy starting at $s$,

$$
u(s)\geq\mathbb E\left[\sum_{t=0}^{h-1}\gamma^tR_{t+1}+\gamma^h u(S_h)\mid S_0=s\right].
$$

As $h$ grows, the last term vanishes because $u$ is bounded and $\gamma<1$. The finite reward sums converge to the discounted return with a uniformly bounded tail. Thus the stationary greedy solution also bounds the expected return of any policy using past history in this fully observed MDP.

### B.3 A stopping certificate

Let $v_T$ denote the fixed point and $\eta=\|Tv-v\|_\infty$ the Bellman residual. By the triangle inequality and contraction,

$$
\|v-v_T\|_\infty
\leq\|v-Tv\|_\infty+\|Tv-Tv_T\|_\infty
\leq\eta+\gamma\|v-v_T\|_\infty.
$$

Rearranging gives $\|v-v_T\|_\infty\leq\eta/(1-\gamma)$. The code returns the **old** vector whose residual has just been measured. A small residual at a discount close to one can still permit an appreciable value error.

For an approximate vector with $\|v-V^\star\|_\infty\leq e$, each one-step action backup differs from $Q^\star$ by at most $\gamma e$. If the largest computed action backup exceeds the runner-up by more than $2\gamma e$, no allowed error can reverse their ordering.

```python
v_approx, q_approx, _ = value_iteration(P, R, tolerance=1e-4)
residual = np.max(np.abs(q_approx.max(axis=1) - v_approx))
bound = residual / (1 - GAMMA)
reference = evaluate_exact(planner, P, R)
ordered = np.sort(q_approx[LIVE], axis=1)
gaps = ordered[:, -1] - ordered[:, -2]
certified = gaps > 2 * GAMMA * bound
print("Max error and bound", np.max(np.abs(v_approx - reference)), bound)
print("Certified states", LIVE[certified])
assert np.max(np.abs(v_approx - reference)) <= bound + 1e-10
assert np.all(q_approx[LIVE[certified]].argmax(axis=1) == planner[LIVE[certified]])
```

The check compares two numerical procedures. The derivation supplies the theoretical certificate in exact arithmetic. It concerns the given transition and reward model.

### B.4 Policy improvement

Suppose a proposed policy $\pi'$ satisfies, in every state,

$$
\sum_a\pi'(a\mid s)Q^\pi(s,a)\geq V^\pi(s).
$$

That condition is $T_{\pi'}V^\pi\geq V^\pi$. Monotonicity and repeated backups yield

$$
V^\pi\leq T_{\pi'}V^\pi\leq (T_{\pi'})^2 V^\pi\leq\cdots
\longrightarrow V^{\pi'}.
$$

A maximizing action always meets the condition because the maximum is at least the old weighted average. With exact evaluation and a tie rule that retains a current maximizing action, each change in deterministic policy iteration improves a value somewhere. There are finitely many deterministic policies, so the process stabilizes at a policy satisfying the optimality equation. Interleaving partial evaluation and improvement more generally is **generalized policy iteration**.

**Check B.** At $\gamma=0.9$ a candidate's residual is 0.002. The top two action backups at one state differ by 0.03. Is the ranking certified? What if the gap is 0.05?

<details>
<summary>Solution</summary>

The value error bound is $0.002/0.1=0.02$. The possible change in the gap is at most $2(0.9)(0.02)=0.036$. The 0.03 gap is inconclusive. The 0.05 gap certifies the choice. At $\gamma=1$ the contraction proof gives no such bound. Finite-horizon backward induction in A.5 still applies.

</details>

## C. Prediction and Multistep Returns

[Back to MC and TD](#5-monte-carlo-and-temporal-difference-learning)

### C.1 What is biased in a TD target?

Freeze an estimate $v$, fix a policy $\pi$ and collect a fresh transition following that policy. Suppose $v$ is zero on terminal states. Set $e=v-V^\pi$ and $Y_t=R_{t+1}+\gamma v(S_{t+1})$. Then

$$
\mathbb E_\pi[Y_t\mid S_t=s]-V^\pi(s)
=(T_\pi v-T_\pi V^\pi)(s)=\gamma(P_\pi e)(s).
$$

The current state's prediction error is absent from this **target bias**. It appears in the expected **TD error**,

$$
\mathbb E_\pi[Y_t-v(s)\mid S_t=s]=\gamma(P_\pi e)(s)-e(s).
$$

A full on-policy return has conditional mean $V^\pi(s)$ by definition. This statement concerns a return drawn from a given state under a fixed policy. Repeated returns from one episode may be dependent. For first-visit MC, independently generated episodes that reach a given state provide independent continuations under the Markov assumptions.

### C.2 When does bootstrapping reduce variance?

Condition on $S_t=s$ throughout. Let $Z=(A_t,R_{t+1},S_{t+1})$. With the **exact** critic, $R_{t+1}+\gamma V^\pi(S_{t+1})$ equals $\mathbb E[G_t\mid Z,S_t=s]$. The law of total variance gives

$$
\operatorname{Var}(G_t\mid s)
=\operatorname{Var}\bigl(\mathbb E[G_t\mid Z,s]\mid s\bigr)
+\mathbb E\bigl[\operatorname{Var}(G_t\mid Z,s)\mid s\bigr].
$$

The second term is nonnegative. The first is the variance of the exact one-step target. Replacing the exact critic by an arbitrary approximation changes that first term and can introduce bias. This result compares targets with a fixed policy and exact values.

**Numerical check.** At Start with uniform play, the exact one-step target is 2 or 2.25, each with probability 0.5. Its variance is $0.125^2=0.015625$. At Fork the reward variance under uniform play is $0.5(3^2)+0.2(8^2)+0.3(-2)^2-2.5^2=12.25$. Consequently the full Start return has variance $0.015625+0.5(0.9^2)(12.25)=4.976875$. The extra variance comes from the second turn.

### C.3 From one step to the full return

With a fixed estimate $v$ and an episode ending at $T$, take $m=\min(n,T-t)$ for a positive integer $n$. Define

$$
G_t^{(n)}=\sum_{k=0}^{m-1}\gamma^kR_{t+k+1}+\gamma^m v(S_{t+m}).
$$

The last term is zero at a true ending. A technical cutoff before the ending leaves an estimated continuation at the last available state. On the absorbing extension with $v=0$ at End, the conditional expected $n$-step target is $(T_\pi^n v)(s)$. Subtract $V^\pi$ and apply the contraction result $n$ times,

$$
\left\|T_\pi^n v-V^\pi\right\|_\infty
\leq\gamma^n\left\|v-V^\pi\right\|_\infty.
$$

Longer targets reduce this worst-case contribution of the current value error while requiring more observed rewards. The inequality alone gives no ranking of the variances of learned estimators.

### C.4 Connect the forward and backward views

Define $\delta_k=R_{k+1}+\gamma v(S_{k+1})-v(S_k)$ using **one frozen value function** throughout. Expand the weighted sum and cancel adjacent value terms,

$$
G_t^{(n)}-v(S_t)=\sum_{j=0}^{m-1}\gamma^j\delta_{t+j}.
$$

For a complete episode, write $N=T-t$ and $0\leq\lambda\leq1$. The **λ-return** mixes targets of different lengths,

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}G_t^{(n)}
+\lambda^{N-1}G_t.
$$

For $N=1$ the target is $G_t$. For $N>1$, the weights sum to one by the finite geometric series. A TD error $j$ steps ahead appears in all returns extending at least $j+1$ steps. Those weights sum to $\lambda^j$. Hence

$$
G_t^\lambda-v(S_t)=\sum_{j=0}^{N-1}(\gamma\lambda)^j\delta_{t+j}.
$$

A backward implementation can remember earlier visited states with an **eligibility trace** $z_t(s)=\gamma\lambda z_{t-1}(s)+\mathbf1\{S_t=s\}$, starting at zero. At each time allocate $\alpha\delta_t z_t(s)$ to each state. With frozen estimates and a common step size, summing these increments reproduces the sum of forward-view updates. If parameters change between steps, the cancellation above needs additional care. Sutton and Barto discuss the online case in Sections 12.4–12.5.

**Check C.** For the Chapter 5 episode that waits and takes three, let $v(\text{Start})=1$, $v(\text{Fork})=2$, $\gamma=0.9$ and $\lambda=0.4$. Compute the Start target in both views.

<details>
<summary>Solution</summary>

The one-step target is 1.8. The full return is 2.7. Their weighted mean is $0.6(1.8)+0.4(2.7)=2.16$. The two TD errors are 0.8 and 1. Add $0.8+0.9(0.4)(1)$ to the old estimate 1 to obtain 2.16. At $\lambda=0$ only the first error contributes. At $\lambda=1$ the complete return is recovered.

</details>

## D. Off-Policy Learning and Convergence

[Back to control](#6-learning-to-act-with-sarsa-and-q-learning)

### D.1 What expectation does each algorithm sample?

For a fixed candidate action-value table $q$, let $b$ be the behavior policy and $\pi$ a target policy. Conditional on a given pair $(s,a)$, the expected one-step policy backup is

$$
(\mathcal T_\pi q)(s,a)=\bar r(s,a)+\gamma
\sum_jP(j\mid s,a)\sum_c\pi(c\mid j)q(j,c).
$$

For SARSA with a next action drawn from $b$, the sampled target has conditional mean $(\mathcal T_b q)(s,a)$. Expected SARSA can sum over next actions using $\pi$ explicitly. With a greedy target, the inner sum reduces to $\max_c q(j,c)$. Set the continuation to zero at termination, as in the core lab. This gives the **action-value optimality operator** $\mathcal T_\star$.

The one-step Q-learning target $r+\gamma\max_c q(j,c)$ uses a realized environment outcome and computes its own greedy continuation. The conditional law of $(r,j)$ for a given $(s,a)$ is common to the two policies. No next behavior action enters the formula. For complete returns, behavior actions throughout the continuation matter.

### D.2 Where does the convergence theorem apply?

Let $Q_t$ be the table just before transition $t$. Conditional on the past and on the chosen pair, the Q-learning target equals the optimality backup **in expectation**. The update can be written for that pair as

$$
Q_{t+1}(s,a)=Q_t(s,a)+\alpha_t(s,a)
\bigl[(\mathcal T_\star Q_t)(s,a)-Q_t(s,a)+M_{t+1}\bigr],
$$

where $M_{t+1}$ is sampled target minus conditional mean. It has conditional mean zero. Other entries are unchanged. The expected operator contracts as in B.2. Controlling the accumulated sampling noise requires additional assumptions.

**Classical tabular result.** For a finite stationary discounted MDP with bounded rewards, correct conditional sampling, finite initial entries and infinitely many updates of every available nonterminal state–action pair, use step sizes in $(0,1]$ chosen before observing the outcome. On the successive visits to **each pair**, require almost surely

$$
\sum_{n=1}^\infty\alpha_n=\infty,\qquad
\sum_{n=1}^\infty\alpha_n^2<\infty.
$$

Under these conditions tabular Q-learning converges to $Q^\star$ almost surely. This is a stochastic approximation theorem. The contraction argument identifies the fixed point and is only one ingredient in its proof. [Watkins and Dayan, 1992](https://doi.org/10.1007/BF00992698)

The schedule $\alpha_n=1/n$ satisfies both requirements. If a particular action is visited only at global times $2^n$, a global rate $1/t$ gives those visits a finite total weight $\sum_n2^{-n}$. This is why the conditions are stated per pair. A fixed positive rate violates the squared-sum condition. In SARSA, greedy optimality also involves how behavior changes. **Greedy in the limit with infinite exploration** combines persistent coverage with a vanishing probability of nongreedy play.

### D.3 Reweighting complete episodes

We want $J(\pi)$ but episodes were collected with $b$. Use the same start distribution, transitions and task endings. Assume complete episodes of bounded length and **coverage**. Whenever $\pi$ gives positive probability to an action on a reachable target trajectory, $b$ must also give it positive probability.

By A.3 the environment factors cancel in the likelihood ratio,

$$
W(\tau)=\frac{p_\pi(\tau)}{p_b(\tau)}
=\prod_{t=0}^{T-1}\frac{\pi(A_t\mid S_t)}{b(A_t\mid S_t)}.
$$

For a behavior trajectory impossible under the target, its weight is zero. Summing over the behavior distribution yields

$$
\mathbb E_b[W G_0]=\sum_\tau p_b(\tau)W(\tau)G_0(\tau)=J(\pi).
$$

**Ordinary importance sampling** takes the mean of the weighted returns. **Weighted importance sampling** divides their sum by the sum of the weights. This ratio is generally biased in finite samples and undefined when every weight is zero. Large products can make a few trajectories dominate either estimate.

### D.4 Exact example

The behavior policy is uniform in the game. The target always waits and takes three. Only that episode has nonzero weight, $(1/0.5)^2=4$. It appears with probability 0.25 and has return 2.7. One ordinary estimate is therefore either 10.8 or 0. Its mean is 2.7 and its variance is 21.87. With $n$ independent episodes, the probability of never seeing the required path is $0.75^n$.

```python
def path_weight(episode, target, behavior):
    weight = 1.0
    for state, action, reward, next_state in episode:
        weight *= target[state, action] / behavior[state, action]
    return weight

weighted_mean = 0.0
weighted_second_moment = 0.0
for probability, episode in paths:
    weight = path_weight(episode, improved_game, uniform_game)
    gain = returns_to_go([row[2] for row in episode], GAME_DISCOUNT)[0]
    weighted_mean += probability * weight * gain
    weighted_second_moment += probability * (weight * gain)**2
assert np.isclose(weighted_mean, 2.7)
assert np.isclose(weighted_second_moment - weighted_mean**2, 21.87)
```

**Check D.** Suppose the behavior policy always cashes out. Can importance sampling establish the value of waiting from these episodes alone?

<details>
<summary>Solution</summary>

Coverage fails. Every observed trajectory stops immediately. Many different payoffs at Fork produce exactly these data. You need further information, such as observations from a different policy or a known model.

</details>

## E. Reward Transformations and Evaluation

[Back to reward design](#7-exploration-and-reward-design) · [Back to evaluation](#8-evaluating-a-reinforcement-learning-agent) · [Back to the project](#12-experimental-review-and-assessment)

### E.1 Which reward changes preserve action rankings?

Choose a bounded function $\Phi(s)$ called a **potential**. Add $F_t=\gamma\Phi(S_{t+1})-\Phi(S_t)$ to each reward, using the objective's discount. The change to the discounted return in a complete episode is

$$
\sum_{t=0}^{T-1}\gamma^t F_t
=-\Phi(S_0)+\gamma^T\Phi(S_T).
$$

All intermediate terms cancel. Setting terminal potentials to zero makes the difference $-\Phi(S_0)$. On an infinite discounted trajectory, boundedness makes the final term tend to zero. In either case $Q^\pi_{\mathrm{new}}(s,a)=Q^\pi_{\mathrm{old}}(s,a)-\Phi(s)$, so action rankings at a given state are preserved. The learning dynamics can still change. [Ng, Harada and Russell, 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)

**Boundary check.** A common nonzero terminal potential can affect rankings for stopped episodes of different lengths because $\gamma^T$ differs. At an external cutoff, the shaped continuation value must also be used if the original task continues.

**Worked example.** Let the potentials at Start, Fork and End be $1,2,0$. Waiting and taking three then pays $0+0.9(2)-1=0.8$ followed by $3-2=1$. Its shaped return is $0.8+0.9(1)=1.7$. Cashing out pays $2-1=1$. The original return difference between the longer plan and cashing out was $2.7-2=0.7$, identical to $1.7-1$.

### E.2 Why can a rarely visited mistake matter?

Fix the MDP and define the **discounted visit count** under policy $\pi$,

$$
m_\pi(s)=\sum_{t=0}^\infty\gamma^t\Pr_\pi(S_t=s).
$$

Its sum over states, including absorbing states, is $1/(1-\gamma)$. The normalized distribution is $d_\pi=(1-\gamma)m_\pi$. Iterating the transition matrix gives

$$
m_\pi^\top=\rho_0^\top\sum_{t=0}^\infty(\gamma P_\pi)^t
=\rho_0^\top(I-\gamma P_\pi)^{-1}.
$$

The geometric matrix series converges because the row sums of $(\gamma P_\pi)^t$ are $\gamma^t$. To see how two policies differ, define the expected advantage of a candidate $\pi$ relative to a reference $\mu$,

$$
a(s)=\sum_c\pi(c\mid s)A^\mu(s,c)=(T_\pi V^\mu)(s)-V^\mu(s).
$$

Use $V^\pi=T_\pi V^\pi$ and add and subtract $T_\pi V^\mu$. With $\Delta=V^\pi-V^\mu$ this gives $\Delta=a+\gamma P_\pi\Delta$. Solve the system and average over starts,

$$
J(\pi)-J(\mu)=m_\pi^\top a
=\frac{1}{1-\gamma}\sum_s d_\pi(s)\sum_c\pi(c\mid s)A^\mu(s,c).
$$

This is the **performance difference identity**. A policy optimization application appears in [Schulman et al., 2015, Section 2](https://proceedings.mlr.press/v37/schulman15.html). The visits are those of the candidate. The advantages are measured relative to the reference. For a deterministic candidate and an optimal reference the loss is

$$
J^\star-J(\pi)=\sum_s m_\pi(s)\bigl[V^\star(s)-Q^\star(s,\pi(s))\bigr].
$$

### E.3 Attribute the grid's performance gap

Use the fixed top-row rule as the candidate. Each state's contribution is its local error multiplied by its expected discounted number of visits. The fixed rule and planner differ at the start. A player can return there after a slip, so the start decision can matter more than once.

```python
def grid_gap_by_state(policy, transitions, rewards):
    states = np.arange(len(policy))
    chosen_p = transitions[states, policy]
    initial = np.eye(len(policy))[0]
    visits = np.linalg.solve(np.eye(len(policy)) - GAMMA * chosen_p.T, initial)
    optimal_v, optimal_q, _ = value_iteration(transitions, rewards)
    local_loss = optimal_v - optimal_q[states, policy]
    contributions = visits * local_loss
    actual_v = evaluate_exact(policy, transitions, rewards)
    assert np.isclose(visits.sum(), 1 / (1 - GAMMA))
    assert np.isclose(contributions.sum(), optimal_v[0] - actual_v[0], atol=1e-8)
    return visits, local_loss, contributions

mass, local, total = grid_gap_by_state(baseline, P, R)
for state in LIVE:
    print(state, "visits", round(mass[state], 3), "local gap",
          round(local[state], 3), "contribution", round(total[state], 3))
```

For the supplied rule the local gap at Start is about 0.071. The discounted visit count of about 1.165 raises its contribution to about 0.083. Tiny negative entries elsewhere reflect numerical stopping tolerance. A large discounted mass at Goal or Pit comes from the absorbing extension. It contributes zero action loss. Try the policy from Q-learning seed 701. Is the main contribution at the starting state or on a possible detour?

### E.4 Which uncertainty can more episodes reduce?

Let $U$ represent one training run, $\mu(U)$ the expected test return of its frozen policy and $\sigma^2(U)$ the variance of one test episode for that policy. Assume $M$ independent training runs, each evaluated on $K$ conditionally independent scenarios drawn afresh for that run. By total variance and independence across runs,

$$
\operatorname{Var}(\bar G)=
\frac{\operatorname{Var}_U(\mu(U))}{M}
+\frac{\mathbb E_U[\sigma^2(U)]}{MK}.
$$

The first term remains as $K$ grows with $M$ fixed. Chapter 12 shares evaluation scenarios across runs. Its sampled returns can therefore be correlated across runs, and the independent-scenario formula above cannot be applied directly. The SD reported in that lab uses exact policy values. If you need uncertainty for the sampled comparison, account for both training runs and shared scenarios.

For paired scores $X,Y$ on a common scenario, $\operatorname{Var}(X-Y)=\operatorname{Var}(X)+\operatorname{Var}(Y)-2\operatorname{Cov}(X,Y)$. Pairing improves precision when the common conditions induce positive covariance.

**Check E.** For a fixed frozen policy, suppose 200 independent episodes produce zero failures. If the unknown failure probability is $p$, solve $(1-p)^{200}=0.05$. What does the result mean?

<details>
<summary>Solution</summary>

$p=1-0.05^{1/200}\approx0.0149$. This is the one-sided 95% exact binomial upper confidence limit for zero observed failures. It concerns independent episodes under the same conditions and policy. Replaying the same 200 scenarios under six identical policies does not create 1,200 independent trials.

</details>

## F. Function Approximation and Stability

[Back to DQN](#9-from-q-tables-to-deep-q-networks)

### F.1 What is held fixed during differentiation?

For a batch of stored transitions write $q_i=Q_\theta(s_i,a_i)$ and $y_i=r_i+\gamma(1-d_i)\max_b Q_{\bar\theta}(s'_i,b)$. The weights $\bar\theta$ are frozen for this update. Differentiating the half mean squared error gives

$$
\nabla_\theta L=\frac1B\sum_{i=1}^B(q_i-y_i)\nabla_\theta Q_\theta(s_i,a_i).
$$

This is the full gradient of the regression problem with fixed labels. In TD learning the labels themselves come from a value estimate. **Semi-gradient** refers to the convention of treating that estimated continuation as constant.

If the same parameters appear in the target and one differentiates through them, the gradient of a single squared sample residual becomes

$$
(q-y)\left[\nabla_\theta Q_\theta(s,a)
-\gamma(1-d)\nabla_\theta Q_\theta(s',b^\star)\right]
$$

at a unique maximizing next action $b^\star$. This is a different update. Also, for a random target $Y$ and a fixed current prediction $q$,

$$
\mathbb E[(q-Y)^2]=(q-\mathbb E[Y])^2+\operatorname{Var}(Y).
$$

When $Y$ depends on the parameters, its variance can depend on them too. Minimizing the mean squared **sampled** residual can therefore differ from minimizing the squared **expected** Bellman residual.

### F.2 Check backpropagation by a directional derivative

Collect all network parameters into $\theta$. For a direction $u$, compare $\nabla L(\theta)^\top u$ with the central difference

$$
\frac{L(\theta+hu)-L(\theta-hu)}{2h}.
$$

The difference approximates the derivative when $h$ is small. Very small $h$ amplifies floating-point cancellation. Keep the batch and the numerical targets identical for both evaluations.

```python
def check_dqn_direction(seed=18, h=1e-5):
    rng = np.random.default_rng(seed)
    weights = make_network(rng)
    direction = {key: rng.normal(size=w.shape) for key, w in weights.items()}
    norm = np.sqrt(sum(np.sum(u * u) for u in direction.values()))
    direction = {key: u / norm for key, u in direction.items()}
    x = GRID_FEATURES[LIVE]
    actions = np.array([DOWN, DOWN, RIGHT, RIGHT])
    targets = np.array([0.4, -1.0, 0.7, 1.0])

    def loss_at(distance):
        shifted = {k: w + distance * direction[k] for k, w in weights.items()}
        outputs = forward(shifted, x)[0]
        errors = outputs[np.arange(len(actions)), actions] - targets
        return 0.5 * np.mean(errors**2)

    _, gradient = regression_gradient(weights, x, actions, targets)
    analytical = sum(np.sum(gradient[k] * direction[k]) for k in weights)
    numerical = (loss_at(h) - loss_at(-h)) / (2 * h)
    assert np.isclose(analytical, numerical, atol=1e-8, rtol=1e-6)
    return analytical, numerical

print("Directional derivative", check_dqn_direction())
```

Agreement checks a local derivative in one direction. Repeat with different seeds to exercise other combinations of inputs and weights.

### F.3 Why can a tiny TD learner diverge?

Consider two states with one shared parameter $w$. Let $v_w(1)=w$ and $v_w(2)=2w$. All rewards are zero and $\gamma=0.9$, so the true value of both states is zero, representable by $w=0$. Suppose the data repeatedly supply just the transition $1\to2$. A semi-gradient TD step gives

$$
w_{\mathrm{new}}=w+\alpha[0.9(2w)-w](1)=(1+0.8\alpha)w.
$$

With $\alpha>0$ and $w\ne0$, repeated updates grow in magnitude. Raising the prediction at state 1 also raises its own bootstrap target through state 2. This restricted dataset omits transitions out of state 2. It illustrates the feedback mechanism under skewed sampling. Sutton and Barto, Sections 11.2–11.3, give fuller off-policy examples.

The contraction in B.2 applies to a full tabular backup. A gradient step on shared weights driven by a particular sample distribution is a different map. Function approximation, bootstrapping and off-policy sampling form the **deadly triad**. Target networks and replay can help empirically. They confer no general convergence guarantee on the nonlinear learner.

### F.4 Maximization bias

Let $\hat q_a$ be integrable estimates for finitely many actions. For every action $c$, $\max_a\hat q_a\geq\hat q_c$. Take expectations and then the largest right-hand side,

$$
\mathbb E[\max_a\hat q_a]\geq\max_a\mathbb E[\hat q_a].
$$

If each estimate is unbiased, the right side is the largest true value. The inequality needs no independence. Chapter 9 gives a strict example. Double DQN selects with the online parameters and evaluates the selected action with the target parameters,

$$
b^\star=\arg\max_b Q_\theta(s',b),\qquad
y=r+\gamma(1-d)Q_{\bar\theta}(s',b^\star).
$$

The two networks can have correlated errors. Separating their roles does not guarantee unbiasedness. [van Hasselt, Guez and Silver, 2016](https://arxiv.org/abs/1509.06461)

**Check F.** The online next-state values are $(3,2)$ and the frozen values are $(1,4)$. Take $r=0$, $\gamma=0.9$ and a nonterminal next state. Compute the two targets.

<details>
<summary>Solution</summary>

DQN uses the larger frozen value, giving $0.9(4)=3.6$. Double DQN selects the first action online and uses its frozen value, giving $0.9(1)=0.9$. At a true terminal transition both targets would be zero in this example.

</details>

## G. Policy Gradients and Baselines

[Back to policy gradients](#10-learning-a-policy-directly)

### G.1 Differentiate a distribution over trajectories

Assume finite states, actions and reward outcomes, a bounded horizon and a differentiable policy with positive probabilities on a fixed set of available actions. Let the start distribution and the environment law be independent of $\theta$. The game in Chapter 10 satisfies these assumptions at finite logits. Finite sums can be differentiated term by term.

Apply A.3 to obtain $p_\theta(\tau)$ and write $z_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$, the **score** of the sampled action. On trajectories of positive probability,

$$
\nabla_\theta p_\theta(\tau)
=p_\theta(\tau)\nabla_\theta\log p_\theta(\tau)
=p_\theta(\tau)\sum_{t=0}^{T-1}z_t.
$$

Only policy factors have nonzero derivatives. We can therefore write

$$
\nabla_\theta J(\theta)=\nabla_\theta\sum_\tau p_\theta(\tau)G_0(\tau)
=\mathbb E_{\pi_\theta}\left[\sum_{t=0}^{T-1}z_tG_0\right].
$$

### G.2 Why do earlier rewards disappear?

Let $H_t$ denote the history through the state at time $t$, before drawing the action. Conditional on this history,

$$
\mathbb E[z_t\mid H_t]
=\sum_a\pi_\theta(a\mid S_t)\nabla_\theta\log\pi_\theta(a\mid S_t)
=\nabla_\theta\sum_a\pi_\theta(a\mid S_t)=0.
$$

Split $G_0$ into the sum of already observed discounted rewards and $\gamma^t G_t$. The earlier sum is fixed given $H_t$. Multiplying it by the score and taking a conditional expectation yields zero. A baseline $b_t$ fixed given the same history also has zero expected score contribution. This gives

$$
\nabla_\theta J(\theta)
=\mathbb E_{\pi_\theta}\left[
\sum_{t=0}^{T-1}\gamma^t z_t\bigl(G_t-b_t\bigr)\right].
$$

The trajectory is drawn with the same fixed policy that appears in the score. When implementing this actor update, treat the entire return-minus-baseline signal as a constant with respect to the policy gradient, even if a learned baseline shares features with the actor.

**Check the discount convention.** At time $t=1$ in the game, a reward of 3 is immediate relative to the second decision. Its contribution to $J$ has weight 0.9 relative to the start. Dropping the outer weight while keeping the same trajectory sampling rule changes the expected gradient. Sampling decisions according to a discounted visitation distribution can incorporate that weight in another way.

### G.3 Policy gradient theorem in visitation form

Return to a finite stationary discounted MDP. Assume differentiable action probabilities and an environment and start law independent of $\theta$. Write $\pi=\pi_\theta$. For a component $\theta_i$, differentiate $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$ and use A.4,

$$
\partial_i V^\pi(s)=
\sum_a\partial_i\pi(a\mid s)Q^\pi(s,a)
+\gamma\sum_jP_\pi(s,j)\partial_i V^\pi(j).
$$

The first term changes today's choice. The second carries the consequences of changing choices in future states. Solve this linear system as in E.2, multiply by the start distribution and collect all components,

$$
\nabla_\theta J(\theta)=
\sum_s m_\pi(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)Q^\pi(s,a).
$$

On positive policy support, substitute $\nabla\pi=\pi\nabla\log\pi$ and $m_\pi=d_\pi/(1-\gamma)$ to obtain

$$
\nabla_\theta J(\theta)=\frac{1}{1-\gamma}
\mathbb E_{s\sim d_\pi,\,a\sim\pi(\cdot\mid s)}
\left[\nabla_\theta\log\pi_\theta(a\mid s)Q^\pi(s,a)\right].
$$

This is a discounted start-state form of the **policy gradient theorem**. The changing visitation distribution is accounted for in the recursion. Its derivative need never be estimated explicitly. For bounded episodic tasks at $\gamma=1$, use the finite sum in G.2 or unnormalized preterminal visit counts. The normalized formula above requires $\gamma<1$.

### G.4 From two logits to many actions

For action preferences $h_i(s)$ define the softmax probabilities
$\pi(i\mid s)=\exp(h_i(s))/\sum_j\exp(h_j(s))$. Taking the log and differentiating with respect to preference $h_k$ gives

$$
\frac{\partial\log\pi(a\mid s)}{\partial h_k}
=\mathbf1\{k=a\}-\pi(k\mid s).
$$

The score vector sums to zero. For logits $(0,\theta_s)$ and action $a\in\{0,1\}$, the derivative with respect to $\theta_s$ is $a-p_s$, exactly the expression used in the game. For neural-network preferences, propagate this vector back through the network using the chain rule.

### G.5 Which baseline minimizes variance?

Fix one decision time and state. For score vector $z$ and scalar return $G$, the conditional mean of $z(G-b)$ is independent of a constant $b$ at that state. Minimizing the sum of component variances is therefore equivalent to minimizing $\mathbb E[\|z\|_2^2(G-b)^2\mid s]$. Differentiate this quadratic in $b$ and set the derivative to zero,

$$
b_{\mathrm{opt}}(s)=
\frac{\mathbb E[\|z\|_2^2G\mid s]}{\mathbb E[\|z\|_2^2\mid s]}.
$$

This requires finite second moments and a positive denominator. If the score is always zero, every baseline gives a zero contribution. The formula optimizes a **single conditional contribution**. Cross-time covariance matters for the variance of a whole trajectory gradient.

**Check G.** At Fork let the probability of gambling be $q=0.2$. Compute $V^\pi$ and the variance-minimizing baseline for the scalar logit. Use the conditional mean reward of each action.

<details>
<summary>Solution</summary>

The state value is $0.8(3)+0.2(2)=2.8$. Scores for take three and gamble are $-0.2$ and $0.8$. The squared-score weights including their probabilities are $0.8(0.2^2)=0.032$ and $0.2(0.8^2)=0.128$. The optimal baseline is $(0.032(3)+0.128(2))/0.16=2.2$. Under equal action probabilities both squared scores would be equal and the state value would be optimal for this contribution.

</details>

## H. Actor-Critic and Policy Updates

[Back to actor–critic](#11-actor-critic-methods)

### H.1 How does critic error enter the actor update?

Freeze the current actor $\pi$ and critic $v$ to analyze the next update. Define $e(s)=v(s)-V^\pi(s)$ and set both values to zero at terminal states. Substitute $v=V^\pi+e$ in the one-step TD error,

$$
\mathbb E[\delta_t\mid s,a]
=A^\pi(s,a)+\gamma\sum_jP(j\mid s,a)e(j)-e(s).
$$

The conditional mean equals the exact advantage when the critic is exact. There are two contributions from an approximate critic. The current-state error is the same for every action in that state. The expected next-state error can depend on the chosen action.

Let $z(s,a)=\nabla_\theta\log\pi_\theta(a\mid s)$. Average the difference between the TD-based and exact-advantage actor signals over actions at this state. The term in $e(s)$ cancels because $\mathbb E_\pi[z\mid s]=0$. The remaining conditional bias, before the outer time weight and step size, is

$$
\mathbb E_\pi[z(\delta_t-A^\pi(s,A_t))\mid s]
=\gamma\sum_a\pi(a\mid s)z(s,a)\sum_jP(j\mid s,a)e(j).
$$

If all actions have the same expected next-state error, the right-hand side also cancels. A large current-state error can change the variance and individual updates even when its mean contribution is zero. Updating the critic and actor repeatedly changes both the errors and the state visitation distribution. This one-step calculation analyzes a fixed pair of estimates.

### H.2 An error that reverses the gradient

At uniform play, the Start logit has true gradient $0.0625$. Set the critic's estimate of Fork to 2, an error of $-0.5$. Cashing out leads to End, whose error is zero. Waiting leads to Fork. Its probability and score are both 0.5, so the bias at Start is $0.9(0.5)(0.5)(-0.5)=-0.1125$. The expected update signal becomes $-0.05$. The actor now moves in the wrong direction on average.

```python
def expected_start_signal(start_estimate, fork_estimate):
    probability_wait = 0.5
    scores = np.array([-probability_wait, 1 - probability_wait])
    errors = np.array([
        2.0 - start_estimate,
        GAME_DISCOUNT * fork_estimate - start_estimate,
    ])
    return uniform_game[START] @ (scores * errors)

assert np.isclose(expected_start_signal(2.125, 2.5), 0.0625)
assert np.isclose(expected_start_signal(0.0, 2.5), 0.0625)
assert np.isclose(expected_start_signal(2.125, 2.0), -0.05)
```

### H.3 Accumulate evidence across several transitions

Appendix C gives a family of advantage estimates for a fixed critic over a complete episode,

$$
\hat A_t^\lambda=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}
=G_t^\lambda-v(S_t).
$$

At $\lambda=0$ this is a one-step TD error. At $\lambda=1$ it is a full return minus a state baseline. Intermediate values discount distant TD errors more strongly. The reverse recursion $\hat A_t^\lambda=\delta_t+\gamma\lambda\hat A_{t+1}^\lambda$ computes all estimates in one pass.

At a true ending, zero the continuation and stop the recursion. At an external cutoff, bootstrap the final TD error with the last pre-reset observation and stop accumulation at the end of the collected segment. In particular, at $\lambda=1$ on a truncated segment the estimate still contains a bootstrap term. These weighted residuals underlie [generalized advantage estimation](https://arxiv.org/abs/1506.02438).

### H.4 Optional extension — What PPO-Clip clips

For data collected with $\pi_{\mathrm{old}}$, define the probability ratio $u=\pi_\theta(a\mid s)/\pi_{\mathrm{old}}(a\mid s)$ for an observed action. Hold its advantage estimate $\hat A$ fixed. For $0<\epsilon<1$, PPO-Clip maximizes a sample average of

$$
\min\left(u\hat A,\ \operatorname{clip}(u,1-\epsilon,1+\epsilon)\hat A\right).
$$

Here $\epsilon$ is a clipping width. It has a different role from ε-greedy exploration. For $\hat A>0$, the objective becomes flat for this sample when $u>1+\epsilon$. For $\hat A<0$, it becomes flat when $u<1-\epsilon$. Parameter sharing and contributions from other samples can still push a ratio outside this interval. [Schulman et al., 2017](https://arxiv.org/abs/1707.06347)

**Check H.** Take $\epsilon=0.2$ and $u=1.4$. Compute the sample objective first for $\hat A=2$ and then for $\hat A=-2$. Why does the sign matter?

<details>
<summary>Solution</summary>

For +2, take $\min(2.8,2.4)=2.4$. Further increasing the probability no longer helps this term. For −2, take $\min(-2.8,-2.4)=-2.8$. Increasing the probability of an action judged worse than average still reduces this term. Clipping every ratio unconditionally would give a different objective.

</details>

[Return to the course map](#course-map) · [Return to the appendix reading map](#reading-map)

# References and Further Reading

The games, numerical examples and lab implementations are small teaching examples. For the original algorithms, broader assumptions and larger experiments, consult the works below.

| Course chapters | Reading | What to look for |
|---|---|---|
| 1–11 | Sutton, R. S., & Barto, A. G. (2018). [*Reinforcement Learning: An Introduction*, 2nd ed.](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) MIT Press. | Chapters 2–7 on tabular methods and multistep bootstrapping. Chapters 9–13 on approximation, traces and policy gradients. [Section-by-section reading map](#reading-map). |
| 5–6 | Farama Foundation. [*Handling time limits*](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/). Gymnasium documentation. | Termination, truncation and bootstrapping |
| 6 | Watkins, C. J. C. H., & Dayan, P. (1992). [Q-learning](https://doi.org/10.1007/BF00992698). *Machine Learning*, 8, 279–292. | Tabular convergence assumptions |
| 7 | Ng, A. Y., Harada, D., & Russell, S. (1999). [Policy invariance under reward transformations: Theory and application to reward shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf). *ICML*. | Potential-based changes to reward |
| 8, 12 | Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). [Deep reinforcement learning at the edge of the statistical precipice](https://arxiv.org/abs/2108.13264). *NeurIPS*. | Uncertainty and comparisons across runs and tasks |
| 9 | Mnih, V., et al. (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). *Nature*, 518, 529–533. | Replay and a separate network for DQN targets |
| 9 | van Hasselt, H., Guez, A., & Silver, D. (2016). [Deep reinforcement learning with double Q-learning](https://arxiv.org/abs/1509.06461). *AAAI*. | Maximization bias and separating selection from evaluation |
| 10 | Williams, R. J. (1992). [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696). *Machine Learning*, 8, 229–256. | REINFORCE and stochastic gradients |
| 11 | Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). | The clipped policy objective |
| Appendix E | Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P. (2015). [Trust region policy optimization](https://proceedings.mlr.press/v37/schulman15.html). *ICML*, 1889–1897. | Relating the performance of two policies through advantages and state visitation |
| Appendix H | Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2015). [High-dimensional continuous control using generalized advantage estimation](https://arxiv.org/abs/1506.02438). arXiv preprint. | Multistep advantage estimates |
