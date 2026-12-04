# Reinforcement Learning — Foundations and Practice

**Clément Gicquel** · AI Solution Architect  
24 hours · Python · CPU only · open-source tools

## Course Map

| Day | Guiding question | Chapters |
|---|---|---|
| 1 | What makes a decision good when its consequences unfold over time? | [1. Interaction](#1-learning-through-interaction) · [2. MDPs](#2-sequential-decisions-and-markov-decision-processes) · [3. Values and Bellman equations](#3-value-functions-and-bellman-equations) · [4. Planning](#4-planning-with-a-known-model) |
| 2 | How do we learn values and improve decisions from experience? | [5. Monte Carlo and TD](#5-monte-carlo-and-temporal-difference-learning) · [6. SARSA and Q-learning](#6-learning-to-act-with-sarsa-and-q-learning) · [7. Exploration and rewards](#7-exploration-and-reward-design) · [8. Evaluation](#8-evaluating-a-reinforcement-learning-agent) |
| 3 | How can we share experience across states or learn action probabilities directly? | [9. DQN](#9-from-q-tables-to-deep-q-networks) · [10. Policy gradients](#10-learning-a-policy-directly) · [11. Actor–critic](#11-actor-critic-methods) · [12. Assessment](#12-experimental-review-and-assessment) |

[Course roadmap](#0-course-roadmap--learning-objectives) · [Method comparison](#method-comparison) · [Glossary](#glossary) · [References](#references-and-further-reading)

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

Run all `python` blocks **in reading order in the same session**. Every environment, helper and model used by the labs is defined below. Matplotlib displays the plots. In a script, close each figure to continue. In the core labs, no external dataset or account is needed.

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

The individual multiple-choice assessment covers Chapters 1–11. The team project builds a comparison on Gridworld over the three days. Its checkpoints form one notebook and a short decision report. Chapter 12 gives the project brief, a suggested rubric and practice questions with explanations.

| Milestone | Evidence to keep |
|---|---|
| End of Day 1 | A complete task description, a hand-written policy, a planning solution and one checked decision |
| End of Day 2 | A learned table, a diagnosis of one failure and a written evaluation protocol |
| End of Day 3 | A frozen comparison, a trajectory that explains a result and a recommendation with limits |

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

A **Markov decision process (MDP)** describes a task through its states, possible actions and probabilistic consequences. We specify the state space $\mathcal S$, available actions $\mathcal A(s)$, a joint model $p(s',r\mid s,a)$, an initial state distribution $\rho_0$ and an objective. The model gives a probability for each possible pair of next state and reward. For any valid $(s,a)$ these probabilities sum to one. A policy $\pi(a\mid s)$ supplies a separate probability distribution over actions.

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

For $V^\pi$, let the policy pick the first action and every later action. For $Q^\pi$, commit to the specified first action, then follow $\pi$. This latter interpretation also defines the value of an action that $\pi$ would never select.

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

---

# 4. Planning with a Known Model

## 4.1 What Happens When Decisions Form a Loop?

The game had a last decision we could solve first. A grid can bring you back to a square you visited earlier. The value of one square may depend on its neighbor, whose value in turn depends on the first square. Where should we start?

Suppose we approximate all future values by zero. One backup then sees one reward ahead. A second round sees two rewards ahead. Repeating the process carries information about distant consequences back toward the start. This is **dynamic programming**.

**Learning objectives.** Evaluate a fixed policy, distinguish policy iteration from value iteration, implement a Bellman backup and verify a computed solution.

## 4.2 The Six-Cell Gridworld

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

### Going further — Why can we stop?

For a finite discounted MDP, the Bellman optimality operator $T$ contracts the maximum absolute difference between two value vectors by a factor of at most $\gamma$. An average of differences cannot exceed the largest absolute difference, and neither can the difference of two maxima. Multiplying the continuation by $\gamma$ gives the contraction.

If the **Bellman residual** is $\|TV-V\|_\infty$, then

$$
\|V-V^\star\|_\infty\leq \frac{\|TV-V\|_\infty}{1-\gamma}.
$$

This bound concerns the supplied model. A numerically accurate solution to a misspecified model can still make poor decisions in another environment.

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

A TD update can be made immediately and can have less sampling variance. An inaccurate continuation estimate introduces error into its target. The relative benefit depends on the task, representation and step sizes.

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

### Going further — What would justify a convergence claim?

For finite discounted tabular Q-learning, the classical result requires conditions including repeated coverage of all relevant state–action pairs and suitable decreasing learning rates. For each pair a common condition is $\sum_n\alpha_n=\infty$ and $\sum_n\alpha_n^2<\infty$. Our short experiment uses a constant step size. Inspect variability and action rankings instead of inferring convergence from a single stable-looking run. [Watkins and Dayan, 1992](https://doi.org/10.1007/BF00992698)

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

### Going further — Can extra feedback preserve the objective?

Suppose you add $F_t=\gamma\Phi(S_{t+1})-\Phi(S_t)$ to each reward. Here $\Phi$ is a fixed function of state called a **potential**. Summing the discounted additions over an episode gives

$$
\sum_{t=0}^{T-1}\gamma^t F_t=-\Phi(S_0)+\gamma^T\Phi(S_T).
$$

The intermediate terms cancel. If terminal potentials are zero, the extra return is the same for all paths from a given start. The ranking of policies is preserved for a fixed start distribution. An arbitrary bonus at each step has no such cancellation and can reward prolonging the episode.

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

---

# 9. From Q-Tables to Deep Q-Networks

## 9.1 What Should Change in a State We Have Never Visited?

A table stores a separate number for every state–action pair. Improve one entry and the others stay exactly as they were. What if two states have something in common?

Suppose a state contains six quantities, each recorded in 20 bins. Four actions require $4\times20^6=256$ million table entries. Many combinations may never occur during training. We would like experience in one state to influence estimates in related states.

In supervised regression you chose features and a function family. We make the same choice here for $Q_\theta(s,a)$. Nearby feature vectors may then share information. A wall or a sudden change in reward can make two neighboring states behave very differently.

**Learning objectives.** Explain parameter sharing, construct a DQN regression target, identify which parameters receive gradients, and test the effect of replay and target updates.

## 9.2 From One Table Entry to Shared Parameters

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

## 10.3 Derive REINFORCE

We want to maximize $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[G_0]$. Write the expectation as a sum over trajectories. The likelihood identity $\nabla p_\theta=p_\theta\nabla\log p_\theta$ gives

$$
\nabla_\theta J=\mathbb E\left[G_0\nabla_\theta\log p_\theta(\tau)\right].
$$

Assume the environment dynamics, rewards and start distribution do not depend directly on $\theta$. A trajectory probability is a product of the initial probability, action probabilities and environment probabilities. Its log derivative therefore sums the derivatives of the action log probabilities.

For the decision at time $t$, past rewards are already known. Conditional on the history, the average log-probability gradient of the next action is zero. The contribution of past rewards therefore vanishes in expectation. Keeping only the reward-to-go yields the episodic estimator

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

Subtract a quantity $b(s)$ from the return at state $s$. Holding the baseline fixed in the actor update, the expected contribution of this subtraction is zero,

$$
\sum_a\pi_\theta(a\mid s)\,b(s)\nabla_\theta\log\pi_\theta(a\mid s)
=b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)=0.
$$

An action-independent baseline can reduce variance. A common choice estimates the state's usual return. It gives the update a relative interpretation. The same positive payoff can be disappointing in a valuable state and encouraging in a difficult one.

> **Stop and think.** The player gambles and receives −2. What happens if the baseline is set equal to the observed return on every step?
>
> **Answer.** Every difference becomes zero. A useful baseline is available independently of the sampled action and its current outcome. In our code, read the old estimate before using the episode to update it.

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

# References and Further Reading

The games, numerical examples and lab implementations are small teaching examples. For the original algorithms, broader assumptions and larger experiments, consult the works below.

| Course chapters | Reading | What to look for |
|---|---|---|
| 1–11 | Sutton, R. S., & Barto, A. G. (2018). [*Reinforcement Learning: An Introduction*, 2nd ed.](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) MIT Press. | Chapters 2–6 on bandits, MDPs, planning, MC and TD. Chapters 9–11 and 13 on approximation and policy gradients. |
| 5–6 | Farama Foundation. [*Handling time limits*](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/). Gymnasium documentation. | Termination, truncation and bootstrapping |
| 6 | Watkins, C. J. C. H., & Dayan, P. (1992). [Q-learning](https://doi.org/10.1007/BF00992698). *Machine Learning*, 8, 279–292. | Tabular convergence assumptions |
| 7 | Ng, A. Y., Harada, D., & Russell, S. (1999). [Policy invariance under reward transformations: Theory and application to reward shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf). *ICML*. | Potential-based changes to reward |
| 8, 12 | Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A., & Bellemare, M. G. (2021). [Deep reinforcement learning at the edge of the statistical precipice](https://arxiv.org/abs/2108.13264). *NeurIPS*. | Uncertainty and comparisons across runs and tasks |
| 9 | Mnih, V., et al. (2015). [Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236). *Nature*, 518, 529–533. | Replay and a separate network for DQN targets |
| 9 | van Hasselt, H., Guez, A., & Silver, D. (2016). [Deep reinforcement learning with double Q-learning](https://arxiv.org/abs/1509.06461). *AAAI*. | Maximization bias and separating selection from evaluation |
| 10 | Williams, R. J. (1992). [Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://doi.org/10.1007/BF00992696). *Machine Learning*, 8, 229–256. | REINFORCE and stochastic gradients |
| 11 | Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). | The clipped policy objective |
