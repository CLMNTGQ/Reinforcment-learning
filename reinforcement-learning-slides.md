---
marp: true
math: katex
theme: deftech3
size: 16:9
paginate: true
class: compact
header: 'Reinforcement Learning — Foundations and Practice'
footer: '43.1240° N · 5.9280° E'
style: |
  section { --frame-right:calc(30% + 44px); --deftech-author:""; }
  section.full-width { display:flex; flex-direction:column; justify-content:center; align-items:stretch; padding:86px 44px 72px; text-align:left; font-size:24px; }
  section.full-width:is(.accent-band,.takeaway,.objectives) { justify-content:flex-start; padding-top:88px; }
  section.full-width > :is(h1,h2,h3):first-of-type { margin-top:0; }
  section.concept > h2:first-of-type { margin:0 0 16px; font-size:40px; }
  section.concept.image-right > p:first-of-type:has(> img:only-child) { inset:0 0 0 auto; height:100%; margin:0; }
  section.concept > header, section.full-width > header { top:36px; height:33px; left:44px; right:var(--frame-right); border:0; padding:0; font:400 16px/1.25 var(--deftech-sans); }
  section.concept > footer, section.full-width > footer { bottom:20px; height:32px; left:0; right:0; border:0; font-size:12px; text-align:center; }
  section.concept > footer::before, section.full-width > footer::before { left:128px; font-size:12px; }
  section > footer::after { display:none; content:none; }
  section.concept::after, section.full-width::after { top:auto; bottom:23px; left:44px; right:auto; width:68px; border:0; padding:0; text-align:right; font:400 12px/17px var(--deftech-mono); content:attr(data-marpit-pagination); }
  section.concept[data-marpit-pagination-total]::after, section.full-width[data-marpit-pagination-total]::after { content:attr(data-marpit-pagination) " / " attr(data-marpit-pagination-total); }
  section.concept.watermark { padding-inline:44px; isolation:isolate; justify-content:center; }
  section.concept.watermark > p:first-of-type:has(> img:only-child) { inset:80px 0 66px; width:100%; opacity:1; z-index:-1; }
  section.concept.watermark > :is(p,ul,ol,h1,h2,h3,blockquote), section.concept.watermark strong { color:#fff; }
  section { --deftech-course: "Reinforcement Learning · Foundations and Practice"; }
  section.full-width:has(> h2) { justify-content:flex-start; padding-top:88px; }
  section.full-width > h2:first-of-type { font-size:40px; margin:0 0 16px; }
  section.full-width:has(> h2) > p { font-size:24px; line-height:1.32; margin:0 0 14px; }
  section.full-width.diagram > p:has(> img:only-child) { flex:1 1 0; min-height:0; margin:10px 0; }
  section.full-width.diagram img { display:block; width:100%; height:100%; object-fit:contain; }
  section.diagram .katex-display { margin:0.18em 0; }
  section.full-width.side-art { padding-right:var(--frame-right); }
  section.side-art > p:first-of-type { position:absolute; inset:0 0 0 auto; width:30%; margin:0; }
  section.side-art > p:first-of-type img { display:block; width:100%; height:100%; object-fit:cover; }
  section.side-art > h1 { font-size:54px; }
---

<!-- _class: full-width side-art -->
<!-- _paginate: false -->

![Research drones above Toulon Bay at sunset](images/rl/illustrations/001-cover.webp)

# Reinforcement Learning
# Foundations and Practice

24 hours · CPU only · Python

**Clément Gicquel** · AI Solution Architect

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 00 — Course roadmap](images/rl/transitions/00.webp)

---

<!-- _class: full-width side-art -->
<!-- header: "[0] — Course roadmap" -->

![Robotics lab overlooking the bay](images/rl/illustrations/002-roadmap.webp)

Day 1

# 0. Course roadmap

---

<!-- _class: full-width  -->

## Three days, one decision problem

Day 1 · Given the consequences of each action, compute a policy.

Day 2 · Hide the model. Learn from sampled transitions.

Day 3 · Share parameters across states or learn a policy directly.

> At each stage, explain one decision and test it against a reference.

---

<!-- _class: full-width  -->

## Your lab notebook

Use Python 3.12, NumPy 2.3.5 and Matplotlib 3.10.8 on CPU.

Run the Python cells of `reinforcement-learning-course.md` in order. Slide excerpts use those definitions.

Keep a baseline, an annotated episode and a comparison across training runs.

Assessment · individual MCQ and team review. Proofs in A–H are optional.

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 01 — Learning through interaction](images/rl/transitions/01.webp)

---

<!-- _class: full-width -->
<!-- header: "[1] — Learning through interaction" -->

Day 1

# 1. Learning through interaction

---

<!-- _class: concept image-right  -->

![A gripper poised over three buttons](images/rl/illustrations/006-buttons.webp)

## Which button would you press?

Three buttons pay 0 or 1 with different unknown probabilities.

After trying each once, you have observed 1, 0 and 0.

> You have one press left. Now imagine you have 197 left. Would you make the same choice?

---

<!-- _class: concept image-right diagram  -->

![Only the selected button lights up](images/rl/illustrations/007-feedback.webp)

## What feedback does the agent get?

A **policy** selects an action given the available information.

The **environment** returns a reward and a new observation.

Only the chosen button's payout is revealed. The agent influences which evidence it collects.

In a stationary bandit the payout laws stay fixed across turns.

![What feedback does the agent get?](images/rl/schemas/rl--007--what-feedback-does-the-agent-get.svg)

---

<!-- _class: concept image-right  -->

![Separate token collections for each arm](images/rl/illustrations/008-estimates.webp)

## One estimate per arm

$$
Q_{n+1}=Q_n+\frac{1}{n+1}(r-Q_n)
$$

Here $n$ counts earlier trials of this arm. The term in parentheses is the prediction error.

After $1,0,1$ the mean is $2/3$. A zero changes it to $2/3+(0-2/3)/4=1/2$.

---

<!-- _class: concept image-right diagram  -->

![Three buttons and a random selector](images/rl/illustrations/009-exploration.webp)

## How often does ε-greedy explore?

With probability $1-\epsilon$, choose a maximizing action. Otherwise draw uniformly from **all** $k$ actions.

$$
P(\text{unique greedy action})=1-\epsilon+\epsilon/k
$$

For three arms and $\epsilon=0.15$, the greedy arm gets 90% of choices. Each other arm gets 5%.

![How often does ε-greedy explore?](images/rl/schemas/rl--009--how-often-does-epsilon-greedy-explore.svg)

---

<!-- _class: concept image-right  -->

![A repeatedly pressed button shows wear](images/rl/illustrations/010-early-luck.webp)

## Lab · The cost of early luck

Compare $\epsilon=0,0.1,1$ for 200 presses over 60 runs.

Pseudo-regret sums the gaps between the best arm mean and the chosen arm mean.

With means 0.25, 0.45 and 0.65, uniform play loses 0.20 expected points per turn.

> Find a greedy run where the best arm was rarely tried.

---

<!-- _class: full-width accent-band -->

## Exercise 1.1 — Design a fair comparison

Force one trial of each arm before greedy play. Predict one benefit and one remaining weakness. Count those trials in the 200-press budget.

<!--
Every arm now has an observed payout. A single trial is still noisy. The best arm can return zero while a weaker one pays one and continues to attract all later choices. Compare the fraction of runs that finish with the best arm ranked first as well as cumulative regret.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 1.2 — A changing arm

An estimate is 0.8 after 99 trials. The next reward is 0. Compare the sample mean update with a constant step size of 0.2.

<!--
The sample mean becomes 0.792. The constant-step estimate becomes 0.64. The latter responds more quickly to recent evidence and also fluctuates more when the distribution is stable.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 02 — Sequential decisions and Markov decision processes](images/rl/transitions/02.webp)

---

<!-- _class: full-width -->
<!-- header: "[2] — Sequential decisions and Markov decision processes" -->

Day 1

# 2. Sequential decisions and Markov decision processes

---

<!-- _class: concept image-right diagram -->

![Two coins now or another choice between three coins and a gamble](images/rl/illustrations/014-second-choice.webp)

## Two points now or another turn?

At **Start**, cash out for 2 or wait for 0 and move to **Fork**.

At Fork, take 3 or gamble. The gamble pays 8 with probability 0.4 and −2 otherwise.

All choices except waiting end the game.

> Which information about your next choice matters at Start?

![Two points now or another turn?](images/rl/schemas/rl--014--two-points-now-or-another-turn.svg)

---

<!-- _class: concept image-right -->

![Same marble position with a hidden stop raised or lowered](images/rl/illustrations/015-hidden-stop.webp)

## What makes a state sufficient?

Given the current state and action, the history adds no information about the distribution of the next state and reward.

$$
p(s',r\mid H_t,a)=p(s',r\mid s,a)
$$

An **observation** is what the agent receives. Missing time or a hidden regime can make it insufficient.

---

<!-- _class: concept image-right -->

![Two entry funnels and three reward bins on a Galton board](images/rl/illustrations/016-galton.webp)

## Specify the decision problem

Name the states, available actions and initial distribution $\rho_0$.

Specify the outcome law $p(s',r\mid s,a)$ and what ends the task.

The policy $\pi(a\mid s)$ describes choices. The objective $J(\pi)=\mathbb E_\pi[G_0]$ ranks policies.

---

<!-- _class: concept image-right diagram -->

![Two coins immediately or three after one turn, marked by an hourglass](images/rl/illustrations/017-discounted-return.webp)

## Reward today, return from today

$$
G_t=R_{t+1}+\gamma G_{t+1},\qquad G_T=0
$$

At $\gamma=0.9$, waiting and taking three yields $0+0.9(3)=2.7$.

Waiting and gambling yields $7.2$ or $-1.8$, with mean $1.8$.

> At what discount does waiting and taking three tie with cashing out?

![Reward today, return from today](images/rl/schemas/rl--017--reward-today-return-from-today.svg)

---

<!-- _class: concept image-right diagram  -->

![One turn favors two coins now, two turns favor three later](images/rl/illustrations/018-deadline.webp)

## A deadline changes the state

The tie is at $\gamma=2/3$. Discounting changes the weight of later rewards.

A deadline changes which later rewards are possible.

With one decision remaining, cash out. With two and $\gamma=0.9$, wait and take three.

![A deadline changes the state](images/rl/schemas/rl--018--a-deadline-changes-the-state.svg)

---

<!-- _class: concept image-right  -->

![Clouds obscure one of two thermal survey zones](images/rl/illustrations/019-survey.webp)

## Application · A temperature survey

One agent requests a pair of zones for two scientific drones.

A candidate state records the age of each reading and rounds remaining.

> Two maps have identical ages. Only one has persistent cloud cover. Could a request have different consequences?

---

<!-- _class: full-width accent-band -->

## Exercise 2.1 — Discount from the correct time

For rewards $[2,-1,4]$ and $\gamma=0.5$, find $G_2$, $G_1$ and $G_0$. Check using the Python helper.

<!--
$G_2=4$, $G_1=-1+0.5(4)=1$ and $G_0=2+0.5(1)=2.5$. Each return starts with its own immediate reward at weight one.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 2.2 — Find two indistinguishable histories

A library agent chooses whether to order a copy of a book. It sees the number of copies on the shelf. Give two histories with the same observation that call for different decisions.

<!--
The shelf is empty in both. In one history five orders are due tomorrow. In the other there are no pending orders. Pending quantities and delivery times affect future availability. Recording them could make the observation more informative.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 03 — Value functions and Bellman equations](images/rl/transitions/03.webp)

---

<!-- _class: full-width -->
<!-- header: "[3] — Value functions and Bellman equations" -->

Day 1

# 3. Value functions and Bellman equations

---

<!-- _class: concept image-right diagram -->

![Different choices at the same station](images/rl/illustrations/023-bellman.webp)

## Why does a state have several values?

At Fork, always taking three earns 3. Always gambling earns $0.4(8)+0.6(-2)=2$ in expectation.

$V^\pi(s)$ averages returns when every decision follows $\pi$.

$Q^\pi(s,a)$ fixes the first action and follows $\pi$ thereafter.

![Why does a state have several values?](images/rl/schemas/rl--023--why-does-a-state-have-several-values.svg)

---

<!-- _class: concept image-right diagram -->

![Unequal sectors weight the two actions](images/rl/illustrations/024-bellman.webp)

## Average over choices

$$
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)
$$

If taking three has probability 0.8, Fork is worth $0.8(3)+0.2(2)=2.8$.

Advantage $A^\pi=Q^\pi-V^\pi$ measures the gain over the policy average. Here the advantages are $0.2$ and $-0.8$.

![Average over choices](images/rl/schemas/rl--024--average-over-choices.svg)

---

<!-- _class: concept image-right diagram -->

![Possible landings after one glider launch](images/rl/illustrations/025-bellman.webp)

## Average over consequences

Split the return into immediate reward and discounted future return.

Given the next state, the expected future return is its policy value.

$$
Q^\pi(s,a)=\sum_{s',r}p(s',r\mid s,a)[r+\gamma V^\pi(s')]
$$

Terminal continuation is zero.

![Average over consequences](images/rl/schemas/rl--025--average-over-consequences.svg)

---

<!-- _class: concept image-right diagram -->

![Guaranteed coins or a concealed gamble](images/rl/illustrations/026-bellman.webp)

## Where does the maximum belong?

$$
V^\star(s)=\max_a\sum_{s',r}p(s',r\mid s,a)[r+\gamma V^\star(s')]
$$

Average over outcomes **before** comparing actions.

At Fork, $\max(3,2)=3$. Choosing after seeing the gamble would value the turn at 5.

![Where does the maximum belong?](images/rl/schemas/rl--026--where-does-the-maximum-belong.svg)

---

<!-- _class: concept image-right diagram -->

![Routes before and after policy improvement](images/rl/illustrations/027-bellman.webp)

## Lab · Evaluate and improve

Uniform policy · Fork is worth 2.5. Waiting is worth $0.9(2.5)=2.25$. Start is worth $0.5(2)+0.5(2.25)=2.125$.

Greedy improvement · wait, then take three. Start is now worth 2.7.

> Verify both values with `game_values`. Explain why waiting became more valuable.

![Lab · Evaluate and improve](images/rl/schemas/rl--027--lab-evaluate-and-improve.svg)

---

<!-- _class: full-width accent-band -->

## Exercise 3.1 — A change of policy

Take three with probability 0.2 at Fork. Calculate the value of waiting. Would a greedy first move wait if that continuation were fixed?

<!--
The value of Fork is $0.2(3)+0.8(2)=2.2$. Waiting yields $0.9(2.2)=1.98$, so cashing out wins by 0.02. Changing the continuation can reverse the ranking at Start.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 3.2 — An impossible player

Someone values Fork at $0.4\max(8,3)+0.6\max(-2,3)=5$. What information has this calculation given the player?

<!--
It lets the player see the gamble result before deciding whether to gamble. In the stated game, the best expected value is $\max(0.4(8)+0.6(-2),3)=3$.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 04 — Planning with a known model](images/rl/transitions/04.webp)

---

<!-- _class: full-width -->
<!-- header: "[4] — Planning with a known model" -->

Day 1

# 4. Planning with a known model

---

<!-- _class: concept image-right diagram  -->

![Two routes near a pit](images/rl/illustrations/031-planning.webp)

## Gridworld · Which three-move route?

Top row · Start (0), square 1, Pit (2). Bottom row · squares 3, 4, Goal (5).

Entering Goal pays +1. Pit pays −1. Both end play. Other moves cost 0.04.

With probability 0.2 a random direction replaces the request. Walls keep the player in place.

> Starting right and starting down can both reach Goal in three moves. Are they equally good?

![Gridworld · Which three-move route?](images/rl/schemas/rl--031--gridworld-which-three-move-route.svg)

---

<!-- _class: concept image-right  -->

![Evaluating fixed directions on a grid](images/rl/illustrations/032-planning.webp)

## Evaluate a fixed policy

Select transition rows $P_\pi$ and expected rewards $r_\pi$ for that policy.

$$
V^\pi=r_\pi+\gamma P_\pi V^\pi
$$

Solve $(I-\gamma P_\pi)V^\pi=r_\pi$ on the small discounted grid.

Policy iteration alternates exact evaluation and greedy improvement.

---

<!-- _class: concept image-right diagram  -->

![Value spreads backward from the goal](images/rl/illustrations/033-planning.webp)

## Value iteration · One sweep

$$
V_{k+1}(s)=\max_a[\bar r(s,a)+\gamma\sum_j P(j\mid s,a)V_k(j)]
$$

Starting at zero, requesting right at 4 gives $0.85(1)+0.15(-0.04)=0.844$.

At Start every first backup gives −0.04. Later sweeps carry the goal reward back.

![Value iteration · One sweep](images/rl/schemas/rl--033--value-iteration-one-sweep.svg)

---

<!-- _class: full-width  -->

## Lab · Implement the backup

```python
q = R + GAMMA * (P @ values)
updated = q.max(axis=1)
residual = np.max(np.abs(updated - values))
```

Sum over destinations, then compare actions. Repeat until the residual is small.

Use `q.argmax(axis=1)` for decisions. Check them with `evaluate_exact`.

---

<!-- _class: full-width diagram takeaway -->

## Checkpoint · Explain the first move

At discount 0.95 the top-row rule earns about 0.680 from Start. The planner earns 0.762.

The planner starts down, reducing exposure to slips into Pit from square 1.

> Set slip to zero. Compare values even if the maximizing arrows differ.

![Checkpoint · Explain the first move](images/rl/schemas/rl--035--checkpoint-explain-the-first-move.svg)

---

<!-- _class: full-width accent-band -->

## Exercise 4.1 — Two blocked moves

At state 0, request up. With $p=0.2$, calculate the probabilities of landing at 0, 1 and 3. Verify with `P[0, UP]`.

<!--
Up and left are blocked. Up contributes 0.85 and left contributes 0.05, so the probability of staying is 0.90. Right and down contribute 0.05 each.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 4.2 — Implement policy iteration

Begin with `baseline.copy()`. Alternate `evaluate_exact` and `action_values`. Stop when the greedy choice stabilizes. How should you compare your output to value iteration?

<!--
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
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 05 — Monte Carlo and temporal-difference learning](images/rl/transitions/05.webp)

---

<!-- _class: full-width -->
<!-- header: "[5] — Monte Carlo and temporal-difference learning" -->

Day 2

# 5. Monte Carlo and temporal-difference learning

---

<!-- _class: concept image-right -->

![robot mechanical marble game repeating trials with the same locked selector dial, collection of different outcomes](images/rl/illustrations/fixed-policy.webp)

## Keep the policy fixed

Prediction estimates what a given policy earns. Use uniform play in the two-step game.

Monte Carlo waits for a complete return. TD(0) can update after one transition.

Both move an estimate toward a target $Y_t$ by adding $\alpha(Y_t-V(S_t))$.

---

<!-- _class: concept image-right diagram -->

![stacked comparison: optical sensor at finish reads all collected coins; second sensor halfway reads immediate coin plus projected faint future coins](images/rl/illustrations/mc-td-targets.webp)

## Two ways to estimate the future

$$
Y_t^{MC}=G_t,\qquad Y_t^{TD}=R_{t+1}+\gamma V(S_{t+1})
$$

**Bootstrapping** uses an estimate inside another estimate's target.

MC inherits randomness from later rewards. TD can inherit error from the current estimate.

![Two ways to estimate the future](images/rl/schemas/rl--040--two-ways-to-estimate-the-future.svg)

---

<!-- _class: concept image-right diagram -->

![same white pawn path stopping at an intermediate reward estimate projected in violet versus actual gold coins at finish, two stacked views](images/rl/illustrations/same-episode.webp)

## Same episode, different targets

Wait, then take three. Initial values are 1 and 2. Use $\alpha=0.5$, $\gamma=0.9$.

MC updates Start to $1+0.5(2.7-1)=1.85$.

Forward TD updates Start to $1+0.5(1.8-1)=1.4$.

> Run `compare_prediction`. Why do both methods agree at Fork?

![Same episode, different targets](images/rl/schemas/rl--041--same-episode-different-targets.svg)

---

<!-- _class: concept image-right diagram -->

![Robotics illustration for What does a learning rate remember?](images/rl/illustrations/learning-rate.webp)

## What does a learning rate remember?

For a fixed target $Y$, each update leaves $1-\alpha$ of the previous error.

With $V=1$, $Y=3$, and $\alpha=0.5$, two updates give $2$, then $2.5$.

> With $\alpha=1$, what happens if the next sampled target is zero?

![What does a learning rate remember? — worked example](images/rl/schemas/learning-rate.svg)

---

<!-- _class: concept image-right diagram -->

![two stacked rover scenes, upper dock reached and powered down, lower camera recording cut off by shutter while rover still on active track](images/rl/illustrations/termination-truncation.webp)

## What ended the episode?

**Termination** ends the task. Keep the last reward and set continuation to zero.

**Truncation** stops collection. Bootstrap from the last observation before reset.

A deadline built into the task belongs in the state or time index.

![What ended the episode?](images/rl/schemas/rl--042--what-ended-the-episode.svg)

---

<!-- _class: full-width accent-band -->

## Exercise 5.1 — The last observation

The reward is −1, the next value is 5 and $\gamma=0.9$. Compute the target for a true ending and for an external cutoff.

<!--
At termination the target is −1. At a cutoff the target is $-1+0.9(5)=3.5$. Using the reset observation in the second calculation would assign the continuation of a different episode.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 5.2 — Between MC and TD

Construct a two-step target using two observed rewards and one value estimate. What happens if the second reward ends the task?

<!--
The target is $R_{t+1}+\gamma R_{t+2}+\gamma^2V(S_{t+2})$. If the second reward ends the task, the final term vanishes. This is an example of an $n$-step return.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 06 — Learning to act with SARSA and Q-learning](images/rl/transitions/06.webp)

---

<!-- _class: full-width -->
<!-- header: "[6] — Learning to act with SARSA and Q-learning" -->

Day 2

# 6. Learning to act with SARSA and Q-learning

---

<!-- _class: concept image-right -->

![robot at switch with two distinct controllers, one physical spinner and one bright best-route selector](images/rl/illustrations/next-action-policy.webp)

## Which policy supplies the next action?

The behavior policy collects the transition. The target policy defines the continuation.

Control interleaves value updates and policy improvement.

> The next values are 5 and −1. Exploration selects the second action. Which value belongs in the target?

---

<!-- _class: concept image-right diagram -->

![robotic gripper following actual spinner selection toward dimmer one of two paths](images/rl/illustrations/sarsa-sampled-action.webp)

## SARSA follows the sampled choice

$$
Y_t=R_{t+1}+\gamma Q(S_{t+1},A_{t+1})
$$

Choose the next action once and carry it into the next step.

This on-policy update reflects the costs of continued exploration.

![SARSA follows the sampled choice](images/rl/schemas/rl--047--sarsa-follows-the-sampled-choice.svg)

---

<!-- _class: concept image-right diagram -->

![robotic camera looking ahead and highlighting richest of several visible reward trays](images/rl/illustrations/q-learning-greedy.webp)

## Q-learning assumes greedy continuation

$$
Y_t=R_{t+1}+\gamma\max_b Q(S_{t+1},b)
$$

Exploratory behavior can supply the transition. The target uses the best next estimate.

This is off-policy control. Data can still be collected online.

![Q-learning assumes greedy continuation](images/rl/schemas/rl--048--q-learning-assumes-greedy-continuation.svg)

---

<!-- _class: concept image-right diagram -->

![same mechanical lever shown in two stacked close-ups tilting opposite directions under different feedback](images/rl/illustrations/opposite-updates.webp)

## One update reverses direction

Current $Q=2$, reward $-1$, $\gamma=0.9$, $\alpha=0.2$.

SARSA target $-1.9$ gives $2+0.2(-1.9-2)=1.22$.

Q-learning target $3.5$ gives $2+0.2(3.5-2)=2.30$.

> What if the next state is terminal?

![One update reverses direction](images/rl/schemas/rl--049--one-update-reverses-direction.svg)

---

<!-- _class: full-width  -->

## Lab · Compare frozen decisions

```python
target = control_target(reward, terminated, q[next_s],
                        next_a, method, GAMMA)
q[s, a] += alpha * (target - q[s, a])
```

Train both methods for 3,000 transitions. Compare visit counts and exact values of their greedy policies.

A finite run with constant step size can match optimal actions while estimates remain inaccurate.

---

<!-- _class: full-width accent-band -->

## Exercise 6.1 — Average over the exploring policy

With next values $[5,-1]$, two actions and $\epsilon=0.2$, compute the Expected SARSA target for reward −1 and $\gamma=0.9$.

<!--
The action probabilities are 0.9 and 0.1. The expected continuation is $0.9(5)+0.1(-1)=4.4$. The target is $-1+0.9(4.4)=2.96$. This removes the randomness of drawing the next action from the target while retaining the effect of exploration.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 6.2 — When changing a table changes nothing

A learned row is $[0.1,0.4,0.2,0.3]$ and the reference row is $[0.6,0.9,0.7,0.8]$. Compare the numerical errors and the decisions.

<!--
Every estimate is 0.5 too low. Both greedy policies select action 1. Conversely, a tiny numerical error can change a decision when two actions are nearly tied. Report a policy metric alongside value error.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 07 — Exploration and reward design](images/rl/transitions/07.webp)

---

<!-- _class: full-width -->
<!-- header: "[7] — Exploration and reward design" -->

Day 2

# 7. Exploration and reward design

---

<!-- _class: full-width  -->

## Did the agent ever discover the better plan?

Initialize cashing out at 0.1 and waiting at zero. Greedy play earns 2 and keeps cashing out.

Run `explore_game` with several ε values. Compare visits to Fork.

> Change exploration alone. Did the agent see enough outcomes to rank the gamble?

---

<!-- _class: full-width  -->

## Sparse feedback and delayed credit

A sparse signal occurs infrequently. A delayed consequence follows intervening choices.

Credit assignment asks which earlier choices helped produce a later outcome.

A path requiring four independent choices of probability 0.05 occurs with probability $0.05^4$.

---

<!-- _class: concept image-right diagram -->

![Robotics illustration for Inspect the reward components](images/rl/illustrations/reward-components.webp)

## Inspect the reward components

A robot earns one point every time it scans a tile. Scanning the same tile three times earns three points under this rule.

Now award a point only for the first valid scan of each tile. The same trajectory earns one point.

> What must the state record for the new reward to be Markov?

![Inspect the reward components — worked example](images/rl/schemas/reward-components.svg)

---

<!-- _class: concept image-right diagram -->

![Robotics illustration for Separate exploration from reward design](images/rl/illustrations/exploration-diagnosis.webp)

## Separate exploration from reward design

If the agent never reaches a new tile, inspect visitation before changing the reward.

If it reaches new tiles but prefers repeating scans, compare the rewards assigned to both trajectories.

> For each failure, propose one change and one measurement that would test it.

![Separate exploration from reward design — worked example](images/rl/schemas/exploration-diagnosis.svg)

---

<!-- _class: full-width diagram  -->

## Application · Count information once

Zone A is worth 8 points and B is worth 6. A simultaneous duplicate adds no information.

Two A readings score 16 under a per-reading bonus but yield 8 useful points.

A and B score 14 and yield 14 useful points.

> Find two outcomes that the reward and the real objective rank differently.

![Application · Count information once](images/rl/schemas/rl--056--application-count-information-once.svg)

---

<!-- _class: full-width accent-band -->

## Exercise 7.1 — A tempting loop

In a game with $\gamma=0.9$, finishing now pays 1. A repeatable move pays 0.2 and returns to the same state. What does the discounted objective prefer?

<!--
Looping forever yields $0.2/(1-0.9)=2$. Even looping once and then finishing yields $0.2+0.9(1)=1.1$. If quick completion matters, the reward ranks these options incorrectly.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 7.2 — Diagnose before tuning

One team reports zero visits to an important state. Another reaches it reliably and repeatedly collects a bonus without completing the game. Propose one controlled test for each team.

<!--
For the first, increase exploration while keeping the reward fixed and compare visit counts. For the second, calculate the discounted returns of completing and collecting the bonus repeatedly. Remove the bonus in a second run and compare completion rates under the same evaluation metric.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 08 — Evaluating a reinforcement learning agent](images/rl/transitions/08.webp)

---

<!-- _class: full-width -->
<!-- header: "[8] — Evaluating a reinforcement learning agent" -->

Day 2

# 8. Evaluating a reinforcement learning agent

---

<!-- _class: full-width  -->

## What does the curve measure?

Training reward reflects the changing behavior policy and its exploration.

Frozen checkpoints reveal decision quality at a given interaction budget.

Held-out episodes measure the selected policy under specified conditions.

---

<!-- _class: full-width diagram  -->

## Count independent training runs

$$
\bar G_i=\frac1K\sum_j G_{ij},\qquad \bar G=\frac1M\sum_i\bar G_i
$$

More episodes $K$ sharpen the estimate for a policy. More runs $M$ reveal training variability.

Three policies tested 100 times each still give only three independent fits.

![Count independent training runs](images/rl/schemas/rl--061--count-independent-training-runs.svg)

---

<!-- _class: concept image-right diagram -->

![Robotics illustration for Compare policies at the same budget](images/rl/illustrations/paired-evaluation.webp)

## Compare policies at the same budget

Train both learners for the same number of environment interactions. Freeze each policy and evaluate both on the same held-out scenarios.

For each independent training pair, compute the difference between their mean evaluation returns.

> Why can comparing the best run of each learner give a different answer?

![Compare policies at the same budget — worked example](images/rl/schemas/paired-evaluation.svg)

---

<!-- _class: full-width diagram  -->

## Lab · Explain a failure

Scenario 1020 · the fixed rule requests right at Start and reaches 1. It requests down and slips into Pit.

Return $=-0.04+0.95(-1)=-0.99$.

Replay `rollout(planner, 1020)`. Which earlier action changed exposure to the same random event?

![Lab · Explain a failure](images/rl/schemas/rl--062--lab-explain-a-failure.svg)

---

<!-- _class: full-width takeaway -->

## Checkpoint · Freeze the comparison

Specify the baseline, action selection rule, interaction budget and cutoff.

Reserve training seeds and common test scenarios. Separate nominal and changed dynamics.

Report run-level returns, Goal, Pit and cutoff rates. Name the source of each error bar.

---

<!-- _class: full-width accent-band -->

## Exercise 8.1 — A good-looking learning curve

A team trains with decreasing ε and plots the rewards collected during training. The curve rises. Give two explanations and one experiment that distinguishes them.

<!--
The action rankings may have improved. The agent may also have become less random while preserving the same rankings. Evaluate saved policies using an identical greedy selection rule and the same validation scenarios at every checkpoint.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 8.2 — Paired outcomes

Across four independent runs, method A minus method B yields $[0.10,0.08,-0.06,0.00]$. Summarize the evidence.

<!--
The mean difference is 0.03. Two runs favor A, one favors B and one ties. The direction varies, and four observations support only a limited claim. Show the individual differences and examine the negative case.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 09 — From Q-tables to deep Q-networks](images/rl/transitions/09.webp)

---

<!-- _class: full-width -->
<!-- header: "[9] — From Q-tables to deep Q-networks" -->

Day 3

# 9. From Q-tables to deep Q-networks

---

<!-- _class: full-width diagram  -->

## When should estimates share information?

Six inputs with 20 bins each and four actions require 256 million table entries.

A function $Q_\theta(s,a)$ shares parameters across states.

> Adjacent squares can have very different risks. When might sharing hurt?

![When should estimates share information?](images/rl/schemas/rl--067--when-should-estimates-share-information.svg)

---

<!-- _class: full-width diagram  -->

## A linear model reveals the mechanism

For $Q_\theta(s,a)=\theta_a^\top x(s)$, fit a fixed target $y$.

$$
\Delta\theta_a=\alpha(y-Q_\theta(s,a))x(s)
$$

The change at another state depends on $x(s)^\top x(u)$. Distinct one-hot states give zero transfer.

![A linear model reveals the mechanism](images/rl/schemas/rl--068--a-linear-model-reveals-the-mechanism.svg)

---

<!-- _class: full-width diagram  -->

## DQN · Build the regression label

$$
y=r+\gamma(1-d)\max_b Q_{\bar\theta}(s',b)
$$

$d=1$ at true termination. Freeze target parameters $\bar\theta$ during the update.

With reward −0.04, discount 0.95 and continuation 0.8, the label is 0.72.

![DQN · Build the regression label](images/rl/schemas/rl--069--dqn-build-the-regression-label.svg)

---

<!-- _class: full-width diagram  -->

## Which output receives a target?

$$
L(\theta)=\frac{1}{2B}\sum_i[Q_\theta(s_i,a_i)-y_i]^2
$$

Gather the output for the recorded action. Shared weights can affect other predictions.

The last layer is linear. Action values can be negative and need not sum to one.

![Which output receives a target?](images/rl/schemas/rl--070--which-output-receives-a-target.svg)

---

<!-- _class: full-width diagram  -->

## Lab · Replay and target refresh

Sample 32 stored transitions. Update online weights every four interactions after warm-up.

Copy weights every 100 interactions. Compare with a copy every step.

Then test contiguous batches. This changes both correlation and sample age.

> Compare frozen policies across seeds as well as regression loss.

![Lab · Replay and target refresh](images/rl/schemas/rl--071--lab-replay-and-target-refresh.svg)

---

<!-- _class: full-width accent-band -->

## Exercise 9.1 — Find the accidental shared weights

A student writes `target_net = online.copy()`. Why might the target change after every gradient step?

<!--
The dictionary is new but its arrays are shared. In-place updates mutate those same arrays. Copy every array and check that it shares no memory with its online counterpart.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 9.2 — A small maximum with a large bias

Two actions both have true value zero. Each estimate independently equals +1 or −1 with equal probability. Find the expected maximum of the two estimates.

<!--
Only the pair $(-1,-1)$ has maximum −1. The other three pairs have maximum +1. The expected maximum is $0.75-0.25=0.5$. Even unbiased estimates can yield an upward-biased maximum. Double DQN separates action selection by the online network from evaluation of that selected action by the target network.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 10 — Learning a policy directly](images/rl/transitions/10.webp)

---

<!-- _class: full-width -->
<!-- header: "[10] — Learning a policy directly" -->

Day 3

# 10. Learning a policy directly

---

<!-- _class: full-width  -->

## From values to probabilities

At Start, action 1 means wait. At Fork it means gamble.

$$
p_s=\pi_\theta(1\mid s)=\frac{1}{1+\exp(-\theta_s)}
$$

The log-probability derivative for a sampled binary action is $a-p_s$.

---

<!-- _class: full-width diagram  -->

## REINFORCE · Weight the sampled choice

$$
\hat g=\sum_t\gamma^t\nabla_\theta\log\pi_\theta(A_t\mid S_t)G_t
$$

Take an ascent step $\theta\leftarrow\theta+\alpha\hat g$.

The outer discount weights decision time from Start. The return discounts rewards from that decision onward.

![REINFORCE · Weight the sampled choice](images/rl/schemas/rl--076--reinforce-weight-the-sampled-choice.svg)

---

<!-- _class: full-width diagram  -->

## One episode, two logit updates

Uniform policy, wait then take three. Returns are 2.7 and 3.

Start change $=0.1(1-0.5)(2.7)=0.135$.

Fork change $=0.1(0.9)(0-0.5)(3)=-0.135$.

> Why would winning the gamble give a misleading signal?

![One episode, two logit updates](images/rl/schemas/rl--077--one-episode-two-logit-updates.svg)

---

<!-- _class: full-width diagram  -->

## Center the signal

Use $G_t-b(S_t)$ with a reference fixed before sampling the action.

At a state the score averages to zero. Subtracting a state baseline preserves the mean gradient and can reduce variance.

Read the old baseline before fitting it to the new return.

![Center the signal](images/rl/schemas/rl--078--center-the-signal.svg)

---

<!-- _class: full-width  -->

## Lab · Verify the gradient three ways

Let $p$ be the chance of waiting and $q$ the chance of gambling.

$$
J=2(1-p)+0.9p(3-q)
$$

At uniform play the logit derivatives are $0.0625$ and $-0.1125$.

Compare analytical derivatives, central differences and the weighted average over four episodes.

---

<!-- _class: full-width accent-band -->

## Exercise 10.1 — Baseline arithmetic

Repeat the wait-and-take-three update with baselines 2.125 and 2.5, step size 0.1 and both probabilities equal to 0.5.

<!--
The Start change is $0.1(0.5)(2.7-2.125)=0.02875$. The Fork change is $0.1(0.9)(-0.5)(3-2.5)=-0.0225$. Both changes are smaller than in the uncentered example.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 10.2 — A different game

Keep the uniform policy, but lower the discount to 0.5. What happens to the sign of the Start derivative?

<!--
It becomes $0.25[0.5(2.5)-2]=-0.1875$. Waiting becomes less attractive. The objective changed while the transition and reward model stayed fixed.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 11 — Actor–critic methods](images/rl/transitions/11.webp)

---

<!-- _class: full-width -->
<!-- header: "[11] — Actor–critic methods" -->

Day 3

# 11. Actor–critic methods

---

<!-- _class: concept image-right diagram -->

![Robotics illustration for From a return to a learned advantage](images/rl/illustrations/learned-advantage.webp)

## From a return to a learned advantage

REINFORCE weights the policy score by a sampled return, optionally centered by a state baseline.

An actor–critic method can use the one-step TD error instead. The critic predicts the rest of the return, so the actor can update before the episode ends.

> Which estimate can change the direction of the update if the critic is inaccurate?

![From a return to a learned advantage — worked example](images/rl/schemas/learned-advantage.svg)

---

<!-- _class: full-width diagram  -->

## One transition, two updates

The actor chooses actions. The critic estimates the current policy value.

$$
\delta=r+\gamma(1-d)V_w(s')-V_w(s)
$$

The critic moves toward the TD target. The actor uses the error as an advantage estimate.

![One transition, two updates](images/rl/schemas/rl--083--one-transition-two-updates.svg)

---

<!-- _class: full-width diagram  -->

## Why does the sign matter?

With an exact critic and fixed policy, $\mathbb E[\delta\mid s,a]=Q^\pi(s,a)-V^\pi(s)$.

After waiting, $\delta=0+0.9(2.5)-2.125=0.125$.

The score is $0.5$. With actor step size 0.1 the wait logit rises by 0.00625.

![Why does the sign matter?](images/rl/schemas/rl--084--why-does-the-sign-matter.svg)

---

<!-- _class: concept image-right diagram -->

![Robotics illustration for When the critic changes the sign](images/rl/illustrations/critic-sign.webp)

## When the critic changes the sign

Keep $r=0$, $\gamma=0.9$, and $V_w(\mathrm{Start})=2.125$.

With $V_w(\mathrm{Fork})=2.5$, the TD error for waiting is $+0.125$. With $V_w(\mathrm{Fork})=2$, it is $-0.325$.

> The action and transition are identical. Why does the actor now learn to wait less often?

![When the critic changes the sign — worked example](images/rl/schemas/critic-sign.svg)

---

<!-- _class: full-width  -->

## Lab · Is the critic keeping up?

```python
error = reward + GAME_DISCOUNT * critic[next_state] - critic[state]
critic[state] += beta * error
logits[state] += alpha * discount_weight * error * score
```

Compute the error before changing either estimate. End has value zero.

Change `beta`. Compare the critic with exact values of the current actor.

---

<!-- _class: full-width accent-band -->

## Exercise 11.1 — A surprising success

The player gambles at Fork and wins 8. The exact uniform-policy critic at Fork is 2.5. Calculate the sampled TD error and the true advantage of gambling.

<!--
The sampled error is $8-2.5=5.5$. The true advantage is $2-2.5=-0.5$. Averaging over winning and losing gives $0.4(5.5)+0.6(-4.5)=-0.5$. A positive update on one sampled win is compatible with a negative expected advantage.
-->

---

<!-- _class: full-width accent-band -->

## Exercise 11.2 — Two learned baselines

Two implementations both learn a state value. The first updates the actor using $G_t-V_w(S_t)$. The second uses the one-step TD error. Which one requires future rewards from the episode? Which one depends on the critic at the next state?

<!--
The first needs the complete reward-to-go and uses the value at the current state for centering. The second uses the next state's estimated value and can update after one transition. A poor next-state estimate can bias its actor signal.
-->

---

<!-- _class: transition-chapitre -->
<!-- _paginate: false -->
<!-- _header: "" -->
<!-- _footer: "" -->

![bg cover Chapter 12 — Experimental review and assessment](images/rl/transitions/12.webp)

---

<!-- _class: full-width -->
<!-- header: "[12] — Experimental review and assessment" -->

Day 3

# 12. Experimental review and assessment

---

<!-- _class: full-width  -->

## Which learner would you choose?

Give Q-learning and DQN 3,000 interactions per training run.

Freeze six policies per method. Compare with the fixed rule and nominal planner on 200 shared scenarios.

Increase slip from 0.20 to 0.35. Recompute the optimal reference for each condition.

---

<!-- _class: full-width  -->

## Read the reference experiment

Nominal mean exact values · rule 0.680, Q-learning 0.756, DQN 0.762.

Higher slip · rule 0.548, Q-learning 0.671, DQN 0.683.

> Inspect seed 701 at square 1. Why can a decision off the usual route still matter?

---

<!-- _class: full-width  -->

## Application · Which map is better?

One survey policy lowers the average age of readings while the oldest zone goes unmeasured for longer.

Compare with fixed sectors on ordinary days and days with unreliable measurements.

> What requirement on the oldest reading would change your recommendation?

---

<!-- _class: full-width  -->

## Team review

Present a reproducible notebook, comparison table and one annotated failure.

Explain a controlled experiment and defend your recommendation in one page.

> What did the agent learn, from which experience, with which update? What evidence would change your choice?

---

<!-- _class: full-width -->
<!-- header: "[A–H] — Optional mathematical appendix" -->

Optional study

# A–H. Optional mathematical appendix

---

<!-- _class: full-width  -->

## A · The probability of an episode

Multiply the start probability by the policy and environment probabilities at each step.

Under uniform play, waiting, gambling and winning has probability $0.5(0.5)(0.4)=0.10$.

Averaging complete returns and nesting conditional averages both give 2.125.

---

<!-- _class: full-width diagram  -->

## B · A stopping certificate

For a finite discounted MDP, averaging and maximizing preserve a uniform error bound. Discounting shrinks it by $\gamma<1$.

$$
\|v-V^\star\|_\infty\leq\|v-T_\star v\|_\infty+\gamma\|v-V^\star\|_\infty
$$

Divide the residual by $1-\gamma$ to bound value error by $e$. A backup gap exceeding $2\gamma e$ certifies the best action.

![B · A stopping certificate](images/rl/schemas/rl--095--b-a-stopping-certificate.svg)

---

<!-- _class: full-width diagram  -->

## C · Combine TD errors

With a frozen estimate and zero terminal value, intermediate predictions cancel.

$$
G_t^\lambda-v(S_t)=\sum_{j=0}^{T-t-1}(\gamma\lambda)^j\delta_{t+j}
$$

At zero use one step. At one recover the complete return minus the current estimate.

![C · Combine TD errors](images/rl/schemas/rl--096--c-combine-td-errors.svg)

---

<!-- _class: full-width  -->

## D · Reweight a trajectory

Under common dynamics and start law, environment factors cancel.

$$
W=\prod_t\frac{\pi(A_t\mid S_t)}{b(A_t\mid S_t)},\qquad \mathbb E_b[WG_0]=J(\pi)
$$

Behavior must cover target trajectories. In the game, uniform play supplies the optimal episode with probability 0.25 and weight 4.

---

<!-- _class: full-width  -->

## D · Tabular convergence

Assume a finite stationary discounted task, bounded rewards, correct sampling and infinite visits to each available pair.

$$
\sum_n\alpha_n=\infty,\qquad\sum_n\alpha_n^2<\infty
$$

Count $n$ per pair. A rate of $1/n$ satisfies both conditions. The lab's constant rate fails the second.

---

<!-- _class: full-width diagram  -->

## E · Preserve reward rankings

Add $F_t=\gamma\Phi(S_{t+1})-\Phi(S_t)$ to each reward.

$$
\sum_{t=0}^{T-1}\gamma^t F_t=-\Phi(S_0)+\gamma^T\Phi(S_T)
$$

With zero terminal potentials, every complete path from the same start receives the same shift.

![E · Preserve reward rankings](images/rl/schemas/rl--099--e-preserve-reward-rankings.svg)

---

<!-- _class: full-width  -->

## F · A shared weight can amplify error

Use $v(1)=w$, $v(2)=2w$. Repeatedly sample only the transition from 1 to 2 with zero reward.

$$
w'=w+\alpha(0.9(2w)-w)=(1+0.8\alpha)w
$$

For positive step size a nonzero weight grows. Updating one prediction also moves its bootstrap target.

---

<!-- _class: full-width  -->

## G · Why a fixed baseline cancels

For differentiable positive action probabilities, the expected score at a state is zero.

$$
\sum_a\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)=\nabla_\theta\sum_a\pi_\theta(a\mid s)=0
$$

A baseline fixed given the state factors out. Earlier rewards also cancel when conditioning on the history before the action.

---

<!-- _class: full-width diagram  -->

## H · Critic bias can reverse the update

Write $e=v-V^\pi$. The conditional TD error differs from advantage by $\gamma\mathbb E[e(S')\mid s,a]-e(s)$.

Current-state error cancels in the mean actor signal. Next-state error can depend on the action.

Underestimate Fork by 0.5. The Start signal becomes $0.0625-0.9(0.5)(0.5)(0.5)=-0.05$.

![H · Critic bias can reverse the update](images/rl/schemas/rl--102--h-critic-bias-can-reverse-the-update.svg)

---

<!-- _class: full-width  -->

## Further reading

Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, second edition.

Chapters 2–7 · bandits, MDPs, planning and tabular learning.

Chapters 9–13 · approximation, eligibility traces and policy gradients.

[Section-by-section reading map and original papers](https://github.com/CLMNTGQ/Reinforcment-learning/blob/main/reinforcement-learning-course.md#reading-map)
