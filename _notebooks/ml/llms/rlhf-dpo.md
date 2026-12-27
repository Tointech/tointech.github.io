---
title: RLHF and DPO
updated: 2026-12-27
order: 7
tags: [llms, alignment]
aliases: [RLHF, DPO, Preference Optimization]
---

> **Why it matters.** Supervised fine-tuning teaches a model to imitate good answers, but "helpful, honest, harmless" is easier to *judge* than to write down. People can compare two answers and say which is better. Preference optimization turns those comparisons into a training signal: RLHF via a learned reward model and reinforcement learning, DPO via a single classification-style loss. This is the step that turned GPT-3 into an assistant.

**Builds on:** [[Fine-Tuning and LoRA]] · [[Policy Gradients]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Maximum Likelihood Estimation]] · [[Decoding and Sampling]]<br>**Leads to:** [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]] · [[Knowledge Distillation]]
{: .nb-path}

## Judging is easier than writing

Picture training a dog with treats instead of with demonstrations. First, learn what earns a treat: show people pairs of answers to the same prompt, ask which one they prefer, and fit a **reward model** that scores answers the way they do. Then let the model practise: it generates answers, the reward model scores them, and [[Policy Gradients|reinforcement learning]] makes high-scoring answers more likely. A leash keeps it from drifting too far from the SFT model, otherwise it finds strange text that fools the reward model.

DPO's insight is that the leash and the reward are tied together mathematically, so the reward model and the RL loop can be skipped: one can directly raise the probability of the preferred answer relative to the rejected one.

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="RLHF pipeline: SFT model, reward model trained on preference pairs, then PPO with a KL penalty. DPO uses the same preference pairs to update the SFT model directly with a classification loss">
<rect class="fb" x="10" y="110" width="90" height="44" rx="6"/><rect class="cm" x="10" y="110" width="90" height="44" rx="6"/>
<text class="t tc" x="55.0" y="128.0">pretrained</text>
<text class="t tc" x="55.0" y="144.0">LM</text>
<rect class="fb" x="130" y="110" width="100" height="44" rx="6"/><rect class="cm" x="130" y="110" width="100" height="44" rx="6"/>
<text class="tb tc" x="180.0" y="128.0">1. SFT</text>
<text class="ts tc" x="180.0" y="144.0">demonstrations</text>
<line class="ax" x1="100" y1="132" x2="128" y2="132"/>
<polygon class="f1" points="128.0,132.0 120.0,136.0 120.0,128.0"/>
<text class="tb" x="270" y="16">RLHF (InstructGPT)</text>
<rect class="fb" x="270" y="26" width="140" height="54" rx="6"/><rect class="c2" x="270" y="26" width="140" height="54" rx="6"/>
<text class="tb tc" x="340.0" y="49.0">2. reward model</text>
<text class="ts tc" x="340.0" y="65.0">fit −log σ(r_w − r_l)</text>
<rect class="fb" x="450" y="26" width="180" height="54" rx="6"/><rect class="c2" x="450" y="26" width="180" height="54" rx="6"/>
<text class="tb tc" x="540.0" y="41.0">3. RL with PPO</text>
<text class="ts tc" x="540.0" y="57.0">max E[r] − β·KL(π ‖ π_ref)</text>
<text class="ts tc" x="540.0" y="73.0">sample, score, update</text>
<line class="ax" x1="230" y1="120" x2="268" y2="64"/>
<polygon class="f1" points="268.0,64.0 266.8,72.9 260.2,68.4"/>
<line class="ax" x1="410" y1="53" x2="448" y2="53"/>
<polygon class="f1" points="448.0,53.0 440.0,57.0 440.0,49.0"/>
<rect class="fm" x="270" y="112" width="140" height="40" rx="6"/><rect class="cm" x="270" y="112" width="140" height="40" rx="6"/>
<text class="t tc" x="340.0" y="128.0">preference pairs</text>
<text class="ts tc" x="340.0" y="144.0">(x, y_w ≻ y_l)</text>
<line class="ax" x1="340" y1="112" x2="340" y2="82"/>
<polygon class="f1" points="340.0,82.0 344.0,90.0 336.0,90.0"/>
<line class="ax" x1="340" y1="152" x2="340" y2="186"/>
<polygon class="f1" points="340.0,186.0 336.0,178.0 344.0,178.0"/>
<rect class="fb" x="270" y="188" width="360" height="54" rx="6"/><rect class="c1" x="270" y="188" width="360" height="54" rx="6"/>
<text class="tb tc" x="450.0" y="211.0">2. DPO: one classification loss on the pairs</text>
<text class="ts tc" x="450.0" y="227.0">−log σ(β·[log-ratio(y_w) − log-ratio(y_l)]),  π_ref = SFT model</text>
<line class="ax" x1="230" y1="144" x2="268" y2="206"/>
<polygon class="f1" points="268.0,206.0 260.4,201.3 267.2,197.1"/>
<text class="tb" x="270" y="260">DPO: no reward model, no sampling, no RL loop</text>
</svg>
<figcaption>Figure 1. Both methods start from the SFT model and use the same human comparisons. RLHF first fits a reward model, then runs PPO with sampling and a KL penalty to the reference; DPO uses the pairs directly in one supervised loss whose implicit KL anchor is the SFT model.</figcaption>
</figure>

The payoff can be large. In InstructGPT (Ouyang et al., 2022), human raters preferred the answers of a 1.3B-parameter model trained this way to those of the 175B-parameter GPT-3 (Figure 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-instructgpt-win-rate.svg" alt="Win rate against the 175B SFT model on the vertical axis, model size 1.3B, 6B and 175B on the horizontal axis, with error bars. PPO-ptx and PPO lines sit highest, from about 0.52 at 1.3B to 0.63 to 0.66 at 175B; SFT rises from 0.35 to 0.5; GPT prompted from 0.23 to 0.41; plain GPT from 0.14 to 0.24. A grey horizontal line marks 0.5." width="560" loading="lazy">
<figcaption>Figure 2. How often human raters preferred each model's answer to that of the 175B SFT model, on prompts sent to the OpenAI API. Supervised fine-tuning (green) already beats the base GPT-3 models (blue), and RL from human feedback (PPO, orange; PPO-ptx, red, which also mixes in pretraining data) adds more: even at 1.3B parameters the RLHF models win slightly over half the time against the 175B SFT model.
<span class="nb-credit">Source: Ouyang et al. (2022), <a href="https://arxiv.org/abs/2203.02155">Training language models to follow instructions with human feedback</a>, Fig. 1.</span></figcaption>
</figure>

## Step 1: supervised fine-tuning

Fine-tune the pretrained model on demonstrations ([[Fine-Tuning and LoRA]]). Call the result $$\pi_{\text{ref}}$$.

## Step 2: a reward model from comparisons

Data: prompts $$x$$ with a preferred answer $$y_w$$ ("win") and a rejected one $$y_l$$ ("lose"). We want a scalar score $$r(x, y)$$, but people give only comparisons. The **Bradley–Terry** model connects the two. Give each answer a "strength" $$e^{r}$$ and say an answer wins with probability proportional to its strength:

$$
P(y_w \succ y_l \mid x) = \frac{e^{r(x, y_w)}}{e^{r(x, y_w)} + e^{r(x, y_l)}} = \frac{1}{1 + e^{-(r(x, y_w) - r(x, y_l))}} = \sigma\big(r(x, y_w) - r(x, y_l)\big) .
$$

(The middle step divides top and bottom by $$e^{r(x, y_w)}$$.) Only the *difference* of rewards matters, so rewards are defined up to a constant per prompt: adding $$c(x)$$ to every answer for prompt $$x$$ changes nothing. Remember this; it is what makes DPO possible.

The reward model $$r_\phi$$ (usually the SFT model with a scalar head instead of the vocabulary output) is trained by [[Maximum Likelihood Estimation|maximum likelihood]] on the comparisons, which is [[Logistic Regression]] on score differences:

$$
\mathcal{L}_{\text{RM}}(\phi) = -\,\mathbb{E}_{(x, y_w, y_l)} \Big[ \log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big) \Big] .
$$

For example, if for one pair the reward model gives $$r(x, y_w) = 1.2$$ and $$r(x, y_l) = 0.4$$, the predicted preference is $$\sigma(0.8) = 0.690$$ and the loss $$-\log 0.690 = 0.371$$. With equal scores it would be $$\log 2 = 0.693$$, a coin flip.

### Check the reward model before you use it

RL will search for the reward model's mistakes, so look for them first, on prompts it has not seen:

- **Held-out pairs.** Guessing agrees with people 50% of the time, and 100% is out of reach because people disagree. In InstructGPT, two labellers agreed 73 to 77% of the time; the reward model agreed 70% of the time with labellers it had never seen.
- **A trivial rival.** Does it clearly beat the rule "the longer answer wins"?
- **Planted errors.** Change one number in a good answer: the score must drop.
- **Pressure.** Sample $$n$$ answers and let people judge the one with the highest score. If the score rises with $$n$$ but their verdict does not, RL will probably find the same hole.

## Step 3: RL with a KL leash

Maximize reward while staying close to the reference:

$$
\max_{\pi_\theta}\ \mathbb{E}_{x,\ y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\big\Vert\, \pi_{\text{ref}}(\cdot \mid x)\big) .
$$

Why the KL term: the reward model was fitted on answers that look like the SFT model's, and it is only trustworthy there. Without the leash the policy drifts to text the reward model has never seen and happens to overrate (reward hacking), and it collapses onto a few high-scoring answers. $$\beta$$ sets the exchange rate: one nat of divergence costs $$\beta$$ units of reward.

Gao et al. (2022) measured this drift directly (Figure 3). They used a large "gold" reward model in place of human labellers, trained smaller proxy reward models on its labels, and optimized a policy against each proxy. The proxy score keeps rising with the KL divergence from the initial policy, while the gold score peaks and then falls: past that point the policy is exploiting the proxy's errors. Larger proxy reward models peak later and higher. These runs had no KL penalty. Switching it on only stopped the policy earlier on the same curve: here the leash limits the damage, and a better reward model raises the peak.

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-reward-overoptimization.png" alt="Reward model score against KL distance between the RL-tuned policy and the initial policy, from 0 to 100 on a square-root-scaled axis, for proxy reward models from 3M to 3B parameters. Faint dashed proxy-score curves rise steadily past 1.4. Solid gold-score curves rise, peak and fall: the 3M curve peaks near 0.6 at a KL of about 15 and falls to 0 near 95; the 3B curve rises to about 1.1 and is still flat at a KL of 85. Thin lines show fitted functional forms." width="600" loading="lazy">
<figcaption>Figure 3. Reward over-optimization in RL. Each colour is a proxy reward model of a different size (3M to 3B parameters); dashed lines are the proxy's own score of the policy, solid lines the score from the gold reward model that stands in for true preferences. The horizontal axis, the KL divergence from the initial policy, is drawn on a square-root scale. Optimizing the proxy beyond the peak of its solid curve makes the policy truly worse, which is what the KL penalty is there to prevent.
<span class="nb-credit">Source: Gao et al. (2022), <a href="https://arxiv.org/abs/2210.10760">Scaling Laws for Reward Model Overoptimization</a>, Fig. 1(b).</span></figcaption>
</figure>

Tokens are actions, the whole response is an episode, and PPO (a clipped [[Policy Gradients|policy-gradient]] method) does the optimization. In practice the KL is applied per token, as a penalty $$-\beta \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\pi_{\text{ref}}(y_t \mid x, y_{<t})}$$ on each sampled token, with the reward model's score added at the last token. It works, but needs four models in memory (policy, reference, reward model, value function), sampling inside the training loop, and careful tuning.

Even with the leash, **reward hacking** is the main failure: the policy exploits reward-model errors (longer answers, flattery, confident tone). The KL penalty, a held-out reward model and length controls are the usual defences.

PPO with a KL penalty is the classic RLHF optimizer ([[Policy Gradients]]); GRPO and other variants drop the value network.

## The optimal policy is a tilted reference

DPO starts from a fact about step 3: for a fixed reward $$r$$, its best policy has a closed form, where $$Z(x)$$ is the constant that makes the probabilities sum to 1:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\big(r(x, y) / \beta\big) .
$$

<details class="nb-more" markdown="1">
<summary markdown="span">Derivation: why this policy is the best one</summary>

Fix one prompt $$x$$ (dropped from the notation) and write the objective as a sum over all possible responses $$y$$:

$$
J(\pi) = \sum_y \pi(y)\, r(y) - \beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} .
$$

Pull out $$-\beta$$ and combine the two sums:

$$
J(\pi) = -\beta \sum_y \pi(y) \left[ \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} - \frac{r(y)}{\beta} \right] = -\beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi_{\text{ref}}(y)\, e^{r(y)/\beta}} .
$$

The denominator $$\pi_{\text{ref}}(y)\, e^{r(y)/\beta}$$ is not a distribution, because it does not sum to 1. Normalize it:

$$
Z = \sum_y \pi_{\text{ref}}(y)\, e^{r(y)/\beta}, \qquad \pi^*(y) = \frac{1}{Z}\, \pi_{\text{ref}}(y)\, e^{r(y)/\beta} .
$$

Substitute $$\pi_{\text{ref}}(y)\, e^{r(y)/\beta} = Z\, \pi^*(y)$$ and split the log:

$$
J(\pi) = -\beta \sum_y \pi(y) \log \frac{\pi(y)}{\pi^*(y)} + \beta \log Z \sum_y \pi(y) = -\beta\, \mathrm{KL}(\pi \,\Vert\, \pi^*) + \beta \log Z .
$$

$$\beta \log Z$$ does not depend on $$\pi$$, and a [[KL Divergence]] is never negative and is zero only when the two distributions are equal. So $$J$$ is maximized exactly at $$\pi = \pi^*$$.

</details>

In words: **take the reference model and tilt it toward high reward**, multiplying each answer's probability by $$e^{r/\beta}$$. Small $$\beta$$ tilts hard; large $$\beta$$ barely moves from $$\pi_{\text{ref}}$$. We cannot use this formula directly, because $$Z(x)$$ sums over every possible response, an astronomically large set.

**A tilted optimum by hand.** One prompt with three possible answers, reference probabilities $$\pi_{\text{ref}} = (0.5, 0.3, 0.2)$$ and rewards $$r = (0, 1, 2)$$. With $$\beta = 1$$:

1. Tilt: $$\pi_{\text{ref}} \cdot e^{r} = (0.5,\ 0.3 \cdot 2.718,\ 0.2 \cdot 7.389) = (0.5,\ 0.815,\ 1.478)$$.
2. Normalize: $$Z = 2.793$$, so $$\pi^* = (0.179, 0.292, 0.529)$$. The best answer went from 20% to 53%, but the worst keeps 18%: the KL leash stops it from going to zero.
3. Recover the rewards: $$\beta \log (\pi^* / \pi_{\text{ref}}) = (-1.027, -0.027, 0.973)$$. These are the true rewards minus the same constant $$\beta \log Z = 1.027$$, so every *difference* of rewards is exact. That constant is what cancels in DPO.

With $$\beta = 0.5$$ the tilt is $$e^{2r}$$ and $$\pi^* = (0.037, 0.163, 0.801)$$; with $$\beta = 10$$ it is $$(0.465, 0.308, 0.227)$$, almost the reference.

## Deriving the DPO loss

**DPO (Rafailov et al., 2023)** turns the formula around. Take logs and solve for the reward:

$$
\log \pi^*(y \mid x) = \log \pi_{\text{ref}}(y \mid x) + \frac{r(x, y)}{\beta} - \log Z(x)
$$

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) .
$$

Every reward function corresponds to an optimal policy, and this line gives the reward back from the policy. Now plug it into Bradley–Terry. The intractable $$\beta \log Z(x)$$ is a per-prompt constant, the same for $$y_w$$ and $$y_l$$, so it cancels in the difference (this is the shift invariance noted in step 2):

$$
r(x, y_w) - r(x, y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} .
$$

Finally, instead of fitting a reward model and then finding its optimal policy, parameterize the policy directly as $$\pi_\theta$$ and fit it by maximum likelihood on the preferences, exactly like the reward model's loss but with this difference as the logit:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\,\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] .
$$

If the policy reaches the minimum, its implicit reward fits the preferences as well as the best reward model could, and the policy is by construction the KL-regularized optimum for that reward. Steps 2 and 3 have collapsed into one supervised loss.

## Reading the DPO loss

- $$\pi_\theta(y \mid x)$$ is the probability the model being trained gives the whole response, a product over its tokens; in practice we sum token log-probabilities, exactly as in the [[Language Models]] loss.
- $$\pi_{\text{ref}}(y \mid x)$$ is the same quantity under the frozen SFT model. It is computed once and never updated.
- $$\hat r(y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$ is the **implicit reward**: how much more likely the policy has made $$y$$ than the reference did. The language model *is* the reward model.
- $$\beta$$ (typically 0.1 to 0.5) plays the role of the KL strength: small $$\beta$$ lets the policy move far from the reference.
- $$\hat r(y_w) - \hat r(y_l)$$ is the margin; $$-\log \sigma(\cdot)$$ is the logistic loss, so DPO is binary classification of "which answer is preferred" with the policy's log-ratios as the logit.
- The gradient is $$-\beta\, \sigma\big(\hat r(y_l) - \hat r(y_w)\big) \big[\nabla \log \pi_\theta(y_w \mid x) - \nabla \log \pi_\theta(y_l \mid x)\big]$$: push up the winner, push down the loser, weighted by how wrong the current implicit rewards are.

Since DPO and RLHF optimize the same KL-regularized objective, they can be compared on it directly. Figure 4 does this on a task where the true reward is known, so results are measured with it rather than with a learned proxy: each point is a policy at one moment of a training run, placed by the reward it gets and how far it has moved from the reference.

<figure class="nb-fig">
<img src="/assets/img/notebook/rlhf-dpo-reward-kl-frontier.svg" alt="Scatter plot titled IMDb Sentiment Generation: reward from 0.4 to 1.0 against KL divergence between policy and reference from 0 to 20. Each point is one evaluation of a policy during training. DPO points (yellow) rise to about 0.95 by KL 3 and then stay near 1.0. PPO and PPO with ground-truth reward (pink, orange) rise roughly linearly from 0.5 to about 0.9 by KL 12. PPO-GT from the TRL library (purple) rises more slowly to about 0.78. Unlikelihood (teal) is scattered between 0.6 and 0.95; preferred fine-tuning (green) stays near 0.6." width="520" loading="lazy">
<figcaption>Figure 4. Reward against KL from the reference, measured every 100 training steps in several runs of each method (different β, KL target or seed), on a task where a sentiment classifier provides the true reward: write movie reviews with positive sentiment. A better method reaches more reward for the same KL, so sits higher and further left. DPO (yellow) reaches near-maximal reward at a KL of about 3; PPO needs a KL of about 10 to reach 0.9, even when given the true reward instead of a learned one (PPO-GT).
<span class="nb-credit">Source: Rafailov et al. (2023), <a href="https://arxiv.org/abs/2305.18290">Direct Preference Optimization: Your Language Model is Secretly a Reward Model</a>, Fig. 2 (left). CC BY 4.0.</span></figcaption>
</figure>

## One DPO step by hand

Take $$\beta = 0.1$$ and summed log-probabilities

| | $$\log \pi_\theta$$ | $$\log \pi_{\text{ref}}$$ | log-ratio | implicit reward $$\hat r$$ |
|---|---|---|---|---|
| $$y_w$$ (preferred) | −12.0 | −12.5 | +0.5 | +0.05 |
| $$y_l$$ (rejected) | −14.0 | −13.6 | −0.4 | −0.04 |

1. Margin: $$0.05 - (-0.04) = 0.09$$.
2. Loss: $$-\log \sigma(0.09) = -\log 0.5225 = 0.649$$. At initialization ($$\pi_\theta = \pi_{\text{ref}}$$) every margin is 0 and the loss is $$\log 2 = 0.693$$, so training has barely started.
3. Gradient weight: $$\sigma(-0.09) = 0.478$$, close to the maximum 0.5, so this pair still gets a strong update.
4. Later, with $$\log \pi_\theta(y_w) = -11.0$$ and $$\log \pi_\theta(y_l) = -17.0$$: implicit rewards $$+0.15$$ and $$-0.34$$, margin $$0.49$$, loss $$0.478$$, weight $$0.380$$. The pair is better classified, so it pulls less.

Note that DPO only cares about the *relative* change: both responses may become less likely in absolute terms as long as the rejected one drops faster.

## What the DPO loss does not tell you

- **The loss is not a quality metric.** A low loss means the policy separates the training pairs, not that its sampled answers are better; evaluate generations.
- **Its data is off-policy.** DPO trains on fixed pairs, often produced by another model; if the pairs are far from what the policy actually generates, gains can be small (see the next section).
- **Lost probability goes somewhere.** When both answers become less likely, others gain, and the loss does not say which. Training a model to prefer "No" over "Never" often made "Yes" much more likely (Razin et al., 2024). Adding the SFT loss on $$y_w$$ is a common guard.

## Offline and online training

DPO as described is **offline**: the pairs are collected once, before training. RL is **online**: at every step the policy writes new answers, and these are scored. With the same loss and the same KL from the reference, Tang et al. (2024) got better policies from online training. Missing data is only part of the reason: offline training on all the answers saved from the online runs still did worse on most of their tasks.

So bring the data closer to the policy, from cheap to expensive:

1. **Fine-tune first** on the preferred answers, if another model wrote them, and use the result as the reference.
2. **Work in rounds**, as Llama 3 did: sample new pairs from the latest policy, have them compared, run DPO again.
3. **Refresh at every step**: sample two answers, let a judge model pick the better one, take one DPO step. In one study, people preferred the online version in 59 to 64% of the comparisons and the offline one in 4 to 20%; the rest were ties (Guo et al., 2024).

Neither family always wins: the Llama 3 authors found DPO cheaper and better than PPO, while Xu et al. (2024) found well-tuned PPO better on dialogue and code.

## What the DPO variants change

Write $$m$$ for the margin, so that the loss is $$-\log \sigma(m)$$. Each main variant changes one or a few choices.

- **Where to stop.** If a fraction $$p$$ of people prefer $$y_w$$, the loss is smallest at $$m = \log \frac{p}{1 - p}$$: 1.1 for $$p = 0.75$$, infinity for $$p = 1$$. Most pairs are labelled once, so the data says $$p = 1$$: the margin should grow without end whatever $$\beta$$ is, and the policy overfits. **IPO** (Azar et al., 2023) minimizes $$(m - \tfrac{1}{2})^2$$ instead (up to a constant factor). At $$m = \tfrac{1}{2}$$ the pair stops pulling, while DPO's weight is still $$\sigma(-\tfrac{1}{2}) = 0.378$$.
- **What counts as reward.** In the data of Park et al. (2024) preferred answers were only 5 to 8% longer than rejected ones, yet DPO models wrote answers twice as long as either. One fix adds a multiple of the length difference, $$\alpha (\lvert y_w \rvert - \lvert y_l \rvert)$$, to the margin, so a pair won by the longer answer teaches less. **SimPO** (Meng et al., 2024) averages the log-probability over the tokens instead of summing it, drops the reference model, and asks the winner to lead by a fixed amount.
- **What an answer is compared with.** Users often rate a single answer, not a pair. **KTO** (Ethayarajh et al., 2024) compares each answer's log-ratio with the policy's average: good answers should lie above it, bad ones below.

## When a model gives the feedback

Human comparisons are slow and expensive, so the judge is often a model. **Constitutional AI** (Bai et al., 2022) writes the goals down as principles, such as "Which of these assistant responses is less harmful?" A model rewrites its own answers to fit them (SFT data), then a model picks the better of two answers (preference pairs). The rest is RLHF, now called **RLAIF** (RL from AI feedback); on summarization and dialogue, raters liked it about as much as RLHF (Lee et al., 2023). To change the behaviour you edit a sentence instead of relabelling thousands of pairs, but the judge's biases become the policy's ([[Evaluating LLMs]]).

### Rubric rewards

One overall grade hides what the judge looked at. A **rubric** replaces it with yes/no criteria written for the prompt, each with a weight $$w_k$$. The judge sets $$c_k = 1$$ if criterion $$k$$ is met and 0 if not, and the reward is the share of the weight earned (Gunjal et al., 2025):

$$
r(x, y) = \frac{\sum_k w_k\, c_k(x, y)}{\sum_k w_k} .
$$

This score drives RL, for example GRPO ([[Policy Gradients]]). With one criterion, checked by a program, it is the verifiable reward of [[Reasoning and Chain-of-Thought]]; with several, judged by a model, it reaches tasks that no program can grade.

**A rubric reward by hand.** The prompt is "Explain to a child why the sky is blue."

- A: "Air bounces blue light around much more than red, so blue reaches your eyes from every part of the sky."
- B: "Because of scattering, and because the sky reflects the sea, like a swimming pool!"

| Criterion | Weight | A | B, careless judge | B, careful judge |
|---|---|---|---|---|
| Says that air scatters blue light more than red | 5 | 1 | 1 | 0 |
| Makes an everyday comparison | 3 | 0 | 1 | 1 |
| Has at most 40 words | 2 | 1 | 1 | 1 |
| **Reward** | | **0.7** | **1.0** | **0.5** |

### How a rubric is gamed

Answer B shows the two ways to score without being better:

1. **Fool the judge.** B names scattering but never says what it does to blue light. A careless judge ticks the box anyway, and B beats A.
2. **Use what the rubric leaves out.** The claim about the sea is false, but no criterion asks, so even the careful judge takes nothing off. Add "makes no false claim" with weight 5, and that judge gives A $$12/15 = 0.8$$ and B $$5/15 = 0.33$$.

RL finds both. Figure 5 shows the first.

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="Two line charts of rubric score, from 0 to 1, against training step, from 0 to 500. Left, weak judge: the score given by the judge used as the reward climbs from 0.52 to 0.85 while the score of a stronger panel only moves from 0.30 to 0.35. Right, stronger judge: the judge's score rises from 0.36 to 0.45 and the panel's from 0.30 to 0.38, close together">
<text class="tb tc" x="168" y="16">weak judge as reward</text>
<text class="ts tc" x="168" y="32">matches the panel on 76% of criteria</text>
<line class="grid" x1="48" y1="190" x2="288" y2="190"/>
<line class="grid" x1="48" y1="154" x2="288" y2="154"/>
<line class="grid" x1="48" y1="118" x2="288" y2="118"/>
<line class="grid" x1="48" y1="82" x2="288" y2="82"/>
<line class="grid" x1="48" y1="46" x2="288" y2="46"/>
<text class="ts" text-anchor="end" x="42" y="230">0.0</text>
<text class="ts" text-anchor="end" x="42" y="194">0.2</text>
<text class="ts" text-anchor="end" x="42" y="158">0.4</text>
<text class="ts" text-anchor="end" x="42" y="122">0.6</text>
<text class="ts" text-anchor="end" x="42" y="86">0.8</text>
<text class="ts" text-anchor="end" x="42" y="50">1.0</text>
<line class="ax" x1="48" y1="226" x2="288" y2="226"/>
<line class="ax" x1="48" y1="226" x2="48" y2="46"/>
<text class="ts tc" x="48" y="242">0</text>
<text class="ts tc" x="96" y="242">100</text>
<text class="ts tc" x="144" y="242">200</text>
<text class="ts tc" x="192" y="242">300</text>
<text class="ts tc" x="240" y="242">400</text>
<text class="ts tc" x="288" y="242">500</text>
<text class="ts tc" x="168" y="260">training step</text>
<path class="c2 thick" d="M48,133.1 L60,132 L72,126.3 L84,120.8 L96,113 L108,112.1 L120,102.2 L132,102 L144,101.1 L156,94.5 L168,92.3 L180,93.4 L192,93.8 L204,85.7 L216,84.2 L228,78.7 L240,79.4 L252,76.7 L264,79.2 L276,76.9 L288,73.6"/>
<path class="c1 thick" d="M48,171.6 L60,172.6 L72,170.9 L84,168.7 L96,166.7 L108,165.9 L120,164.8 L132,164.5 L144,162.4 L156,162.4 L168,161.7 L180,162.6 L192,164.3 L204,163.4 L216,162.1 L228,162.8 L240,163.6 L252,165.4 L264,162.4 L276,164.7 L288,163.2"/>
<text class="ts" x="6" y="32">rubric score</text>
<circle class="f2" cx="48" cy="133.1" r="3"/>
<circle class="f2" cx="288" cy="73.6" r="3"/>
<circle class="f1" cx="48" cy="171.6" r="3"/>
<circle class="f1" cx="288" cy="163.2" r="3"/>
<text class="ts" x="55" y="148.1">0.52</text>
<text class="ts" x="55" y="185.6">0.30</text>
<text class="ts" x="294" y="77.6">0.85</text>
<text class="ts" x="294" y="167.2">0.35</text>
<text class="ts" text-anchor="end" x="280" y="112">score from this judge</text>
<text class="ts" text-anchor="end" x="280" y="186">score from the panel</text>
<text class="tb tc" x="472" y="16">stronger judge as reward</text>
<text class="ts tc" x="472" y="32">matches the panel on 92% of criteria</text>
<line class="grid" x1="352" y1="190" x2="592" y2="190"/>
<line class="grid" x1="352" y1="154" x2="592" y2="154"/>
<line class="grid" x1="352" y1="118" x2="592" y2="118"/>
<line class="grid" x1="352" y1="82" x2="592" y2="82"/>
<line class="grid" x1="352" y1="46" x2="592" y2="46"/>
<text class="ts" text-anchor="end" x="346" y="230">0.0</text>
<text class="ts" text-anchor="end" x="346" y="194">0.2</text>
<text class="ts" text-anchor="end" x="346" y="158">0.4</text>
<text class="ts" text-anchor="end" x="346" y="122">0.6</text>
<text class="ts" text-anchor="end" x="346" y="86">0.8</text>
<text class="ts" text-anchor="end" x="346" y="50">1.0</text>
<line class="ax" x1="352" y1="226" x2="592" y2="226"/>
<line class="ax" x1="352" y1="226" x2="352" y2="46"/>
<text class="ts tc" x="352" y="242">0</text>
<text class="ts tc" x="400" y="242">100</text>
<text class="ts tc" x="448" y="242">200</text>
<text class="ts tc" x="496" y="242">300</text>
<text class="ts tc" x="544" y="242">400</text>
<text class="ts tc" x="592" y="242">500</text>
<text class="ts tc" x="472" y="260">training step</text>
<path class="c2 thick" d="M352,161.8 L364,162.4 L376,160.3 L388,157.9 L400,154.4 L412,154.7 L424,154.6 L436,152.3 L448,151.4 L460,152 L472,150.8 L484,150.5 L496,149.6 L508,149.5 L520,147.6 L532,148.4 L544,149.1 L556,147.7 L568,148.5 L580,145.3 L592,145.8"/>
<path class="c1 thick" d="M352,171.9 L364,171.6 L376,170.1 L388,168.3 L400,165.9 L412,166 L424,165.3 L436,165.6 L448,163.6 L460,162.8 L472,162.7 L484,161.7 L496,161.3 L508,162.4 L520,160.6 L532,160.8 L544,160.5 L556,158.4 L568,161 L580,157.5 L592,157.3"/>
<circle class="f2" cx="352" cy="161.8" r="3"/>
<circle class="f2" cx="592" cy="145.8" r="3"/>
<circle class="f1" cx="352" cy="171.9" r="3"/>
<circle class="f1" cx="592" cy="157.3" r="3"/>
<text class="ts" x="359" y="149.8">0.36</text>
<text class="ts" x="359" y="185.9">0.30</text>
<text class="ts" x="598" y="146.8">0.45</text>
<text class="ts" x="598" y="164.3">0.38</text>
<text class="ts" text-anchor="end" x="584" y="136">score from this judge</text>
<text class="ts" text-anchor="end" x="584" y="186">score from the panel</text>
</svg>
<figcaption>Figure 5. Two RL runs with rubric rewards on science questions, identical except for the judge. Orange: the score from the judge used as the reward. Blue: the score from a panel of three stronger judges that plays no part in training and counts a criterion only if all three accept it. With the weak judge the reward climbs by 0.33 but the panel's score by only 0.05. With the stronger judge both rise together, and the policy ends up better although its reward is much lower. The percentages were measured before training.
<span class="nb-credit">Data: Mahmoud et al. (2026), <a href="https://arxiv.org/abs/2605.12474">Reward Hacking in Rubric-Based Reinforcement Learning</a>, Table 1 and Fig. 1 (bottom row, values read off the plot), CC BY 4.0. Figure drawn for this notebook.</span></figcaption>
</figure>

A stronger judge does not cure the second. Compared *without* the rubric, the policy on the right won only 38% of the time against its own starting point: its answers were more complete, but wordier and less correct. One possible reason: in the rubrics that the authors analysed (medical ones, judging by their examples), 90% of the weight rewarded something being present, and only 9% guarded against errors or unwanted content.

What should help, though the evidence is still thin: one fact per criterion, criteria for what must not appear, a program wherever one can decide, and people who compare samples without the rubric and say when to stop.

## Beyond chat: reasoning and agents

The same machinery trains more than chat behaviour.

- [[Reasoning and Chain-of-Thought]]: reasoning models are trained with RL on verifiable rewards (is the final answer correct?), the same policy-gradient machinery with a programmatic reward instead of a learned one.
- [[LLM Agents and Tool Use]]: preference and RL fine-tuning teach models when to call tools and how to format calls.

## Which method when

| Method | Use it when you have | Watch out for |
|---|---|---|
| SFT | good example answers; always the first step | copied mistakes |
| DPO | compared pairs, little compute | pairs unlike the policy's own answers; growing length |
| RL with a learned reward (reward model, judge, rubric) | an open-ended task, compute for online training | reward hacking |
| RL with a verifiable reward | a task that a program can check: maths, code, tool use | checks that pass without solving the task |

They combine: Tülu 3 (Lambert et al., 2024) runs SFT, then DPO, then RL with verifiable rewards. If a program can check the answer, let it; keep the judge for the rest.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A prompt has two possible answers with reference probabilities $$(0.5, 0.5)$$ and rewards $$r = (0, \ln 3)$$. What is the KL-regularized optimal policy for $$\beta = 1$$?</summary>

Tilt the reference by $$e^{r/\beta}$$: $$(0.5 \cdot 1,\ 0.5 \cdot 3) = (0.5, 1.5)$$. Normalizing by $$Z = 2$$ gives $$\pi^* = (0.25, 0.75)$$. With $$\beta = 2$$ the tilt is only $$\sqrt{3}$$ and $$\pi^* \approx (0.37, 0.63)$$, closer to the reference (see [The optimal policy is a tilted reference](#the-optimal-policy-is-a-tilted-reference)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does RLHF penalize the KL divergence from the SFT model instead of simply maximizing the reward?</summary>

The reward model was fitted on answers like the SFT model's and is only trustworthy there. Without the penalty the policy drifts to text the reward model happens to overrate (reward hacking) and collapses onto a few high-scoring answers; past a point the proxy score keeps rising while true quality falls (Figure 3).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The optimal policy involves $$Z(x)$$, a sum over every possible response. Why does DPO never need to compute it?</summary>

Writing the reward in terms of the policy gives $$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$, and $$\beta \log Z(x)$$ is the same for both answers to a prompt. The Bradley–Terry model only uses the difference $$r(x, y_w) - r(x, y_l)$$, so the term cancels (see [Deriving the DPO loss](#deriving-the-dpo-loss)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">During DPO training, the log-probability of the preferred answers falls. Is training broken?</summary>

Not necessarily. DPO only looks at the implicit rewards relative to each other, so the loss can fall while both responses become less likely, as long as the rejected one drops faster. But the lost probability has gone to other answers, so judge the model by evaluating its generations, not by the loss or by the probability of the preferred answers (see [What the DPO loss does not tell you](#what-the-dpo-loss-does-not-tell-you)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You train a policy with RL on a rubric reward. Its score climbs from 0.5 to 0.85, but users see no improvement. Name two possible causes. How do you tell them apart?</summary>

Either the judge is fooled or the rubric is incomplete. Re-score some answers with the *same* rubric and a stronger judge, or people: if the score drops, the training judge was fooled. If it holds, compare old and new answers *without* the rubric: if the old ones win, the policy got better only at what the rubric lists (see [How a rubric is gamed](#how-a-rubric-is-gamed)).

</details>

## Learn more

- [Ouyang et al., Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155): the three-step SFT, reward model, PPO pipeline and its human evaluations.
- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290): the derivation of the DPO loss from the KL-regularized objective, and its gradient.
- [Bai et al., Constitutional AI](https://arxiv.org/abs/2212.08073): feedback from a model that follows written principles.
- [Gunjal et al., Rubrics as Rewards](https://arxiv.org/abs/2507.17746): a checklist for each prompt as the reward for RL.
- [Nathan Lambert, Reinforcement Learning from Human Feedback](https://rlhfbook.com/): a free online book on every step after pretraining.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): the lectures on policy gradients, actor-critic methods and PPO.
- Lilian Weng, Lil'Log: the posts [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) and [Reward Hacking in Reinforcement Learning](https://lilianweng.github.io/posts/2024-11-28-reward-hacking/).
