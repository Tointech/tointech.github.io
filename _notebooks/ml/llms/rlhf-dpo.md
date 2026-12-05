---
title: RLHF and DPO
status: leaf
updated: 2026-12-05
order: 6
tags: [llms, alignment]
aliases: [RLHF, DPO, Preference Optimization]
---
> **Why it matters.** Supervised fine-tuning teaches a model to imitate good answers, but "helpful, honest, harmless" is easier to *judge* than to write down. People can compare two answers and say which is better. Preference optimization turns those comparisons into a training signal: RLHF via a learned reward model and reinforcement learning, DPO via a single classification-style loss. This is the step that turned GPT-3 into an assistant.

**Builds on:** [[Fine-Tuning and LoRA]] · [[Policy Gradients]] · [[Logistic Regression]] · [[Cross-Entropy and KL Divergence]] · [[Maximum Likelihood Estimation]] · [[Decoding and Sampling]]<br>**Leads to:** [[Reasoning and Chain-of-Thought]] · [[LLM Agents and Tool Use]]
{: .nb-path}

## Intuition
Picture training a dog with treats instead of with demonstrations. First, learn what earns a treat: show people pairs of answers to the same prompt, ask which one they prefer, and fit a **reward model** that scores answers the way they do. Then let the model practise: it generates answers, the reward model scores them, and [[Policy Gradients|reinforcement learning]] makes high-scoring answers more likely. A leash keeps it from drifting too far from the SFT model, otherwise it finds strange text that fools the reward model.

DPO's insight is that the leash and the reward are tied together mathematically, so the reward model and the RL loop can be skipped: one can directly raise the probability of the preferred answer relative to the rejected one.

## The idea
**Step 1, SFT.** Fine-tune the pretrained model on demonstrations ([[Fine-Tuning and LoRA]]). Call the result $$\pi_{\text{ref}}$$.

**Step 2, reward model.** Data: prompts $$x$$ with a preferred answer $$y_w$$ ("win") and a rejected one $$y_l$$ ("lose"). The Bradley–Terry model says the preference probability depends only on the difference of scores:

$$
P(y_w \succ y_l \mid x) = \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big), \qquad \sigma(z) = \frac{1}{1 + e^{-z}} .
$$

The reward model $$r_\phi$$ (usually the SFT model with a scalar head) is trained by [[Maximum Likelihood Estimation|maximum likelihood]], i.e. [[Logistic Regression]] on score differences: $$\mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)$$.

**Step 3, RL.** Maximize reward while staying close to the reference:

$$
\max_{\pi_\theta}\ \mathbb{E}_{x,\ y \sim \pi_\theta(\cdot \mid x)} \big[ r_\phi(x, y) \big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\big\Vert\, \pi_{\text{ref}}(\cdot \mid x)\big) .
$$

Tokens are actions, the whole response is an episode, and PPO (a clipped [[Policy Gradients|policy-gradient]] method) does the optimization. It works, but needs four models in memory (policy, reference, reward model, value function), sampling inside the training loop, and careful tuning.

**DPO (Rafailov et al., 2023).** The KL-regularized objective above has a closed-form optimum, $$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\big(r(x, y) / \beta\big)$$. Solve it for the reward:

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x) .
$$

Plug this into Bradley–Terry. The intractable $$\beta \log Z(x)$$ is the same for $$y_w$$ and $$y_l$$ and cancels in the difference, leaving a loss on the policy alone:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\,\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right] .
$$

Term by term:

- $$\pi_\theta(y \mid x)$$ is the probability the model being trained gives the whole response, a product over its tokens; in practice we sum token log-probabilities, exactly as in the [[Language Models]] loss.
- $$\pi_{\text{ref}}(y \mid x)$$ is the same quantity under the frozen SFT model. It is computed once and never updated.
- $$\hat r(y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$ is the **implicit reward**: how much more likely the policy has made $$y$$ than the reference did. The language model *is* the reward model.
- $$\beta$$ (typically 0.1 to 0.5) plays the role of the KL strength: small $$\beta$$ lets the policy move far from the reference.
- $$\hat r(y_w) - \hat r(y_l)$$ is the margin; $$-\log \sigma(\cdot)$$ is the logistic loss, so DPO is binary classification of "which answer is preferred" with the policy's log-ratios as the logit.
- The gradient is $$-\beta\, \sigma\big(\hat r(y_l) - \hat r(y_w)\big) \big[\nabla \log \pi_\theta(y_w \mid x) - \nabla \log \pi_\theta(y_l \mid x)\big]$$: push up the winner, push down the loser, weighted by how wrong the current implicit rewards are.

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

## Worked example
**Reward model.** For one pair the reward model gives $$r(x, y_w) = 1.2$$ and $$r(x, y_l) = 0.4$$. Predicted preference $$\sigma(0.8) = 0.690$$; loss $$-\log 0.690 = 0.371$$. With equal scores it would be $$\log 2 = 0.693$$, a coin flip.

**DPO, one step.** Take $$\beta = 0.1$$ and summed log-probabilities

| | $$\log \pi_\theta$$ | $$\log \pi_{\text{ref}}$$ | log-ratio | implicit reward $$\hat r$$ |
|---|---|---|---|---|
| $$y_w$$ (preferred) | −12.0 | −12.5 | +0.5 | +0.05 |
| $$y_l$$ (rejected) | −14.0 | −13.6 | −0.4 | −0.04 |

1. Margin: $$0.05 - (-0.04) = 0.09$$.
2. Loss: $$-\log \sigma(0.09) = -\log 0.5225 = 0.649$$. At initialization ($$\pi_\theta = \pi_{\text{ref}}$$) every margin is 0 and the loss is $$\log 2 = 0.693$$, so training has barely started.
3. Gradient weight: $$\sigma(-0.09) = 0.478$$, close to the maximum 0.5, so this pair still gets a strong update.
4. Later, with $$\log \pi_\theta(y_w) = -11.0$$ and $$\log \pi_\theta(y_l) = -17.0$$: implicit rewards $$+0.15$$ and $$-0.34$$, margin $$0.49$$, loss $$0.478$$, weight $$0.380$$. The pair is better classified, so it pulls less.

Note that DPO only cares about the *relative* change: both responses may become less likely in absolute terms as long as the rejected one drops faster.

## Where it shows up
- [[Reasoning and Chain-of-Thought]]: reasoning models are trained with RL on verifiable rewards (is the final answer correct?), the same policy-gradient machinery with a programmatic reward instead of a learned one.
- [[LLM Agents and Tool Use]]: preference and RL fine-tuning teach models when to call tools and how to format calls.
- [[Fine-Tuning and LoRA]]: DPO and RLHF are usually run on top of an SFT model, often with LoRA adapters.
- [[Policy Gradients]]: PPO with a KL penalty is the classic RLHF optimizer; GRPO and other variants drop the value network.

## Pitfalls
- **Reward hacking.** The policy exploits reward-model errors (longer answers, flattery, confident tone). The KL penalty, a held-out reward model and length controls are the usual defences.
- **Treating the DPO loss as a quality metric.** A low loss means the policy separates the training pairs, not that its sampled answers are better; evaluate generations.
- **Off-policy data.** DPO trains on fixed pairs, often produced by another model; if the pairs are far from what the policy actually generates, gains can be small.

## Learn more
- [Ouyang et al., Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155): the three-step SFT, reward model, PPO pipeline and its human evaluations.
- [Rafailov et al., Direct Preference Optimization](https://arxiv.org/abs/2305.18290): the derivation of the DPO loss from the KL-regularized objective, and its gradient.
- [CS234 Reinforcement Learning](https://web.stanford.edu/class/cs234/): the lectures on policy gradients, actor-critic methods and PPO.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): posts on policy-gradient algorithms and on reward hacking in RL.
