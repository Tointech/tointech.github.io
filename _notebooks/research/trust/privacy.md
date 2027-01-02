---
title: Privacy in Machine Learning
updated: 2027-01-02
subcategory: trust
order: 4
tags: [data-reliability, privacy, ethics]
aliases: [Privacy, Differential Privacy, Federated Learning, Membership Inference]
---
> **Why it matters.** Removing names does not make data anonymous, and a trained model can give back pieces of its training data: almost a whole book has been pulled out of a commercial chatbot. This note explains how data leak, what differential privacy, federated learning and unlearning really promise, and what to watch when you use an LLM.

**Builds on:** [[Random Variables and Distributions]] · [[Bayes' Theorem]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]<br>**Leads to:** [[Fairness in Machine Learning]] · [[LLM Agents and Tool Use]] · [[Organizing a Research Project]]
{: .nb-path}

## Removing names is not enough

Suppose a hospital deletes names from its records but keeps date of birth, sex and postcode. Together these act like a fingerprint: Sweeney (2000) estimated that date of birth, sex and 5-digit ZIP code were enough to make 87% of people in the United States unique, meaning that nobody else has the same three values. (A [later study](https://crypto.stanford.edu/~pgolle/papers/census.html) with newer census data found 63%, still most people.) Anyone who holds another list with those columns *and* names, such as a voter roll, can join the two. This is a **linkage attack**.

Behaviour identifies people too. Netflix released "anonymous" film ratings, without the users' names. Suppose you know eight films that a colleague rated, with rough dates. Eight such ratings were enough to single out 99% of the records, even if two were wrong and the dates were off by two weeks (Narayanan and Shmatikov, 2008).

Even publishing only totals can fail. Suppose one table says that two people live in a street and that their average age is 40, and another that the older one is 50. Then the other must be 30, although nobody published that. Every table is an equation about the hidden records, and with enough equations only one solution is left. Abowd et al. (2023) solved this puzzle for the published tables of the 2010 US census and rebuilt the exact records of 97 million people (block, sex, age group, race and ethnicity; no names).

The lesson: you cannot decide which columns are "identifying", because that depends on what an attacker already knows, or will find next year. Two words keep the difference clear. **Pseudonymised** data have names replaced by codes; they can be linked back, so under laws such as the GDPR, the data protection law of the European Union, they remain personal data for anyone who can reasonably undo the coding, above all for whoever keeps the key. **Anonymous** data cannot reasonably be linked to a person by anyone, which is a much stronger claim.

## What a trained model leaks

### Was this person in the training set?

This question is called **membership inference**. It sounds mild, until the dataset is "patients of an addiction clinic".

The [[Loss Functions|loss]] on an example says how badly the model predicts it. Training lowers the loss on training examples, so a natural attack is "low loss means member". It works badly. "Thank you for your email" has a low loss in every language model, trained on it or not. What matters is whether the loss is lower *than it would have been without this example*.

The **likelihood ratio attack** (LiRA; Carlini et al., 2022) measures that. The attacker trains many similar models, half with the example and half without, and asks which half the target model resembles.

<figure class="nb-fig">
<svg viewBox="0 0 640 262" width="640" role="img" aria-label="Two panels. For a typical example the two bell curves of confidence, without and with the example in training, nearly coincide. For an unusual example they are far apart, so the observed value reveals membership.">
<text class="tb tc" x="157" y="18">Typical example</text>
<line class="ax" x1="20" y1="205" x2="295" y2="205"/>
<text class="ts tc" x="20.0" y="221">−2</text>
<text class="ts tc" x="70.0" y="221">0</text>
<text class="ts tc" x="120.0" y="221">2</text>
<text class="ts tc" x="170.0" y="221">4</text>
<text class="ts tc" x="220.0" y="221">6</text>
<text class="ts tc" x="270.0" y="221">8</text>
<path class="c1 thick" d="M20.0,205.0 L23.1,205.0 L26.2,205.0 L29.4,205.0 L32.5,205.0 L35.6,205.0 L38.8,205.0 L41.9,205.0 L45.0,205.0 L48.1,205.0 L51.2,205.0 L54.4,205.0 L57.5,205.0 L60.6,205.0 L63.8,205.0 L66.9,205.0 L70.0,205.0 L73.1,205.0 L76.2,205.0 L79.4,205.0 L82.5,205.0 L85.6,205.0 L88.8,205.0 L91.9,205.0 L95.0,205.0 L98.1,205.0 L101.2,205.0 L104.4,205.0 L107.5,205.0 L110.6,205.0 L113.8,205.0 L116.9,205.0 L120.0,205.0 L123.1,204.9 L126.2,204.9 L129.4,204.8 L132.5,204.7 L135.6,204.6 L138.8,204.3 L141.9,204.0 L145.0,203.5 L148.1,202.9 L151.2,202.0 L154.4,200.8 L157.5,199.2 L160.6,197.2 L163.8,194.5 L166.9,191.2 L170.0,187.2 L173.1,182.3 L176.2,176.5 L179.4,169.8 L182.5,162.3 L185.6,153.8 L188.8,144.7 L191.9,135.1 L195.0,125.1 L198.1,115.2 L201.2,105.6 L204.4,96.7 L207.5,88.8 L210.6,82.3 L213.8,77.4 L216.9,74.4 L220.0,73.3 L223.1,74.4 L226.2,77.4 L229.4,82.3 L232.5,88.8 L235.6,96.7 L238.8,105.6 L241.9,115.2 L245.0,125.1 L248.1,135.1 L251.2,144.7 L254.4,153.8 L257.5,162.3 L260.6,169.8 L263.8,176.5 L266.9,182.3 L270.0,187.2 L273.1,191.2 L276.2,194.5 L279.4,197.2 L282.5,199.2 L285.6,200.8 L288.8,202.0 L291.9,202.9 L295.0,203.5"/>
<path class="c2 thick" d="M20.0,205.0 L23.1,205.0 L26.2,205.0 L29.4,205.0 L32.5,205.0 L35.6,205.0 L38.8,205.0 L41.9,205.0 L45.0,205.0 L48.1,205.0 L51.2,205.0 L54.4,205.0 L57.5,205.0 L60.6,205.0 L63.8,205.0 L66.9,205.0 L70.0,205.0 L73.1,205.0 L76.2,205.0 L79.4,205.0 L82.5,205.0 L85.6,205.0 L88.8,205.0 L91.9,205.0 L95.0,205.0 L98.1,205.0 L101.2,205.0 L104.4,205.0 L107.5,205.0 L110.6,205.0 L113.8,205.0 L116.9,205.0 L120.0,205.0 L123.1,205.0 L126.2,205.0 L129.4,204.9 L132.5,204.9 L135.6,204.8 L138.8,204.8 L141.9,204.6 L145.0,204.4 L148.1,204.1 L151.2,203.7 L154.4,203.2 L157.5,202.4 L160.6,201.3 L163.8,199.9 L166.9,198.0 L170.0,195.7 L173.1,192.6 L176.2,188.9 L179.4,184.4 L182.5,178.9 L185.6,172.6 L188.8,165.4 L191.9,157.3 L195.0,148.4 L198.1,139.0 L201.2,129.1 L204.4,119.2 L207.5,109.4 L210.6,100.2 L213.8,91.8 L216.9,84.7 L220.0,79.1 L223.1,75.3 L226.2,73.5 L229.4,73.7 L232.5,76.0 L235.6,80.1 L238.8,86.0 L241.9,93.4 L245.0,102.0 L248.1,111.3 L251.2,121.2 L254.4,131.1 L257.5,140.9 L260.6,150.3 L263.8,159.0 L266.9,166.9 L270.0,174.0 L273.1,180.1 L276.2,185.3 L279.4,189.7 L282.5,193.3 L285.6,196.2 L288.8,198.5 L291.9,200.2 L295.0,201.6"/>
<line class="ax dash" x1="232.5" y1="48" x2="232.5" y2="205"/>
<text class="t tc" x="232.5" y="42">6.5: ratio 1.1</text>
<text class="tb tc" x="482" y="18">Unusual example</text>
<line class="ax" x1="345" y1="205" x2="620" y2="205"/>
<text class="ts tc" x="345.0" y="221">−2</text>
<text class="ts tc" x="395.0" y="221">0</text>
<text class="ts tc" x="445.0" y="221">2</text>
<text class="ts tc" x="495.0" y="221">4</text>
<text class="ts tc" x="545.0" y="221">6</text>
<text class="ts tc" x="595.0" y="221">8</text>
<path class="c1 thick" d="M345.0,203.5 L348.1,202.9 L351.2,202.0 L354.4,200.8 L357.5,199.2 L360.6,197.2 L363.8,194.5 L366.9,191.2 L370.0,187.2 L373.1,182.3 L376.2,176.5 L379.4,169.8 L382.5,162.3 L385.6,153.8 L388.8,144.7 L391.9,135.1 L395.0,125.1 L398.1,115.2 L401.2,105.6 L404.4,96.7 L407.5,88.8 L410.6,82.3 L413.8,77.4 L416.9,74.4 L420.0,73.3 L423.1,74.4 L426.2,77.4 L429.4,82.3 L432.5,88.8 L435.6,96.7 L438.8,105.6 L441.9,115.2 L445.0,125.1 L448.1,135.1 L451.2,144.7 L454.4,153.8 L457.5,162.3 L460.6,169.8 L463.8,176.5 L466.9,182.3 L470.0,187.2 L473.1,191.2 L476.2,194.5 L479.4,197.2 L482.5,199.2 L485.6,200.8 L488.8,202.0 L491.9,202.9 L495.0,203.5 L498.1,204.0 L501.2,204.3 L504.4,204.6 L507.5,204.7 L510.6,204.8 L513.8,204.9 L516.9,204.9 L520.0,205.0 L523.1,205.0 L526.2,205.0 L529.4,205.0 L532.5,205.0 L535.6,205.0 L538.8,205.0 L541.9,205.0 L545.0,205.0 L548.1,205.0 L551.2,205.0 L554.4,205.0 L557.5,205.0 L560.6,205.0 L563.8,205.0 L566.9,205.0 L570.0,205.0 L573.1,205.0 L576.2,205.0 L579.4,205.0 L582.5,205.0 L585.6,205.0 L588.8,205.0 L591.9,205.0 L595.0,205.0 L598.1,205.0 L601.2,205.0 L604.4,205.0 L607.5,205.0 L610.6,205.0 L613.8,205.0 L616.9,205.0 L620.0,205.0"/>
<path class="c2 thick" d="M345.0,205.0 L348.1,205.0 L351.2,205.0 L354.4,205.0 L357.5,205.0 L360.6,205.0 L363.8,205.0 L366.9,205.0 L370.0,205.0 L373.1,205.0 L376.2,205.0 L379.4,205.0 L382.5,205.0 L385.6,205.0 L388.8,205.0 L391.9,205.0 L395.0,205.0 L398.1,204.9 L401.2,204.9 L404.4,204.8 L407.5,204.7 L410.6,204.6 L413.8,204.3 L416.9,204.0 L420.0,203.5 L423.1,202.9 L426.2,202.0 L429.4,200.8 L432.5,199.2 L435.6,197.2 L438.8,194.5 L441.9,191.2 L445.0,187.2 L448.1,182.3 L451.2,176.5 L454.4,169.8 L457.5,162.3 L460.6,153.8 L463.8,144.7 L466.9,135.1 L470.0,125.1 L473.1,115.2 L476.2,105.6 L479.4,96.7 L482.5,88.8 L485.6,82.3 L488.8,77.4 L491.9,74.4 L495.0,73.3 L498.1,74.4 L501.2,77.4 L504.4,82.3 L507.5,88.8 L510.6,96.7 L513.8,105.6 L516.9,115.2 L520.0,125.1 L523.1,135.1 L526.2,144.7 L529.4,153.8 L532.5,162.3 L535.6,169.8 L538.8,176.5 L541.9,182.3 L545.0,187.2 L548.1,191.2 L551.2,194.5 L554.4,197.2 L557.5,199.2 L560.6,200.8 L563.8,202.0 L566.9,202.9 L570.0,203.5 L573.1,204.0 L576.2,204.3 L579.4,204.6 L582.5,204.7 L585.6,204.8 L588.8,204.9 L591.9,204.9 L595.0,205.0 L598.1,205.0 L601.2,205.0 L604.4,205.0 L607.5,205.0 L610.6,205.0 L613.8,205.0 L616.9,205.0 L620.0,205.0"/>
<line class="ax dash" x1="482.5" y1="48" x2="482.5" y2="205"/>
<text class="t tc" x="482.5" y="42">3.5: ratio 20</text>
<text class="t tc" x="157" y="239">confidence (log-odds)</text><text class="t tc" x="482" y="239">confidence (log-odds)</text>
<line class="c1 thick" x1="150" y1="256" x2="174" y2="256"/><text class="t" x="180" y="260">trained without it</text><line class="c2 thick" x1="340" y1="256" x2="364" y2="256"/><text class="t" x="370" y="260">trained with it</text></svg>
<figcaption>Figure 1. How confident a model is about one example, over many training runs without it (blue) and with it (orange). The dashed line is the value seen in the attacked model (computed from invented numbers).</figcaption>
</figure>

The horizontal axis of Figure 1 is the model's confidence in the right answer, written as **log-odds**, $$\ln\frac{p}{1-p}$$ for a probability $$p$$. A value of 0 means $$p = 50\%$$, 3.5 means 97% and 6.5 means 99.8%. All curves are bell curves with standard deviation 1, and the numbers are invented. Look at the dashed line, the value the attacker sees. Which of the two curves makes this value more likely, and by how much?

- **Typical example.** The model is confident, 6.5, but it would have been nearly as confident without the example: the two curves almost coincide. One is centered at 6, the other at 6.3. The value is only 1.1 times as likely for a member, so it tells us almost nothing.
- **Unusual example.** The confidence is lower, 3.5. But models trained without the example lie around 1, which is 2.5 away, and models trained with it lie around 4, only 0.5 away. At a distance $$d$$ from its center, the height of a bell curve with standard deviation 1 is proportional to $$e^{-d^2/2}$$. Dividing the two heights gives $$e^{(2.5^2 - 0.5^2)/2} = e^{3} \approx 20$$, so the value is 20 times as likely for a member. (The same formula gives the 1.1 above, with distances 0.5 and 0.2.)

So the people most at risk are those unlike the rest of the data, because the model could not have predicted them from others.

The same paper warns about how attacks are scored. Privacy is not an average: an attack that exposes 1 person in 1,000 with near certainty is a serious leak, yet its average accuracy is about 50%, because it can only guess for the other 999. So report the **true-positive rate at a low false-positive rate**: how many of the members does the attack find, if it may wrongly accuse only very few non-members? Take CIFAR-10, a dataset of small photos in ten classes. With as many members as non-members, the two ways of scoring disagree:

| Attack | Right overall | Members found at 0.1% false accusations |
|---|---|---|
| simple loss attack | 59.4% | 0.0% |
| LiRA | 63.8% | 8.4% |

By the first number the attacks look almost equal. By the second, only LiRA is a danger: among 10,000 members and 10,000 non-members, it would name 840 members (8.4%) and accuse only 10 others (0.1%).

Be careful with such claims about LLMs. In many studies the members were old documents and the non-members were new ones, so an attack could succeed by recognizing the *date*. Meeus et al. (2024) showed this with a classifier that only counts words and never looks at the LLM: on one popular benchmark its AUC was 0.99 (0.5 is guessing, 1 is perfect; see [[Evaluation Metrics]]). The fair test takes documents of the same kind and the same time, and decides by chance which ones go into training. With such a random split, even strong attacks stayed below an AUC of 0.7 in realistic training (Hayes et al., 2025).

### Can the training data be pulled out?

A model **memorizes** a text if the right prompt makes it produce that text nearly word for word. Getting it out is called **extraction**.

- Carlini et al. (2021) checked 1,800 suspicious outputs of the language model GPT-2 and confirmed that 604 of them were passages from its training data, some with names and contact details.
- Memorization grows with the size of the model, with the number of times a text is repeated, and with the length of the prompt (Carlini et al., 2023).
- Most open models do not memorize most books, but Llama 3.1 70B can regenerate nearly all of the first Harry Potter from its opening words (Cooper et al., 2025). In commercial chatbots, Ahmed et al. (2026) recovered between 4% and 96% of the same book, depending on the model and on whether its safeguards were bypassed.

Why do models memorize at all, if the goal is to generalize? Feldman (2020) gives a reason. Real data have a **long tail** of rare cases, such as a photo of an unusual dog breed among thousands of common ones. If a rare type appears once in training, the model cannot know whether it is noise or a real pattern, and remembering it is the best way to do well on the next one. So memorization is partly *useful*, and it does not vanish when [[Overfitting and Generalization|overfitting]] does.

The cheapest defence is to remove duplicates: in Lee et al. (2022), models trained on deduplicated text emitted memorized text ten times less often, with equal or better accuracy. That is not a guarantee, but it helps a lot.

## Differential privacy

### The idea

We would like a statement about *all* attackers, including future ones. **Differential privacy** (DP) gets there by changing the question. It does not ask "is this output identifying?". It asks "would the output look different if you were not in the data?".

Suppose a study publishes a "yes" or "no" with some randomness in it. Without your data it says "yes" with probability 0.30, and with your data with probability 0.33. Someone who sees the "yes" learns almost nothing about you, because it was nearly as likely without you: the two probabilities differ by a factor of $$0.33 / 0.30 = 1.1$$. DP demands a limit on this factor, for every outcome and every person. The limit is written $$e^{\varepsilon}$$, and a factor of 1.1 means $$\varepsilon = \ln 1.1 \approx 0.1$$.

In general, a randomized algorithm $$M$$ is **$$(\varepsilon,\delta)$$-differentially private** if, for any two datasets $$D$$ and $$D'$$ that differ in one person and any set $$S$$ of outputs,

$$
P\big(M(D) \in S\big) \le e^{\varepsilon}\, P\big(M(D') \in S\big) + \delta .
$$

In the example, $$D$$ is the data with you, $$D'$$ the data without you and $$S$$ contains only the output "yes". With $$\delta = 0$$ the condition reads $$0.33 \le 1.1 \times 0.30$$, which holds.

A small $$\varepsilon$$ (epsilon) means that your data hardly change any outcome. $$\delta$$ is a tiny probability with which the limit may fail. It should be far below one divided by the number of people. Otherwise an algorithm that publishes the full record of one randomly chosen person would count as private: for each person, that happens with probability only one divided by the number of people.

Note what is *not* promised. If a DP study shows that smoking causes cancer, a smoker's insurance may cost more. That is not a privacy failure: the study would have found the same without them. DP protects you from the consequences of *taking part*, not from what is true about people like you.

### An example by hand

To learn how many students cheated, ask each to flip a coin in secret. Heads: tell the truth. Tails: flip again and say "yes" on heads, "no" on tails. Then

$$
P(\text{yes} \mid \text{cheated}) = \tfrac12 + \tfrac14 = \tfrac34, \qquad P(\text{yes} \mid \text{did not}) = \tfrac14 .
$$

Someone who cheated says "yes" in two cases: on the first heads (one half), and on tails followed by heads (one quarter). Someone who did not cheat says "yes" only in the second case.

The ratio is $$\tfrac34 / \tfrac14 = 3$$, so $$\varepsilon = \ln 3 \approx 1.1$$. (For the answer "no" the probabilities are $$\tfrac14$$ and $$\tfrac34$$, so the factor is 3 again.) Anyone can blame a "yes" on the coin.

But the group is still visible. If a fraction $$\pi$$ cheated, the expected share of "yes" is

$$
\tfrac34\pi + \tfrac14(1 - \pi) = \tfrac14 + \tfrac12\pi ,
$$

because the cheaters say "yes" with probability $$\tfrac34$$ and the others with probability $$\tfrac14$$. Subtract $$\tfrac14$$ from the share of "yes" and double the result to get $$\pi$$. So 40% "yes" gives $$\pi = 2(0.40-0.25) = 30\%$$. The price is noise from the coins, and it matters less as the group grows: the typical error of this estimate is about 10 percentage points with 100 students and 1 point with 10,000.

### What epsilon means for an attacker

Let $$S$$ be the outputs for which an attacker says "you were in the data". If you were in it, the attacker is right, and the probability of $$S$$ is their true-positive rate. If you were not, they are wrong, and the probability of $$S$$ is their false-positive rate. The definition then limits their true-positive rate (TPR) by their false-positive rate (FPR):

$$
\text{TPR} \le e^{\varepsilon}\, \text{FPR} + \delta .
$$

A similar limit holds for the answer "you were not in the data": $$1 - \text{FPR} \le e^{\varepsilon}(1 - \text{TPR}) + \delta$$. No attack can cross them, whatever it knows (Figure 2).

<figure class="nb-fig">
<svg viewBox="0 0 560 320" width="560" role="img" aria-label="Log-log plot of the highest possible true-positive rate against the false-positive rate for epsilon 0, 1, 2, 4 and 8. Small epsilon keeps the curve close to the diagonal; epsilon 8 allows almost 100 percent.">
<line class="grid" x1="70" y1="260.0" x2="470" y2="260.0"/><text class="ts" text-anchor="end" x="64" y="264.0">0.01%</text><text class="ts tc" x="70.0" y="277">0.01%</text>
<line class="grid" x1="70" y1="202.0" x2="470" y2="202.0"/><text class="ts" text-anchor="end" x="64" y="206.0">0.1%</text><text class="ts tc" x="170.0" y="277">0.1%</text>
<line class="grid" x1="70" y1="144.0" x2="470" y2="144.0"/><text class="ts" text-anchor="end" x="64" y="148.0">1%</text><text class="ts tc" x="270.0" y="277">1%</text>
<line class="grid" x1="70" y1="86.0" x2="470" y2="86.0"/><text class="ts" text-anchor="end" x="64" y="90.0">10%</text><text class="ts tc" x="370.0" y="277">10%</text>
<line class="grid" x1="70" y1="28.0" x2="470" y2="28.0"/><text class="ts" text-anchor="end" x="64" y="32.0">100%</text><text class="ts tc" x="470.0" y="277">100%</text>
<line class="ax" x1="70" y1="260" x2="470" y2="260"/><line class="ax" x1="70" y1="260" x2="70" y2="28"/>
<text class="t tc" x="270" y="300">false-positive rate</text><text class="t" x="8" y="14">true-positive rate, at most</text>
<path class="cm dash" d="M70.0,260.0 L75.0,257.1 L80.0,254.2 L85.0,251.3 L90.0,248.4 L95.0,245.5 L100.0,242.6 L105.0,239.7 L110.0,236.8 L115.0,233.9 L120.0,231.0 L125.0,228.1 L130.0,225.2 L135.0,222.3 L140.0,219.4 L145.0,216.5 L150.0,213.6 L155.0,210.7 L160.0,207.8 L165.0,204.9 L170.0,202.0 L175.0,199.1 L180.0,196.2 L185.0,193.3 L190.0,190.4 L195.0,187.5 L200.0,184.6 L205.0,181.7 L210.0,178.8 L215.0,175.9 L220.0,173.0 L225.0,170.1 L230.0,167.2 L235.0,164.3 L240.0,161.4 L245.0,158.5 L250.0,155.6 L255.0,152.7 L260.0,149.8 L265.0,146.9 L270.0,144.0 L275.0,141.1 L280.0,138.2 L285.0,135.3 L290.0,132.4 L295.0,129.5 L300.0,126.6 L305.0,123.7 L310.0,120.8 L315.0,117.9 L320.0,115.0 L325.0,112.1 L330.0,109.2 L335.0,106.3 L340.0,103.4 L345.0,100.5 L350.0,97.6 L355.0,94.7 L360.0,91.8 L365.0,88.9 L370.0,86.0 L375.0,83.1 L380.0,80.2 L385.0,77.3 L390.0,74.4 L395.0,71.5 L400.0,68.6 L405.0,65.7 L410.0,62.8 L415.0,59.9 L420.0,57.0 L425.0,54.1 L430.0,51.2 L435.0,48.3 L440.0,45.4 L445.0,42.5 L450.0,39.6 L455.0,36.7 L460.0,33.8 L465.0,30.9 L470.0,28.0"/>
<path class="c1 thick" d="M70.0,234.8 L75.0,231.9 L80.0,229.0 L85.0,226.1 L90.0,223.2 L95.0,220.3 L100.0,217.4 L105.0,214.5 L110.0,211.6 L115.0,208.7 L120.0,205.8 L125.0,202.9 L130.0,200.0 L135.0,197.1 L140.0,194.2 L145.0,191.3 L150.0,188.4 L155.0,185.5 L160.0,182.6 L165.0,179.7 L170.0,176.8 L175.0,173.9 L180.0,171.0 L185.0,168.1 L190.0,165.2 L195.0,162.3 L200.0,159.4 L205.0,156.5 L210.0,153.6 L215.0,150.7 L220.0,147.8 L225.0,144.9 L230.0,142.0 L235.0,139.1 L240.0,136.2 L245.0,133.3 L250.0,130.4 L255.0,127.5 L260.0,124.6 L265.0,121.7 L270.0,118.8 L275.0,115.9 L280.0,113.0 L285.0,110.1 L290.0,107.2 L295.0,104.3 L300.0,101.4 L305.0,98.5 L310.0,95.6 L315.0,92.7 L320.0,89.8 L325.0,86.9 L330.0,84.0 L335.0,81.1 L340.0,78.2 L345.0,75.3 L350.0,72.4 L355.0,69.5 L360.0,66.6 L365.0,63.7 L370.0,60.8 L375.0,57.9 L380.0,55.0 L385.0,52.1 L390.0,49.2 L395.0,46.3 L400.0,43.4 L405.0,40.5 L410.0,37.6 L415.0,35.7 L420.0,35.3 L425.0,34.8 L430.0,34.3 L435.0,33.7 L440.0,33.1 L445.0,32.4 L450.0,31.7 L455.0,30.9 L460.0,30.0 L465.0,29.0 L470.0,28.0"/>
<path class="c1 dash" d="M70.0,209.6 L75.0,206.7 L80.0,203.8 L85.0,200.9 L90.0,198.0 L95.0,195.1 L100.0,192.2 L105.0,189.3 L110.0,186.4 L115.0,183.5 L120.0,180.6 L125.0,177.7 L130.0,174.8 L135.0,171.9 L140.0,169.0 L145.0,166.1 L150.0,163.2 L155.0,160.3 L160.0,157.4 L165.0,154.5 L170.0,151.6 L175.0,148.7 L180.0,145.8 L185.0,142.9 L190.0,140.0 L195.0,137.1 L200.0,134.2 L205.0,131.3 L210.0,128.4 L215.0,125.5 L220.0,122.6 L225.0,119.7 L230.0,116.8 L235.0,113.9 L240.0,111.0 L245.0,108.1 L250.0,105.2 L255.0,102.3 L260.0,99.4 L265.0,96.5 L270.0,93.6 L275.0,90.7 L280.0,87.8 L285.0,84.9 L290.0,82.0 L295.0,79.1 L300.0,76.2 L305.0,73.3 L310.0,70.4 L315.0,67.5 L320.0,64.6 L325.0,61.7 L330.0,58.8 L335.0,55.9 L340.0,53.0 L345.0,50.1 L350.0,47.2 L355.0,44.3 L360.0,41.4 L365.0,38.5 L370.0,35.6 L375.0,32.7 L380.0,31.2 L385.0,31.1 L390.0,31.0 L395.0,31.0 L400.0,30.9 L405.0,30.8 L410.0,30.7 L415.0,30.6 L420.0,30.4 L425.0,30.3 L430.0,30.1 L435.0,30.0 L440.0,29.8 L445.0,29.5 L450.0,29.3 L455.0,29.0 L460.0,28.7 L465.0,28.4 L470.0,28.0"/>
<path class="c3 thick" d="M70.0,159.2 L75.0,156.3 L80.0,153.4 L85.0,150.5 L90.0,147.6 L95.0,144.7 L100.0,141.8 L105.0,138.9 L110.0,136.0 L115.0,133.1 L120.0,130.2 L125.0,127.3 L130.0,124.4 L135.0,121.5 L140.0,118.6 L145.0,115.7 L150.0,112.8 L155.0,109.9 L160.0,107.0 L165.0,104.1 L170.0,101.2 L175.0,98.3 L180.0,95.4 L185.0,92.5 L190.0,89.6 L195.0,86.7 L200.0,83.8 L205.0,80.9 L210.0,78.0 L215.0,75.1 L220.0,72.2 L225.0,69.3 L230.0,66.4 L235.0,63.5 L240.0,60.6 L245.0,57.7 L250.0,54.8 L255.0,51.9 L260.0,49.0 L265.0,46.1 L270.0,43.2 L275.0,40.3 L280.0,37.4 L285.0,34.5 L290.0,31.6 L295.0,28.7 L300.0,28.5 L305.0,28.5 L310.0,28.5 L315.0,28.5 L320.0,28.5 L325.0,28.4 L330.0,28.4 L335.0,28.4 L340.0,28.4 L345.0,28.4 L350.0,28.4 L355.0,28.4 L360.0,28.4 L365.0,28.4 L370.0,28.4 L375.0,28.4 L380.0,28.4 L385.0,28.4 L390.0,28.4 L395.0,28.4 L400.0,28.4 L405.0,28.4 L410.0,28.3 L415.0,28.3 L420.0,28.3 L425.0,28.3 L430.0,28.3 L435.0,28.3 L440.0,28.2 L445.0,28.2 L450.0,28.2 L455.0,28.1 L460.0,28.1 L465.0,28.1 L470.0,28.0"/>
<path class="c2 thick" d="M70.0,58.5 L75.0,55.6 L80.0,52.7 L85.0,49.8 L90.0,46.9 L95.0,44.0 L100.0,41.1 L105.0,38.2 L110.0,35.3 L115.0,32.4 L120.0,29.5 L125.0,28.0 L130.0,28.0 L135.0,28.0 L140.0,28.0 L145.0,28.0 L150.0,28.0 L155.0,28.0 L160.0,28.0 L165.0,28.0 L170.0,28.0 L175.0,28.0 L180.0,28.0 L185.0,28.0 L190.0,28.0 L195.0,28.0 L200.0,28.0 L205.0,28.0 L210.0,28.0 L215.0,28.0 L220.0,28.0 L225.0,28.0 L230.0,28.0 L235.0,28.0 L240.0,28.0 L245.0,28.0 L250.0,28.0 L255.0,28.0 L260.0,28.0 L265.0,28.0 L270.0,28.0 L275.0,28.0 L280.0,28.0 L285.0,28.0 L290.0,28.0 L295.0,28.0 L300.0,28.0 L305.0,28.0 L310.0,28.0 L315.0,28.0 L320.0,28.0 L325.0,28.0 L330.0,28.0 L335.0,28.0 L340.0,28.0 L345.0,28.0 L350.0,28.0 L355.0,28.0 L360.0,28.0 L365.0,28.0 L370.0,28.0 L375.0,28.0 L380.0,28.0 L385.0,28.0 L390.0,28.0 L395.0,28.0 L400.0,28.0 L405.0,28.0 L410.0,28.0 L415.0,28.0 L420.0,28.0 L425.0,28.0 L430.0,28.0 L435.0,28.0 L440.0,28.0 L445.0,28.0 L450.0,28.0 L455.0,28.0 L460.0,28.0 L465.0,28.0 L470.0,28.0"/>
<line class="ax dash" x1="170.0" y1="28" x2="170.0" y2="260"/>
<circle class="f1" cx="170.0" cy="151.6" r="4"/>
<circle class="f1" cx="170.0" cy="176.8" r="4"/>
<circle class="f3" cx="170.0" cy="101.2" r="4"/>
<circle class="f2" cx="170.0" cy="28.0" r="4"/>
<line class="c2 thick" x1="300" y1="172" x2="326" y2="172"/><text class="t" x="333" y="176">ε = 8: at most 99.97%</text>
<line class="c3 thick" x1="300" y1="190" x2="326" y2="190"/><text class="t" x="333" y="194">ε = 4: at most 5.5%</text>
<line class="c1 dash" x1="300" y1="208" x2="326" y2="208"/><text class="t" x="333" y="212">ε = 2: at most 0.74%</text>
<line class="c1 thick" x1="300" y1="226" x2="326" y2="226"/><text class="t" x="333" y="230">ε = 1: at most 0.27%</text>
<line class="cm dash" x1="300" y1="244" x2="326" y2="244"/><text class="t" x="333" y="248">ε = 0: guessing, 0.1%</text>
</svg>
<figcaption>Figure 2. The best true-positive rate that any membership attack can reach against an ε-differentially private algorithm (computed, δ = 0, both axes logarithmic). The dots mark a false-positive rate of 0.1%.</figcaption>
</figure>

At a false-positive rate of 0.1%, the best possible attack finds $$e^1 \times 0.1\% = 0.27\%$$ of the members if $$\varepsilon = 1$$ and $$e^4 \times 0.1\% = 5.5\%$$ if $$\varepsilon = 4$$. For $$\varepsilon = 8$$ the first limit would be 298%, which says nothing, and the second limit gives 99.97%. On paper, such a guarantee excludes almost nothing.

The rule also works backwards: a strong attack on your "private" model gives a lower limit on $$\varepsilon$$. If that limit is above the value you claimed, something is wrong. This is called **auditing**, and the first question under [Check yourself](#check-yourself) is an example.

### Every question costs

Suppose an attacker asks the same question many times, and each answer gets fresh noise. The average of the answers contains less and less noise and comes close to the true value. So every answer uses up some privacy, and a system has to keep a budget: a fixed total $$\varepsilon$$, after which it stops answering.

The simple rule is that the costs add: ten questions at $$\varepsilon = 0.5$$ cost at most $$10 \times 0.5 = 5$$.

With Gaussian noise a better count is possible, because independent noise partly cancels: ten questions that each cost 1 cost about 3.6 together, not 10 (computed at $$\delta = 10^{-5}$$).

## Training a network privately

Nobody can work out how much one person changes the final weights of a network. **DP-SGD** (Abadi et al., 2016) avoids the problem by making every step of [[Stochastic Gradient Descent]] private:

1. compute the gradient of *each example separately*;
2. **clip** it: if it is longer than a limit $$C$$, shrink it to length $$C$$, so that nobody can pull the model further than that. With $$C = 1$$, the gradient $$(3, 4)$$ has length 5 and becomes $$(0.6, 0.8)$$;
3. add up the clipped gradients and add random noise in proportion to $$C$$;
4. take the step, and let a program (an **accountant**) add up the privacy cost of all steps.

The amount of noise depends on $$C$$, not on the number of examples. If 100,000 gradients are added up instead of 100, the sum is much larger and the noise stays the same, so it disturbs the step much less. That gives the main rule of private training: **privacy is bought with data and very large batches**.

The best current model shows this cost. VaultGemma (2025) is a language model with 1 billion parameters, trained entirely with DP at $$\varepsilon \le 2$$, with about half a million sequences per batch. On standard benchmarks it is roughly as good as non-private models from five years earlier. In return, tests found no memorization at all (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/privacy-vaultgemma-memorization.png" alt="Bar chart with a log scale of the percentage of training passages memorized. The DP model has no bars; Gemma 3 1B is below 0.01 percent, Gemma 2 2B about 0.03 to 0.05 percent, and the first Gemma 2B 1 to 2 percent." width="560" loading="lazy">
<figcaption>Figure 3. Share of about one million training passages that each model continues exactly, or nearly so, given the first 50 tokens. "DP Gemma 2 1B" is VaultGemma; it has no bar because nothing was detected. <span class="nb-credit">Source: VaultGemma Team (2025), <a href="https://arxiv.org/abs/2510.15001">VaultGemma: A Differentially Private Gemma Model</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

Starting from an already pretrained model costs much less. De et al. (2022) took a network pretrained on 4 billion images from a Google-internal dataset and fine-tuned it to 83.8% accuracy on ImageNet, a standard test with 1,000 classes of photos, at $$\varepsilon = 0.5$$. This is the usual recipe today ([[Fine-Tuning and LoRA]]), with one caveat: the guarantee covers the fine-tuning data only, not the data behind the pretrained model.

The cost is also unequal: accuracy falls most for small, unusual groups (Bagdasaryan et al., 2019). Privacy and [[Fairness in Machine Learning|fairness]] can pull in opposite directions; check accuracy per group.

### Reading an epsilon

Real projects use very different values (Desfontaines, 2025; VaultGemma, 2025):

| Release | $$\varepsilon$$ | What is protected (the **unit**) |
|---|---|---|
| Apple, popular emoji | 4 | one user's data for one day |
| Google keyboard, next-word models | 0.69 to 10.61 | all data on one device |
| US Census 2020, redistricting tables | 13.64 | one person |
| VaultGemma | 2 | one sequence of 1,024 tokens |

You *cannot* rank these by $$\varepsilon$$, because the last column differs. Protecting one day of your life says little about a year of it, and a promise about one sequence does not cover a phone number that occurs in 500 of them. Always ask "$$\varepsilon$$ for what?".

Guidance on a good value also differs. NIST (2025) calls values below 1 reasonable and warns that large ones may not protect in practice. Google's guide for ML accepts up to 10 for many uses (Ponomareva et al., 2023). The defence of large values is that $$\varepsilon$$ describes the worst case, and real attackers usually achieve less. So report both: the proven bound and the result of a strong attack.

## Federated learning

Phones or hospitals often cannot send their data anywhere. **Federated averaging** (McMahan et al., 2017) sends the model to the data instead:

1. A server sends out the model.
2. Each client trains it for a few steps on its own data and returns the new weights.
3. The server averages the returned weights and starts the next round.

There is no central copy to steal, but this is not a privacy guarantee, because an update can contain the input. One linear layer is enough to see it. The layer computes $$z = Wx + b$$ from its input $$x$$, with a matrix of weights $$W$$ and a vector $$b$$, the bias. $$L$$ is the loss, and $$g = \partial L/\partial z$$ says how it changes with each output. For one training example, the [[Chain Rule|chain rule]] gives

$$
\frac{\partial L}{\partial W} = g\,x^{\top}, \qquad \frac{\partial L}{\partial b} = g .
$$

Every row of the first gradient is therefore the input $$x$$ multiplied by one number, and that number is the matching entry of the second gradient. The server receives both gradients, or can work them out from the change in the weights. Divide the row by the number, and $$x$$ appears.

*By hand:* the row is $$(0.06,\, 0.21,\, 0.03)$$ and the matching entry of the bias gradient is $$0.3$$. Dividing each number by 0.3 gives the input, $$(0.2,\, 0.7,\, 0.1)$$.

Averaging over a batch hides more, but not reliably: Geiping et al. (2020) could still recover several images from a batch of 100.

Two repairs solve two different problems:

- **Secure aggregation** hides each update from the server. Clients add secret random numbers that cancel in the sum. Say two clients have the values 3 and 4 and have agreed on the secret number 5. The first sends $$3 + 5 = 8$$, the second $$4 - 5 = -1$$. The server sees 8 and −1 and learns only the total, 7.
- **Differential privacy** limits what the total, and the final model, reveal about one client.

Google's keyboard uses federated learning with DP for its next-word models, and some of them use secure aggregation too (Xu et al., 2023).

## Can a model forget?

Deleting a row from a database is easy. Deleting its influence from a billion weights is not. **Machine unlearning** tries, but the word covers two goals (Cooper et al., 2024). *Removal* means the model is as if the data had never been used; the clean way is to retrain without them, which is expensive. *Suppression* means the model stops showing something, and most LLM methods do only this.

A suppressed model often still has the knowledge. Zhang et al. (2025) tested methods that try to keep the model useful: 21% of the "forgotten" knowledge remained at full precision, but 83% after ordinary 4-bit [[Quantization|quantization]], which rounds every weight to one of 16 values to save memory. Unlearning had moved the weights so little that many of them were rounded to the same value as before. So test an unlearned model after quantization and after some fine-tuning, not only as delivered. Better still, keep personal data in a database that the model searches: there, deletion really deletes.

## Privacy when you use an LLM

Most people never train on private data; they paste it into a prompt. DP does not help there.

**Where does the prompt go?** Is it used for training, how long is it stored, and who can read it? It depends on the product and the contract. For example, OpenAI's API documentation says (December 2026) that API data are not used for training by default and that abuse-monitoring logs are kept for up to 30 days. Even promises have limits: in 2025 a US court order made OpenAI keep content that it would normally have deleted, for several months.

**Removing names from a prompt helps less than it seems.** Staab et al. (2024) gave LLMs real Reddit profiles, and the models inferred attributes such as location, income and sex with up to 85% accuracy. Anonymizing the text first did not solve it. The safest prompt leaves the fact out; the next best goes to a model on your own machine.

**Whatever is retrieved can be shown.** In [[Retrieval-Augmented Generation]], the system searches your documents and pastes the matching passages into the prompt, next to a question that may come from a stranger. An instruction such as "do not reveal the context" does not stop the model reliably. Qi et al. (2024) tested custom GPTs, versions of ChatGPT to which their makers had added files. They made them recite 41% of a 77,000-word book in 100 queries. Check permissions *before* retrieval, with the rights of the person who asks.

**Agents leak on the inside too.** Private data pass through tool calls, memory, logs and messages between agents, not only through the final answer. An agent that holds private data, reads untrusted text and can send messages out can be tricked into stealing for someone else; [[LLM Agents and Tool Use#Defending by design|Defending by design]] explains how to prevent it.

## Which tool for which threat

Start from the threat: who might learn what, and from where?

| Threat | What helps | What does not |
|---|---|---|
| Someone links a released table to names | Releasing less, DP statistics, controlled access | Deleting the name column |
| The model recites training data | Deduplication, output filters, DP training | Asking it not to |
| Someone proves that a person was in the data | DP training with the person as the unit | Low test error |
| The server reads the clients' updates | Secure aggregation | Federated learning alone |
| The provider reads your prompts | A local model, a suitable contract, sending less | Encryption in transit (the provider decrypts the prompt) |
| One user reads another's documents | Permission checks before retrieval | Telling the model to keep secrets |

A few habits cover most cases:

1. **Collect less**, set a deletion date, and check your right to use the data: consent for one purpose is not consent for the next idea.
2. **Clean** before training: remove duplicates, passwords and direct identifiers. Keep data, and notebooks that print them, out of Git ([[Git on the Command Line]]).
3. **Treat a model trained on private data as private** until you have attacked it yourself. The same goes for synthetic data: a generator can memorize too.
4. **When you claim DP, say all of it:** $$\varepsilon$$, $$\delta$$, the unit, and what is left out, such as pretraining data and the runs used for tuning.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">An attack reaches a TPR of 6% at an FPR of 0.5% on a model that claims $$\varepsilon = 1$$ (with a negligible $$\delta$$). Is the claim plausible?</summary>

No. $$\varepsilon = 1$$ allows a TPR of at most $$e^1 \times 0.5\% = 1.36\%$$. The attack found 6%, which is $$6/0.5 = 12$$ times the FPR, so $$e^{\varepsilon}$$ must be at least 12: $$\varepsilon \ge \ln(6/0.5) = \ln 12 \approx 2.5$$. If the test set was large enough to rule out chance, look for a bug or a wrong unit.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A paper detects with an AUC of 0.85 whether news articles were in an LLM's training data. The members are from 2022, the non-members from 2026. What simple test should you ask for?</summary>

A classifier that sees only the text, never the model. If it also gets about 0.85, the attack may only be detecting the date. The proper design is a random split between training and held-out articles.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Five banks train a fraud model with federated averaging and secure aggregation, and call it private. What is missing?</summary>

Secure aggregation hides each bank's update from the server, but not what the *result* reveals. The final model can still memorize customers. DP noise with the customer as the unit addresses that.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A company fine-tunes an LLM on support chats with $$\varepsilon = 3$$ per message. What does this promise a customer who wrote 40 messages?</summary>

Very little. For all 40 messages together the simple bound is $$40 \times 3 = 120$$, which excludes nothing. The company should have used the customer as the unit: clip and add noise per customer. The base model's own training data are not covered either.
</details>

## Learn more

- Desfontaines, [a friendly series on differential privacy](https://desfontain.es/blog/friendly-intro-to-differential-privacy.html) — the best plain-language start; his [list of real deployments](https://desfontain.es/blog/real-world-differential-privacy.html) is the source of most of the epsilon table.
- Kamath, [CS 860: Algorithms for Private Data Analysis](http://www.gautamkamath.com/courses/CS860-fa2022.html) (Waterloo) — videos and clear notes on attacks, the definition and its meaning for an attacker.
- Near and Abuah, [Programming Differential Privacy](https://programming-dp.com/) — a free book with runnable Python.
- Mireshghallah (2025), [What Does It Mean for Agentic AI to Preserve Privacy?](https://web.stanford.edu/class/cs329x/slides/Lecture13_Niloofar.pdf) — Stanford CS329X guest lecture on LLMs, chats and agents.
- Ponomareva et al. (2023), [How to DP-fy ML](https://arxiv.org/abs/2303.00654), and NIST (2025), [SP 800-226](https://csrc.nist.gov/pubs/sp/800/226/final) — how to train with DP, and how to judge someone else's claim.
- Linking and rebuilding: [Sweeney (2000)](https://dataprivacylab.org/projects/identifiability/paper1.pdf), [Narayanan and Shmatikov (2008)](https://arxiv.org/abs/cs/0610105), [Abowd et al. (2023)](https://arxiv.org/abs/2312.11283).
- Membership: [Carlini et al. (2022)](https://arxiv.org/abs/2112.03570) for the method; [Meeus et al. (2024)](https://arxiv.org/abs/2406.17975) and [Hayes et al. (2025)](https://arxiv.org/abs/2505.18773) before trusting a result on LLMs.
- Memorization: [Carlini et al. (2021)](https://arxiv.org/abs/2012.07805), [Carlini et al. (2023)](https://arxiv.org/abs/2202.07646), [Cooper et al. (2025)](https://arxiv.org/abs/2505.12546), [Ahmed et al. (2026)](https://arxiv.org/abs/2601.02671), [Feldman (2020)](https://arxiv.org/abs/1906.05271), [Lee et al. (2022)](https://arxiv.org/abs/2107.06499).
- Private training: [Abadi et al. (2016)](https://arxiv.org/abs/1607.00133), [De et al. (2022)](https://arxiv.org/abs/2204.13650), [Bagdasaryan et al. (2019)](https://arxiv.org/abs/1905.12101), and the [VaultGemma blog post](https://research.google/blog/vaultgemma-the-worlds-most-capable-differentially-private-llm/).
- Federated learning: [McMahan et al. (2017)](https://arxiv.org/abs/1602.05629), [Geiping et al. (2020)](https://arxiv.org/abs/2003.14053), [Xu et al. (2023)](https://arxiv.org/abs/2305.18465).
- Unlearning: [Cooper et al. (2024)](https://arxiv.org/abs/2412.06966), [Zhang et al. (2025)](https://arxiv.org/abs/2410.16454).
- Using LLMs: [Staab et al. (2024)](https://arxiv.org/abs/2310.07298), [Qi et al. (2024)](https://arxiv.org/abs/2402.17840), OpenAI's [API data controls](https://platform.openai.com/docs/guides/your-data) and its page on [the 2025 court order](https://openai.com/index/response-to-nyt-data-demands/).
