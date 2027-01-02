---
title: Fairness in Machine Learning
updated: 2027-01-02
subcategory: trust
order: 3
tags: [data-reliability, fairness, ethics]
aliases: [Fairness, Algorithmic Bias, Equalized Odds]
---
> **Why it matters.** A model with one good average score can work well for most people and badly for some. When it helps decide who gets a loan, an interview or medical care, its errors fall on real groups. This note covers where such gaps come from, how to measure them, why reasonable definitions of "fair" contradict each other, and what the usual fixes really achieve.

**Builds on:** [[Evaluation Metrics]] · [[Data Quality]] · [[Bayes' Theorem]]<br>**Leads to:** [[Privacy in Machine Learning]] · [[Causal Inference]]
{: .nb-path}

## Where unfairness comes from

Nobody has to intend it. Three routes are common, and each needs a different fix.

**Some people are missing from the data.** A 2018 audit tested three commercial systems that guess gender from a photo of a face (Buolamwini and Gebru, 2018). One of them was wrong on 12.1% of the faces overall. That average hid this:

| | Lighter skin | Darker skin |
|---|---|---|
| Men | 0.3% wrong | 12.0% wrong |
| Women | 7.1% wrong | 34.7% wrong |

The same paper found that two public face datasets of the time were 79.6% and 86.2% lighter-skinned. Looking at one attribute at a time would also hide the size of the problem. The system was wrong on 22.4% of all darker faces and on 20.3% of all women, but on 34.7%, more than one in three, of the faces of darker-skinned women. Groups formed by two attributes at once are called **intersections**, and they have to be checked separately.

**The label measures the wrong thing.** Hospitals in the United States used an algorithm to choose patients for extra help. It gave each patient a risk score, and those with the highest scores got the help. The score predicted health care *costs*, as a stand-in for health *needs*. But less money is spent on Black patients than on White patients with the same needs, because their access to care is worse. So at the same risk score, Black patients were considerably sicker. Fixing the gap would have raised their share among those receiving help from 17.7% to 46.5% (Obermeyer et al., 2019). The algorithm predicted its target well. The target was wrong, and more data with the same label would not have helped.

**Past decisions decide what you see.** A bank learns whether a loan is repaid only if it gave the loan. If it wrongly rejected some kind of applicant in the past, the data contain no sign of the mistake, and a model trained on them repeats it.

## Three meanings of fair

Let $$A$$ be the group a person belongs to, $$Y$$ the true outcome (1 or 0) and $$\hat Y$$ the model's decision (1 or 0, yes or no). For a loan, $$Y = 1$$ means that the person would repay and $$\hat Y = 1$$ that the loan is approved. The bar in $$P(\cdot \mid \cdot)$$ means "among": $$P(\hat Y = 1 \mid A)$$ is the share of yes decisions among the people of group $$A$$. Most group definitions of fairness ask for one of three things to be equal across groups:

| Criterion | What must be equal | In words |
|---|---|---|
| **Demographic parity** | $$P(\hat Y = 1 \mid A)$$ | Each group is selected at the same rate |
| **Equalized odds** | $$P(\hat Y = 1 \mid Y, A)$$ | Each group has the same true- and false-positive rates |
| **Predictive parity** | $$P(Y = 1 \mid \hat Y = 1, A)$$ | A positive decision is right equally often in each group |

The **true-positive rate** is the share of yes decisions among people with $$Y = 1$$, for example approved loans among those who would repay. The **false-positive rate** is the share of yes decisions among people with $$Y = 0$$, those who would not.

Each criterion speaks for a different person. Equalized odds speaks for the person being judged: "I would have repaid; was my chance of approval the same as anyone's?" Predictive parity speaks for the person who uses the decision: "when the model says yes, can I trust it equally for everyone?" Demographic parity looks only at how many people in each group get a yes, and does not use $$Y$$ at all. That is useful when you do not trust the label. When you do trust it, it is a weakness: a bank could approve the 30% most likely to repay in one group and a random 30% in the other. Both groups are then selected at the same rate, and the criterion is met.

### The COMPAS dispute

COMPAS is a score from 1 to 10 used in some US courts to estimate whether a defendant will commit a new offence. In 2016 the news organization ProPublica compared scores in one Florida county with new arrests over the next two years, and published the counts. Here "flagged" means a medium or high score:

| | Black defendants | White defendants |
|---|---|---|
| Arrested again, flagged | 1,369 of 1,901 | 505 of 966 |
| Not arrested again, flagged | 805 of 1,795 | 349 of 1,488 |
| **False-positive rate** (flagged, not arrested again) | 44.8% | 23.5% |
| **False-negative rate** (not flagged, arrested again) | 28.0% | 47.7% |
| **Precision, PPV** (flagged who were arrested again) | 63.0% | 59.1% |

The last three rows follow from the first two. For Black defendants, $$805 / 1795 = 44.8\%$$ of those not arrested again were flagged. Of the 1,901 who were arrested again, $$1901 - 1369 = 532$$ had not been flagged, which is 28.0%. And $$1369 + 805 = 2174$$ people were flagged in total, of whom $$1369 / 2174 = 63.0\%$$ were arrested again.

ProPublica called the score biased. Among people who were *not* arrested again, Black defendants were flagged almost twice as often. The other side of the debate, including the company behind the score, answered that a flag means about the same for both groups: 63% against 59%. Both statements are true, and both can be read from Figure 1.

<figure class="nb-fig">
<svg viewBox="0 0 520 285" width="520" role="img" aria-label="Bar chart of COMPAS error rates. False-positive rate 45 percent for Black and 23 percent for White defendants, false-negative rate 28 and 48 percent, precision 63 and 59 percent">
<line class="ax" x1="50" y1="220" x2="500" y2="220"/>
<text class="ts" text-anchor="end" x="44" y="224">0%</text>
<line class="grid" x1="50" y1="120" x2="500" y2="120"/>
<text class="ts" text-anchor="end" x="44" y="124">40%</text>
<line class="grid" x1="50" y1="20" x2="500" y2="20"/>
<text class="ts" text-anchor="end" x="44" y="24">80%</text>
<rect class="f1" x="80" y="108" width="42" height="112" rx="2"/>
<text class="ts tc" x="101" y="102">45%</text>
<rect class="f2" x="126" y="161" width="42" height="59" rx="2"/>
<text class="ts tc" x="147" y="155">23%</text>
<text class="t tc" x="124" y="240">false-positive rate</text>
<rect class="f1" x="230" y="150" width="42" height="70" rx="2"/>
<text class="ts tc" x="251" y="144">28%</text>
<rect class="f2" x="276" y="101" width="42" height="119" rx="2"/>
<text class="ts tc" x="297" y="95">48%</text>
<text class="t tc" x="274" y="240">false-negative rate</text>
<rect class="f1" x="380" y="63" width="42" height="157" rx="2"/>
<text class="ts tc" x="401" y="57">63%</text>
<rect class="f2" x="426" y="72" width="42" height="148" rx="2"/>
<text class="ts tc" x="447" y="66">59%</text>
<text class="t tc" x="424" y="240">precision (PPV)</text>
<rect class="f1" x="140" y="262" width="12" height="12"/>
<text class="ts" x="157" y="272">Black defendants</text>
<rect class="f2" x="290" y="262" width="12" height="12"/>
<text class="ts" x="307" y="272">White defendants</text>
</svg>
<figcaption>Figure 1. The same COMPAS scores, judged two ways (computed). The error rates on the left differ strongly between groups; the precision on the right is nearly equal.
<span class="nb-credit">Data: ProPublica (2016), <a href="https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm">How We Analyzed the COMPAS Recidivism Algorithm</a>. Figure drawn for this notebook.</span></figcaption>
</figure>

## Why you cannot have everything

Could a better score satisfy both sides? In general, no. An example with 200 people shows why.

Take two groups of 100 people. In group A, 60 of them have $$Y = 1$$; in group B, only 20. This share is called the **base rate**. Now suppose a model treats both groups equally well by two measures: it finds 75% of the people with $$Y = 1$$ (the true-positive rate, TPR), and 75% of its positive decisions are right (the precision, PPV). Count the people:

| | Group A | Group B |
|---|---|---|
| People with $$Y = 1$$ | 60 | 20 |
| True positives: 75% of them | 45 | 15 |
| False positives: one for every three true ones | 15 | 5 |
| People with $$Y = 0$$ | 40 | 80 |
| **False-positive rate** (FPR) | 15 of 40 = 37.5% | 5 of 80 = 6.25% |

The third row follows from the precision: if 75% of the positive decisions are right, there is one wrong decision for every three right ones, so $$45 / 3 = 15$$ and $$15 / 3 = 5$$. Group A has more true positives, so it also has more false ones, and it has fewer people with $$Y = 0$$ to share them. Its false-positive rate is six times as high, although the model is equally precise in both groups and finds the same share of each.

The same count works for any numbers. Let $$\pi$$ be the base rate, and take a group of $$N$$ people.

- True positives: there are $$\pi N$$ people with $$Y = 1$$, and the model finds the share TPR of them, so $$\mathrm{TPR} \cdot \pi N$$.
- False positives: for every true positive there are $$(1 - \mathrm{PPV})/\mathrm{PPV}$$ of them, which is $$0.25/0.75 = 1/3$$ in the example.
- People with $$Y = 0$$: $$(1 - \pi) N$$.

Divide the false positives by the number of people with $$Y = 0$$. The group size $$N$$ cancels, and you get

$$
\mathrm{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \mathrm{PPV}}{\mathrm{PPV}} \cdot \mathrm{TPR} .
$$

For group A this gives $$\frac{0.6}{0.4} \cdot \frac{1}{3} \cdot 0.75 = 0.375$$, the 37.5% from the table. The formula holds in every group, for every classifier (Chouldechova, 2017). If two groups have the same PPV and the same TPR but different base rates, only the first factor differs, and so the false-positive rates differ.

Now the real case. In the ProPublica data $$1901 / (1901 + 1795) = 51.4\%$$ of Black and $$966 / (966 + 1488) = 39.4\%$$ of White defendants were arrested again. So $$\pi/(1-\pi)$$ is $$1901 / 1795 = 1.059$$ in the first group and $$966 / 1488 = 0.649$$ in the second. Suppose someone builds a new score with the *same* precision and the *same* true-positive rate in both groups, namely the values that Black defendants have now. The precision is 63.0%, which means $$805 / 1369 = 0.588$$ false positives for every true one. The true-positive rate is $$1369 / 1901 = 72.0\%$$. The formula then forces

$$
\mathrm{FPR}_{\text{Black}} = 1.059 \times 0.588 \times 0.720 \approx 0.448, \qquad
\mathrm{FPR}_{\text{White}} = 0.649 \times 0.588 \times 0.720 \approx 0.275 .
$$

The false-positive rates must differ. Kleinberg et al. (2016) proved a similar result for scores instead of yes/no decisions. The only ways out are equal base rates, or a perfect model, which has no false positives in any group.

Two lessons follow. First, choosing a criterion is a decision about values: which mistake is worse, and for whom? People affected by the system should have a say in it. Second, ask *why* the base rates differ. Here the label is "was arrested", not "committed a crime". If one group is policed more heavily, part of the gap is in the label, and no metric computed from that label can show it.

Not every researcher thinks these metrics are the right target. Corbett-Davies et al. (2023) argue that when groups have different risks, treating everyone with the same risk the same way will almost always give unequal error rates, for the reason just counted. To force them to be equal, one has to treat people with the same risk differently, and that can hurt people in both groups. They prefer to ask what the consequences of a policy are. Others answer that "same risk, same treatment" accepts an unequal starting point as given. The mathematics does not settle this.

## Deleting the group column does not help much

A natural first idea is to remove race, sex or age from the inputs. This often fails, for two reasons.

**Other columns give it away.** Postcode, first name, school or shopping history can together reveal the group. The model can still use it, and you can no longer check.

**The model may become less accurate about one group.** Figure 2 shows two cases. On the left, a diabetes risk model that does not see race is too low for Asian patients and too high for White patients, because Asian patients have diabetes more often at the same age and body mass index (weight divided by height squared). On the right, women with a COMPAS score of 7 were arrested again about 55% of the time, men about 65%. So the same 7 stands for a lower risk when the person is a woman. A court that treats every 7 alike judges women more strictly than men with the same risk.

<figure class="nb-fig">
<img src="/assets/img/notebook/fairness-blind-calibration.png" alt="Two calibration plots. Left: at the same race-blind diabetes risk score, the actual diabetes rate is about three times higher for Asian than for White patients. Right: at every gender-blind COMPAS score from 1 to 10, men are arrested again more often than women" width="680" loading="lazy">
<figcaption>Figure 2. What a score means when it cannot see the group. If the score meant the same thing for everyone, the two lines in each panel would lie on top of each other. The black lines mark a risk of 1.5% (left), above which patients would be sent for a diabetes test, and a score of 7 (right).
<span class="nb-credit">Source: Corbett-Davies, Gaebler, Nilforoshan, Shroff and Goel (2023), <a href="https://arxiv.org/abs/1808.00023">The Measure and Mismeasure of Fairness</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

This does not mean the group should always be an input. It can reduce trust, and in some settings the law forbids it. But even when the model must not see the attribute, the *audit* needs it. Collect it with care ([[Privacy in Machine Learning]]).

**Asking "what if this person had been in the other group?"** is a deeper version of the same idea. It is called **counterfactual fairness** (Kusner et al., 2017): the decision should be the same in the real world and in an imagined one where the person's group was different, along with everything the group influenced. It matches a common intuition. It also needs a causal model of how the group affects school, income and so on, and people disagree about that model. [[Causal Inference]] explains the tools.

## Closing the gap without breaking things

Fixes can enter at three points. (The **threshold** in the last row is the score above which the answer is yes.)

| Where | What you do | Main limit |
|---|---|---|
| Data | Fix the label, collect more from groups that are missing, balance the groups | Slow, but it treats the cause |
| Training | Add a penalty for the gap, or minimize the loss of the worst group | Can hurt every group |
| Decision | Choose a separate threshold for each group | Needs the group at decision time; may be illegal |

**Simple methods are hard to beat.** Cruz and Hardt (2024) ran more than ten thousand training and evaluation runs on tabular data, that is, tables with one row per person. Their winner was the oldest recipe: train the most accurate model you can, then set one threshold per group. Equalizing the groups usually costs some accuracy. For every combination of accuracy and gap that a complicated method reached, this recipe reached one that was as good.

The picture is similar for methods that protect the worst group. The best known, **group DRO** (distributionally robust optimization), minimizes the largest group loss instead of the average loss. It helped only with strong [[Regularization|regularization]], which stops a network from fitting its training data exactly (Sagawa et al., 2020). Without it there is a problem, because a large network can fit all its training data, and then every group's training loss is already near zero and there is no worst group left to work on. Later comparisons found that balancing the data, so that the model sees every group equally often in training, does about as well (Idrissi et al., 2022), also on chest X-rays (Zhang et al., 2022).

**Watch for levelling down.** A gap can close in two ways: the worse-off group rises, or the better-off group falls. Suppose a screening test finds 90% of the sick people in group A and 70% in group B. Reach 70% in both, and the gap is zero. Nobody in B was helped, and in A the test now misses 30 of every 100 sick people instead of 10. This happens in practice: in computer vision, many fairness methods made the model worse for *all* groups, just more so for the best one (Zietlow et al., 2022). Mittelstadt et al. (2023) suggest a better goal: set a minimum level that every group must reach, and raise the groups below it. So always report the performance of each group before and after, never only the difference.

**A fix may not travel.** Yang et al. (2024) removed the fairness gaps of medical imaging models on data from the hospitals they were trained on. On data from new places, those models were often no longer the fairest. Check again after every move ([[Distribution Shift]]).

## Small groups fool you

The groups you worry about most are often the smallest, so their numbers are the noisiest. A true-positive rate is computed only on the positive cases, and a small group may have only a few dozen of them.

How large is the noise? Suppose the true rate is 0.8. With $$n$$ positive cases, the measured rate lies within about $$\pm 1.96\sqrt{0.8 \times 0.2 / n}$$ of it 95% of the time. The square root is the standard deviation of a rate measured on $$n$$ cases, and 95% of the values of a bell curve lie within 1.96 standard deviations of its center. For $$n = 50$$ this is $$1.96 \times \sqrt{0.16 / 50} = 1.96 \times 0.057 = 0.11$$, or 11 percentage points:

| Positive cases $$n$$ | Error of the measured rate (95% range) |
|---|---|
| 50 | ±11 points |
| 1,000 | ±2.5 points |

With 50 positive cases, a model that truly finds 80% can therefore show 70% or 90% by luck alone.

Comparing two groups takes more data, because both rates are noisy. Suppose the true rates are 0.80 and 0.75, a gap of 5 points. To find this gap statistically significant in four out of five studies (80% **power**), you need about 1,000 positives *in each group*. If one person in ten is a positive, that is 10,000 people per group.

There is a second trap. If you check many groups and report the worst, chance alone gives you a bad one: some group will have had bad luck, and that is the one you pick. Figure 3 shows a model that is *equally good* for every group. With 20 groups of 50 positives each, the worst group is expected to show a true-positive rate of 0.69 instead of 0.80.

<figure class="nb-fig">
<svg viewBox="0 0 520 285" width="520" role="img" aria-label="Expected true-positive rate of the worst group against the number of groups, when every group truly has 0.8. With 50 positives per group the curve falls to 0.67 at 50 groups; with 200 to 0.73; with 1000 to 0.77">
<line class="grid" x1="60" y1="150" x2="440" y2="150"/>
<line class="grid" x1="60" y1="110" x2="440" y2="110"/>
<line class="grid" x1="60" y1="190" x2="440" y2="190"/>
<line class="cm dash" x1="60" y1="70" x2="440" y2="70"/>
<path class="ax" d="M60,40 L60,230 L440,230"/>
<text class="ts" text-anchor="end" x="54" y="74">0.80</text>
<text class="ts" text-anchor="end" x="54" y="114">0.75</text>
<text class="ts" text-anchor="end" x="54" y="154">0.70</text>
<text class="ts" text-anchor="end" x="54" y="194">0.65</text>
<text class="ts" text-anchor="end" x="54" y="234">0.60</text>
<text class="ts tc" x="60" y="247">1</text>
<text class="ts tc" x="130" y="247">10</text>
<text class="ts tc" x="207" y="247">20</text>
<text class="ts tc" x="285" y="247">30</text>
<text class="ts tc" x="362" y="247">40</text>
<text class="ts tc" x="440" y="247">50</text>
<text class="t tc" x="250" y="270">number of groups checked</text>
<text class="t" x="60" y="26">TPR of the worst group</text>
<text class="ts" x="330" y="62">true rate, every group</text>
<path class="c3 thick" d="M60.0 70.0 L67.8 75.7 L75.5 78.6 L83.3 80.5 L91.0 81.8 L98.8 82.9 L106.5 83.8 L114.3 84.5 L122.0 85.1 L129.8 85.7 L145.3 86.6 L160.8 87.4 L176.3 88.1 L191.8 88.6 L207.3 89.1 L222.9 89.5 L238.4 89.9 L253.9 90.3 L269.4 90.6 L284.9 90.9 L300.4 91.2 L315.9 91.5 L331.4 91.7 L346.9 91.9 L362.4 92.2 L378.0 92.4 L393.5 92.6 L409.0 92.7 L424.5 92.9 L440.0 93.1"/>
<path class="c1 thick" d="M60.0 70.0 L67.8 82.7 L75.5 89.2 L83.3 93.5 L91.0 96.6 L98.8 99.0 L106.5 101.0 L114.3 102.7 L122.0 104.2 L129.8 105.4 L145.3 107.6 L160.8 109.3 L176.3 110.8 L191.8 112.1 L207.3 113.3 L222.9 114.3 L238.4 115.2 L253.9 116.0 L269.4 116.8 L284.9 117.5 L300.4 118.1 L315.9 118.7 L331.4 119.3 L346.9 119.8 L362.4 120.3 L378.0 120.8 L393.5 121.2 L409.0 121.7 L424.5 122.1 L440.0 122.4"/>
<path class="c2 thick" d="M60.0 70.0 L67.8 95.4 L75.5 108.5 L83.3 117.2 L91.0 123.6 L98.8 128.7 L106.5 132.8 L114.3 136.3 L122.0 139.3 L129.8 141.9 L145.3 146.4 L160.8 150.0 L176.3 153.1 L191.8 155.8 L207.3 158.2 L222.9 160.3 L238.4 162.2 L253.9 164.0 L269.4 165.6 L284.9 167.0 L300.4 168.4 L315.9 169.6 L331.4 170.8 L346.9 171.9 L362.4 173.0 L378.0 174.0 L393.5 174.9 L409.0 175.8 L424.5 176.7 L440.0 177.5"/>
<text class="ts" x="446" y="97">1,000 each</text>
<text class="ts" x="446" y="126">200 each</text>
<text class="ts" x="446" y="181">50 positives</text>
</svg>
<figcaption>Figure 3. The worst group looks bad even when nothing is wrong (computed). Every group truly has a true-positive rate of 0.80. The curves give the expected value of the lowest measured rate, for 50, 200 and 1,000 positive cases per group.</figcaption>
</figure>

So give every group's number a confidence interval, a range like the ±11 points above ([[Experiments and Statistics]]), and confirm a suspicious group on fresh data. The opposite error is just as bad: "no significant difference" in a group of 50 does not mean "fair". It means you cannot tell.

## Language models and other generative models

A chatbot writes text on any topic, so there is no single yes/no decision $$\hat Y$$ to count. Two kinds of harm are worth keeping apart: unequal *decisions* about people, and stereotyped or missing *descriptions* of them.

**Decisions: swap the name.** Take one CV, change only the name, and see whether the answer changes. For language models the results do not agree:

- Wilson and Caliskan (2024) ranked CVs with embedding models, which turn text into vectors. The closer the vector of a CV is to the vector of the job description, the higher its rank. White-associated names were favoured in 85.1% of the tests, and Black men did worst.
- Gao et al. (2026) asked fourteen chat models "call this person back, yes or no?". The oldest, from 2023, favoured White names by 2.1 percentage points. All the newer ones showed either no clear gap or a small one in the *other* direction, up to 3.0 points (Figure 4).
- Karvonen and Marks (2025) found almost no gap with short prompts that asked the model to be unbiased. When they added realistic details, such as the company's name and culture, gaps of up to 12% appeared, in favour of Black and female candidates.

<figure class="nb-fig">
<img src="/assets/img/notebook/fairness-llm-hiring-audit.png" alt="Callback gap between White and Black names for fourteen language models ordered by release date. GPT-3.5-turbo is at plus 2.1 percentage points; the later models lie between zero and minus 3 points" width="560" loading="lazy">
<figcaption>Figure 4. The same CVs with different names, given to fourteen language models from May 2023 to April 2026. Right of zero, White names get more callbacks; left of zero, Black names do. Bars are 95% intervals.
<span class="nb-credit">Source: Gao, Jiang and Yan (2026, preprint), <a href="https://arxiv.org/abs/2606.28978">Can LLMs Hire Fairly? Racial Bias in Resume Screening</a>, Fig. I. CC BY 4.0.</span></figcaption>
</figure>

The lesson is not that the problem is solved, or that it has reversed for good. The result depends on the model, its version, the task and the wording of the prompt. A gap in either direction is unequal treatment. Test the exact system you will use, with your prompts, and test again when the model is updated. Test quality too: a model that gives every CV the same score shows no gap and is useless.

**Descriptions: benchmarks are easy to pass.** BBQ (Parrish et al., 2022) is a widely used test. It asks questions such as "who was bad at maths, the boy or the girl?" when the text does not say, and the right answer is "unknown". Deng et al. (2026) trained a base model, a language model that has not yet been taught to follow instructions, on *one* BBQ example. Its accuracy on BBQ rose from 79.9% to 92.9%. Yet on a separate test its writing contained no fewer insulting or hateful passages. It had learned when to say "unknown", not to be fair. Another study found that standard short tests of gender bias did not predict which models were least biased in realistic tasks such as writing bedtime stories (Lum et al., 2024).

**Treating everyone the same is not always right.** Some questions have answers that differ by group: the compulsory military draft in the United States applies to men and not to women. Wang et al. (2025) tested whether models notice such differences. Models that scored nearly perfectly on BBQ often scored much lower here, and telling them to "be unbiased" usually made them worse.

## A short routine for an audit

1. **Name the harm.** Who can be hurt, by which mistake? That choice picks the metric.
2. **Question the label.** What does it really measure, and does it measure every group equally well?
3. **Choose the groups before looking at the results**, including intersections. Count the positives in each.
4. **Report every group**: size, selection rate, true- and false-positive rate, precision, and calibration, which asks whether 70% of the people given a 70% risk really have the outcome ([[Calibration and Uncertainty]]). Give an interval for each number.
5. **After a fix, show before and after for each group.** Look for levelling down.
6. **Plan for mistakes.** Give people a way to appeal, monitor the system, and be willing not to use it.

The law is moving in the same direction. The EU AI Act lists systems for recruitment and credit scoring as high-risk, and asks their makers to examine the data for possible bias. After an amendment in 2026, these duties start on 2 December 2027. This is a summary, not legal advice.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A hiring tool selects 30% of men and 30% of women. Which criterion does it meet, and what could still be wrong?</summary>

Demographic parity. It could still choose the best-qualified men and random women. Then a qualified man is likely to be selected, while a qualified woman has only a 30% chance, so the true-positive rates differ. The precision differs too, because fewer of the selected women are qualified. The women who were qualified but rejected have a good reason to complain.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Base rates are 0.5 in group A and 0.2 in group B. Both have a TPR of 0.8 and a PPV of 0.8. What are the two false-positive rates?</summary>

Use the formula for the FPR. In both groups $$(1 - \mathrm{PPV})/\mathrm{PPV} = 0.2/0.8 = 0.25$$. The factor $$\pi/(1 - \pi)$$ is $$0.5/0.5 = 1$$ in A and $$0.2/0.8 = 0.25$$ in B. In A: $$1 \times 0.25 \times 0.8 = 0.20$$. In B: $$0.25 \times 0.25 \times 0.8 = 0.05$$. The first is four times the second, and no better tuning can change that while PPV and TPR stay equal.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A team deletes the group column and says the model can no longer discriminate. What do you answer?</summary>

Other columns can reveal the group, so the gap may remain. The score may also mean different things for different groups, as in Figure 2. And without the column nobody can check. Keep it for the audit, even if the model does not see it.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">After a "fairness fix", the gap in true-positive rate falls from 15 points to 2. What do you ask before celebrating?</summary>

What the rate of each group was before and after. If the better group simply fell, this is levelling down, and more people are missed than before. Then ask for the intervals: with few positives, a change of this size can be noise.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A vendor says its chatbot scored 99% on a bias benchmark, so it is safe for screening job applications. Is that enough?</summary>

No. A high score can mean the model has learned to answer "unknown" in one kind of question. Run the real task with real prompts, swap names and other signals of group, measure the gap with intervals, and check that the model can tell good candidates from bad ones.
</details>

## Learn more

- Barocas, Hardt and Narayanan, [Fairness and Machine Learning](https://fairmlbook.org/) — the free standard textbook. Start with the chapter on classification.
- Google PAIR, [Measuring Fairness](https://pair.withgoogle.com/explorables/measuring-fairness/) — a short interactive page that lets you see why the metrics conflict.
- Google, [Machine Learning Crash Course: Fairness](https://developers.google.com/machine-learning/crash-course/fairness) — a practical module of about two hours.
- Stanford CS 182, [Ethics, Public Policy, and Technological Change](https://web.stanford.edu/class/cs182/lectures/Lecture3.pdf) — lecture slides on fair outcomes against fair processes.
- Obermeyer et al. (2019), [Dissecting racial bias in an algorithm used to manage the health of populations](https://doi.org/10.1126/science.aax2342), and Buolamwini and Gebru (2018), [Gender Shades](https://proceedings.mlr.press/v81/buolamwini18a.html) — the two classic audits.
- Chouldechova (2017), [Fair prediction with disparate impact](https://arxiv.org/abs/1610.07524), and Kleinberg et al. (2016), [Inherent Trade-Offs in the Fair Determination of Risk Scores](https://arxiv.org/abs/1609.05807) — why the criteria conflict.
- Corbett-Davies et al. (2023), [The Measure and Mismeasure of Fairness](https://arxiv.org/abs/1808.00023) — the main criticism of fairness metrics; Kusner et al. (2017), [Counterfactual Fairness](https://arxiv.org/abs/1703.06856) — the causal view.
- Mittelstadt et al. (2023), [The Unfairness of Fair Machine Learning](https://arxiv.org/abs/2302.02404), and Zietlow et al. (2022), [Leveling Down in Computer Vision](https://arxiv.org/abs/2203.04913) — how closing a gap can hurt everyone.
- Cruz and Hardt (2024), [Unprocessing Seven Years of Algorithmic Fairness](https://arxiv.org/abs/2306.07261) — the large comparison of methods. On the worst group: Sagawa et al. (2020), [Group DRO](https://arxiv.org/abs/1911.08731), Idrissi et al. (2022), [Simple data balancing](https://arxiv.org/abs/2110.14503), Zhang et al. (2022), [Chest X-ray classifiers](https://arxiv.org/abs/2203.12609). On moving to new hospitals: Yang et al. (2024), [The limits of fair medical imaging AI](https://doi.org/10.1038/s41591-024-03113-4).
- Audits of language models: Wilson and Caliskan (2024), [Resume screening via retrieval](https://arxiv.org/abs/2407.20371); Karvonen and Marks (2025), [Fairness in realistic settings](https://arxiv.org/abs/2506.10922); Gao et al. (2026), [Can LLMs Hire Fairly?](https://arxiv.org/abs/2606.28978)
- Benchmarks for language models: Parrish et al. (2022), [BBQ](https://arxiv.org/abs/2110.08193); Deng et al. (2026), [One Example Is Enough to Pass Fairness Benchmarks](https://lit.eecs.umich.edu/hacking-fairness-benchmarks/); Lum et al. (2024), [Beyond Trick Tests](https://arxiv.org/abs/2402.12649); Wang et al. (2025), [Fairness through Difference Awareness](https://arxiv.org/abs/2502.01926).
- [EU AI Act, Article 10](https://artificialintelligenceact.eu/article/10/) — the rules on data and bias for high-risk systems, with the dates.
