---
title: Causal Inference
updated: 2027-01-02
order: 7
tags: [probability, statistics, causality]
aliases: [Causality, Confounding, A/B Testing, Randomized Experiments]
---

> **Why it matters.** A predictive model answers "what usually goes together?". Most decisions need "what happens if I change this?". The two can differ so much that a drug looks protective in one analysis and harmful in another. To answer the second question you need to compare groups that were alike before the change. Collecting more data is not enough if the groups differ.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]] · [[Bayes' Theorem]]<br>**Leads to:** [[Experiments and Statistics]] · [[Evaluating Prediction Models in Practice]] · [[Fairness in Machine Learning]]
{: .nb-path}

## The same data can give two answers

Two groups of people can differ in many ways besides the treatment they received. If you simply compare them, you may measure those other differences instead, however much data you have. Here is a real case where that happened.

Does hormone therapy after menopause protect the heart? Large observational studies, which only record what people choose to do, said yes. One of them was the Nurses' Health Study. It compared women currently on the therapy with women who had never used it. The result is given as a **hazard ratio**: the rate at which new cases appear in one group divided by the rate in the other, so 1 means no difference. For coronary heart disease it was 0.68, a 32% lower rate with the therapy. Then came a trial, the Women's Health Initiative. It decided at random who got the therapy and who got a placebo, a pill without any active substance. In its first two years the hazard ratio was 1.68: a 68% higher rate of heart disease, not a lower one.

The usual explanation is that women who chose the therapy were healthier to begin with. Hernán et al. (2008) tested another one. They took the *same* observational data and analysed it like a trial, comparing women who had just *started* therapy with similar women who had not. Most of the contradiction went away (Figure 1).

<figure class="nb-fig">
<svg viewBox="0 0 660 270" width="660" role="img" aria-label="Forest plot of five hazard ratios for coronary heart disease under hormone therapy: published cohort 0.68, trial first two years 1.68, cohort analysed as a trial first two years 1.42, trial eight years 1.24, cohort as a trial eight years 1.00">
<line class="grid" x1="262.0" y1="24" x2="262.0" y2="228"/>
<text class="ts tc" x="262" y="244">0.5</text>
<line class="grid" x1="334.1" y1="24" x2="334.1" y2="228"/>
<text class="ts tc" x="334.1" y="244">0.75</text>
<line class="cm dash" x1="385.3" y1="24" x2="385.3" y2="228"/>
<text class="ts tc" x="385.3" y="244">1</text>
<line class="grid" x1="457.4" y1="24" x2="457.4" y2="228"/>
<text class="ts tc" x="457.4" y="244">1.5</text>
<line class="grid" x1="508.6" y1="24" x2="508.6" y2="228"/>
<text class="ts tc" x="508.6" y="244">2</text>
<line class="grid" x1="548.3" y1="24" x2="548.3" y2="228"/>
<text class="ts tc" x="548.3" y="244">2.5</text>
<line class="ax" x1="262.0" y1="228" x2="562.0" y2="228"/>
<text class="ts tc" x="323.7" y="16">less heart disease</text>
<text class="ts tc" x="473.7" y="16">more heart disease</text>
<text class="t" x="4" y="44">Cohort, as published</text>
<text class="ts" x="4" y="58">current users vs never users</text>
<line class="c2 thick" x1="279.0" y1="44" x2="352.2" y2="44"/><circle class="f2" cx="316.7" cy="44" r="5"/>
<text class="t" x="576" y="48">0.68</text>
<text class="t" x="4" y="84">Trial, first 2 years</text>
<text class="ts" x="4" y="98">randomized (WHI)</text>
<line class="c1 thick" x1="410.2" y1="84" x2="544.7" y2="84"/><circle class="f1" cx="477.6" cy="84" r="5"/>
<text class="t" x="576" y="88">1.68</text>
<text class="t" x="4" y="124">Cohort as a trial, first 2 years</text>
<text class="ts" x="4" y="138">starters vs non-starters</text>
<line class="c3 thick" x1="370.5" y1="124" x2="525.6" y2="124"/><circle class="f3" cx="447.7" cy="124" r="5"/>
<text class="t" x="576" y="128">1.42</text>
<text class="t" x="4" y="164">Trial, 8 years</text>
<text class="ts" x="4" y="178">randomized (WHI)</text>
<line class="c1 thick" x1="379.9" y1="164" x2="468.9" y2="164"/><circle class="f1" cx="423.6" cy="164" r="5"/>
<text class="t" x="576" y="168">1.24</text>
<text class="t" x="4" y="204">Cohort as a trial, 8 years</text>
<text class="ts" x="4" y="218">starters vs non-starters</text>
<line class="c3 thick" x1="341.1" y1="204" x2="429.2" y2="204"/><circle class="f3" cx="385.3" cy="204" r="5"/>
<text class="t" x="576" y="208">1.00</text>
<text class="t tc" x="412" y="264">hazard ratio (log scale)</text>
</svg>
<figcaption>Figure 1. Hormone therapy and coronary heart disease: hazard ratios with 95% confidence intervals. The interval shows how uncertain the estimate is: if the study were repeated many times, about 95% of such intervals would contain the true value of what it measures. A hazard ratio of 1 means no difference; below 1 means less heart disease with the therapy. Orange: the observational study as published. Blue: the randomized trial. Green: the same observational data, analysed like the trial.
<span class="nb-credit">Data: Hernán et al. (2008), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3731075/">Observational Studies Analyzed Like Randomized Experiments</a>. Figure drawn for this notebook.</span></figcaption>
</figure>

The first comparison has this problem. Suppose the therapy raises the risk in the first months. Women who fall ill then may stop the therapy, so they are no longer "current users". The women still on it years later are those who had no problem at the start, and the early harm is not counted. Correcting for age, weight or any other variable does not repair this. The comparison has to begin on the day the therapy begins.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/causal-inference.svg" alt="" width="120" height="84">
<div markdown="1">

**A wins twice.** Unequal groups can even reverse an answer. In another study, treatment A works better than B for small kidney stones. It also works better for large ones. Can B still come out ahead when you count all patients together?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="simpson" data-config='{}'></div>
<figcaption>Real numbers from 700 patients. Blue is one stone size and orange the other. Each block is as high as its success rate and as wide as its share of the patients who got that treatment. The green line is the rate for all patients together. Press ▶ to give both treatments the same mix of patients.</figcaption>
</figure>

What to notice:

- **Yes, B can.** At the start B leads, 83% against 78%, although A is higher in both blue and orange.
- **Look at the widths.** A was given mostly to large stones, the hard cases. B got mostly small ones.
- **With the same mix, A leads.** No block changed its height. Only the comparison became fair.

The table behind this figure comes [later in the note](#adjusting-by-hand).

## What an effect is

Let $$T$$ be the **treatment** (1 or 0) and $$Y$$ the outcome. Each person has two **potential outcomes**: $$Y(1)$$ if treated and $$Y(0)$$ if not. The effect on that person is $$Y(1) - Y(0)$$. For example, $$Y$$ can be 1 if the person recovers and 0 if not. We only ever see one of the two outcomes, because the person is either treated or not. So the effect on one person can never be observed. But we can hope to estimate averages over many people, such as the **average treatment effect** $$\mathbb{E}[Y(1) - Y(0)]$$.

A plain comparison of two groups mixes two things: the real effect of the treatment, and the difference that was there before anyone was treated. The second part is called **selection bias**.

Here is an invented example. A hospital gives a new treatment mostly to its sickest patients. Of the treated, 60% recover; of the untreated, 80% recover. The treatment looks harmful. But suppose we could know that only 50% of the treated patients would have recovered without it. Then the difference of $$60 - 80 = -20$$ percentage points splits into two parts:

- **Effect on the treated:** $$60 - 50 = +10$$ points. The treatment helps.
- **Selection bias:** $$50 - 80 = -30$$ points. The treated patients were sicker to begin with.

Together they give $$10 - 30 = -20$$. The same split works in general. In the formula below, $$\mathbb{E}[Y \mid T{=}1]$$ is the average outcome of the treated (60% in the example) and $$\mathbb{E}[Y \mid T{=}0]$$ that of the untreated (80%). Add and subtract $$\mathbb{E}[Y(0) \mid T = 1]$$, the outcome the treated *would have had* without treatment (the 50% in the example):

$$
\underbrace{\mathbb{E}[Y \mid T{=}1] - \mathbb{E}[Y \mid T{=}0]}_{\text{what you see}}
= \underbrace{\mathbb{E}[Y(1) - Y(0) \mid T{=}1]}_{\text{effect on the treated}}
+ \underbrace{\mathbb{E}[Y(0) \mid T{=}1] - \mathbb{E}[Y(0) \mid T{=}0]}_{\text{selection bias}} .
$$

The second term asks: would the two groups have differed even without the treatment? It contains an outcome nobody saw, the recovery of the treated patients without treatment. So data alone cannot show that it is zero. Each method below gives a reason why this term should be zero, or a way to remove it.

### Adjusting by hand

If you know what made the groups different, you can compare like with like. A classic study compared two treatments for kidney stones (Charig et al., 1986): open surgery (A) and a less invasive procedure (B).

| | A | B |
|---|---|---|
| Small stones | 81/87 = **93%** | 234/270 = 87% |
| Large stones | 192/263 = **73%** | 55/80 = 69% |
| All patients | 273/350 = 78% | 289/350 = **83%** |

A is better for small stones and for large stones, yet B looks better overall. This is **Simpson's paradox**. Doctors gave A mostly to the hard cases: 263 of its 350 patients had large stones, against 80 of 350 for B. So the last row compares different patients as well as different treatments. Stone size is a **confounder**: it influences both the choice of treatment and the result.

To correct for it, compute what each treatment would achieve with the same mix of patients. Of all 700 patients, $$87 + 270 = 357$$ had small stones, which is 51%. The other 49% had large ones. Weight the success rates of the table with these shares:

$$
0.51 \times 0.931 + 0.49 \times 0.730 = 0.833 \ \text{(A)}, \qquad
0.51 \times 0.867 + 0.49 \times 0.688 = 0.779 \ \text{(B)} .
$$

A is now ahead by about 5 points. This is **adjustment**: compare within each group, then average the groups with their share in the whole population. It relies on three things.

- **No unmeasured confounding.** Among patients with stones of the same size, the choice of treatment had nothing to do with their chance of recovery. It would be violated if, for example, doctors also gave A more often to older patients, and older patients recover less often. The table does not contain age, so it cannot tell you.
- **Overlap.** Every kind of patient sometimes gets A and sometimes B. If nobody over 85 is ever operated on, the data says nothing about operating on them.
- **A clear treatment that affects only the person who gets it.** "Lose 5 kg" is not one treatment: diet, surgery and illness all lead to it and have different effects on health. And one person's treatment should not change another person's outcome. A vaccine breaks this rule, because it also protects the people around you.

## Which variables to adjust for

"Adjust for everything you have" is common advice, and it is wrong, because adjusting for some variables creates an error that was not there before. To see which ones, draw the variables with an arrow from each cause to what it directly affects, and look at the role of each variable (Figure 2).

<figure class="nb-fig">
<svg viewBox="0 0 540 210" width="540" role="img" aria-label="Three small causal graphs with treatment T and outcome Y. Confounder: Z points to T and to Y. Mediator: T points to Z, Z points to Y. Collider: T and Y both point to Z">
<text class="tb tc" x="80" y="20">Confounder</text>
<text class="ts tc" x="80" y="198">adjust</text>
<line class="ax" x1="44.0" y1="150.0" x2="108.0" y2="150.0"/><path d="M115.0,150.0 L108.0,154.0 L108.0,146.0 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="70.5" y1="92.8" x2="42.3" y2="130.7"/><path d="M38.1,136.4 L39.1,128.3 L45.5,133.1 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="89.5" y1="92.8" x2="117.7" y2="130.7"/><path d="M121.9,136.4 L114.5,133.1 L120.9,128.3 Z" fill="currentColor" fill-opacity="0.7"/>
<circle class="c1" cx="28" cy="150" r="15"/><text class="t tc" x="28" y="154.5">T</text>
<circle class="c1" cx="132" cy="150" r="15"/><text class="t tc" x="132" y="154.5">Y</text>
<circle class="c2" cx="80" cy="80" r="15"/><text class="t tc" x="80" y="84.5">Z</text>
<text class="tb tc" x="270" y="20">Mediator</text>
<text class="ts tc" x="270" y="198">leave alone</text>
<line class="ax" x1="234.0" y1="150.0" x2="298.0" y2="150.0"/><path d="M305.0,150.0 L298.0,154.0 L298.0,146.0 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="227.5" y1="137.2" x2="255.7" y2="99.3"/><path d="M259.9,93.6 L258.9,101.7 L252.5,96.9 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="279.5" y1="92.8" x2="307.7" y2="130.7"/><path d="M311.9,136.4 L304.5,133.1 L310.9,128.3 Z" fill="currentColor" fill-opacity="0.7"/>
<circle class="c1" cx="218" cy="150" r="15"/><text class="t tc" x="218" y="154.5">T</text>
<circle class="c1" cx="322" cy="150" r="15"/><text class="t tc" x="322" y="154.5">Y</text>
<circle class="c2" cx="270" cy="80" r="15"/><text class="t tc" x="270" y="84.5">Z</text>
<text class="tb tc" x="460" y="20">Collider</text>
<text class="ts tc" x="460" y="198">leave alone</text>
<line class="ax" x1="424.0" y1="150.0" x2="488.0" y2="150.0"/><path d="M495.0,150.0 L488.0,154.0 L488.0,146.0 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="417.5" y1="137.2" x2="445.7" y2="99.3"/><path d="M449.9,93.6 L448.9,101.7 L442.5,96.9 Z" fill="currentColor" fill-opacity="0.7"/>
<line class="ax" x1="502.5" y1="137.2" x2="474.3" y2="99.3"/><path d="M470.1,93.6 L477.5,96.9 L471.1,101.7 Z" fill="currentColor" fill-opacity="0.7"/>
<circle class="c1" cx="408" cy="150" r="15"/><text class="t tc" x="408" y="154.5">T</text>
<circle class="c1" cx="512" cy="150" r="15"/><text class="t tc" x="512" y="154.5">Y</text>
<circle class="c2" cx="460" cy="80" r="15"/><text class="t tc" x="460" y="84.5">Z</text>
</svg>
<figcaption>Figure 2. Three roles a third variable Z can play when you want the total effect of the treatment T on the outcome Y (schematic). An arrow means "causes".</figcaption>
</figure>

- **Confounder**, a common cause of $$T$$ and $$Y$$, like stone size above: adjust. Otherwise $$T$$ and $$Y$$ go together partly because of this cause, and not only because $$T$$ affects $$Y$$.
- **Mediator**, a step on the way from $$T$$ to $$Y$$: leave it alone. If a drug works by lowering blood pressure, comparing people with equal blood pressure hides what the drug does.
- **Collider**, a common *effect* of $$T$$ and $$Y$$: leave it alone. Adjusting for it makes $$T$$ and $$Y$$ look related even when they are not.

Here is an example of a collider. Suppose 20% of applicants are strong in maths, 20% are strong in sport, and the two are unrelated. A university admits everyone who is strong in at least one of them. Among admitted students who are weak in sport, all are strong in maths, otherwise they would not have been admitted. Among those strong in sport, still only 20% are. So among the students of this university, being good at sport goes together with being weak in maths, although neither affects the other. The selection alone did this. It can also happen without anyone adjusting. A dataset of hospital patients, for example, contains only people who were ill enough to be admitted.

A practical rule covers most cases: adjust for common causes that were fixed *before* the treatment, and for nothing that comes after it. The data cannot tell you which arrows to draw. They come from knowledge of the subject. Drawing them still helps, because other people can see what you assumed and tell you which arrow is missing.

## Randomize when you can

If a coin decides who is treated, nothing else can influence it. All confounders are balanced on average, including those you never thought of, and the selection bias term is zero on average. The simple difference between the groups is then an unbiased estimate of the average effect. On a website this is called an **A/B test**: a random half of the visitors sees version A and the other half version B. [[Experiments and Statistics]] explains how many people you need. Even with a random split, four things often go wrong.

**Believing every win.** Kohavi et al. (2022) collected the success rates that large companies reported for their tested ideas. The median was about 10%.

Take 1,000 ideas:

1. 100 truly help. A test with the usual 80% **power** detects 80% of the ideas that help, so 80 of them are found.
2. 900 are useless. A standard test gives a false alarm for 5% of useless ideas, half of them in the direction of a win and half in the direction of a loss. So 2.5% of the 900 (about 22) look like wins by luck.
3. So 102 wins are announced, and 22 of them, more than one in five, are false.

So repeat the test before you rely on a surprising result. An idea that won by luck has only a 2.5% chance of winning again.

**Peeking.** A standard test promises 5% false alarms if you look *once*. Netflix engineers ran 100 simulated tests with no difference at all and checked after every new observation, up to 10,000 per group. At some point, 66 of them looked "significant" (Lindon et al., 2024), instead of the promised 5. Every extra look is another chance for a false alarm. So fix the number of people in advance and look once at the end, or use a **sequential test**, which keeps the total rate of false alarms at 5% for any number of looks.

**Losing people unevenly.** You planned a 50/50 split and got 821,588 users against 815,482. It looks fine, but with a fair coin a difference this large happens only about twice in a million tries. Perhaps the new page crashes before it can log a visit, so the missing users are not a random subset. Fabijan et al. (2019) found such a mismatch in about 6% of experiments at Microsoft. Check the ratio before you read any result.

**People who affect each other.** On a rental site, a discount on some flats takes bookings from the flats without a discount. These are the control group. So the control group does worse than it would have done without the test, and the gain from the discount looks too large. In a pricing experiment at Airbnb, about a third of the estimated effect came from this (Holtz et al., 2020). Randomize whole groups, such as cities or clusters of similar flats.

## When you cannot randomize

### Adjust for what you measured

With one confounder a table is enough. With fifty, almost no two people are alike on all of them, so most cells of the table would be empty. Then you use a model instead of a table, and there are two things you can model.

**Model the outcome.** Predict the outcome from the background variables and the treatment, then compare the predictions with and without treatment for the same people.

**Model the treatment.** The **propensity score** is the probability that a person like this gets the treatment. Each person gets the weight 1 divided by the probability of the treatment they received, so people with an unlikely treatment count more. In the kidney stone table, 87 of the 357 patients with small stones got A, a propensity of $$87/357 = 0.24$$, so each of them gets weight $$357/87 \approx 4.1$$. With large stones it was 263 of 343, so the weight is $$343/263 \approx 1.3$$. After weighting, the patients given A count as 357 with small stones and 343 with large ones, the same mix as all 700 patients. The weighted success rate of A is $$(357 \cdot 0.931 + 343 \cdot 0.730)/700 = 0.833$$, as in the calculation by hand.

**Doubly robust** methods use both models, and give the right answer if *either* one is right. **Double machine learning** is a version for machine learning models such as neural networks. These can memorize the people they were trained on, which would distort the estimate. So each model is trained on one part of the data and applied to another ([[Train, Validation and Test Sets]]).

All these methods adjust only for confounders that were recorded. If an important one is missing, all of them give a wrong answer. How often does this happen? You can check it where a randomized trial already gave the answer. Imbens and Xu (2025) did this for a famous job training programme (Figure 3). They kept the people who were trained in the trial, replaced the trial's control group with people from a general survey, and tried nine methods of adjusting.

<figure class="nb-fig">
<img src="/assets/img/notebook/causal-inference-placebo.png" alt="Two panels of estimates with 95% intervals. Left, 1978 earnings: the experimental benchmark is near 1,800 dollars and all nine other methods give positive estimates between about 1,000 and 2,200. Right, 1975 earnings, before the programme: the experimental benchmark is near zero, while all nine other methods are clearly negative, between about -1,000 and -1,700." width="680" loading="lazy">
<figcaption>Figure 3. A job training programme, estimated from the randomized trial (top row) and by nine methods that use survey respondents as the control group. (a) Effect on 1978 earnings: the methods agree with each other and roughly with the trial. (b) The same methods applied to 1975 earnings, <em>before</em> the programme started. The true effect is zero, and every method finds a large negative one. "Trimmed" (red) keeps only people who have comparable people in the other group.
<span class="nb-credit">Source: adapted from Imbens and Xu (2025), <a href="https://arxiv.org/abs/2406.00827">Comparing Experimental and Nonexperimental Methods</a>, Figs. 2 and 4 (LDW-CPS panels placed side by side, titles changed). CC BY 4.0.</span></figcaption>
</figure>

Panel (b) is a **placebo test**: estimate an effect that must be zero. The training cannot change what people earned before it. But all nine methods report a loss of 1,000 to 1,700 dollars. So the two groups still differed after the adjustment, and the good match in panel (a) may be partly luck. That nine methods agree only shows that they compute the same quantity. It does not show that this quantity is the causal effect.

The choice of method matters less than the data: does it contain what decided who got treated? Here are two cases.

- **Ads at Facebook.** Gordon et al. (2023) estimated how much ads increase purchases, with over 5,000 features per user and double machine learning. The median estimate was an increase of 24%. In randomized trials of the same ads it was 5%. The system that chose who saw an ad had used information that was not kept, so nobody could adjust for it.
- **Job training.** Chetty et al. (2026) had tax records with long earnings histories for all American adults. They compared their estimates with 37 trials, and the errors were about as small as those of the trials themselves.

In the second case, the data contained many earlier values of the outcome itself (earnings). If you can get such a history from before the treatment, use it.

### Or find a natural experiment

Sometimes an event outside your control, such as a new law or a lottery, splits people almost like a coin. Each design below uses such an event. It does not need the assumption "we measured all confounders", but it needs another one.

**Difference in differences** compares *changes*. In 2014 some US states expanded public health insurance. Adult deaths per 100,000 went from 322.7 to 326.5 there, and from 376.4 to 382.7 in the other states (Baker et al., 2025). Deaths rose in both groups, so something else pushed them up everywhere. The rise in the other states shows how much. Subtract it from the rise in the states with the new policy:

$$
(326.5 - 322.7) - (382.7 - 376.4) = 3.8 - 6.3 = -2.5 .
$$

So the estimate is 2.5 fewer deaths per 100,000. Comparing only the 2014 levels would give $$326.5 - 382.7 \approx -56$$. Most of that is an old difference: before 2014 it was already $$322.7 - 376.4 \approx -54$$. The assumption is that without the policy both groups would have changed by the same amount.

**An instrumental variable** is a random push toward treatment. In 2008 the US state of Oregon held a lottery for the right to apply for the same kind of insurance. Winners and losers were alike on average, because the lottery was random. But winning did not decide everything: about 40% of winners enrolled, and 14% of the others got the insurance in another way.

So about 14% would have enrolled in any case, and only $$40 - 14 = 26\%$$ of people enrolled *because* they won. For everyone else, winning changed nothing. So the whole difference between winners and losers must come from these 26%. Divide that difference by 0.26 to get the average effect of enrolling on them. For example, if winners did 2.6 points better on some outcome, the effect of enrolling would be $$2.6 / 0.26 = 10$$ points.

The assumption is that the push affects the outcome in no other way.

**Regression discontinuity** uses a cut-off. Suppose a scholarship goes to everyone with a test score of 80 or more. Students with 79 and 80 are nearly alike, but only the second group gets the money. If later results make a jump between 79 and 80, this jump is the effect of the scholarship, for students near 80. The assumption is that nobody can choose to be just above the line, for example by asking the teacher for one more point.

## Design the trial you would have run

For observational data, one habit prevents many errors: write down the trial you *wish* you had, its **target trial**, and copy each part. Who is eligible? Which options are compared? When does the clock start? The central rule is that eligibility, treatment choice and the start of follow-up fall at the same moment, **time zero**.

Breaking this rule can cause a larger error than confounding. Earlier studies claimed that long-term users of statins, a cholesterol drug, get far less cancer. Dickerman et al. (2019) used the records of 733,804 adults to show why. Group people by whether they *went on* to take statins for more than four years, and the hazard ratio for cancer is 0.22, a 78% reduction. But to enter that group, a person must stay free of cancer for those years. Anyone who got cancer in the second year, for example, was not counted as a long-term user. So the group looks healthy because of how it was defined, not because of the drug. This error is called **immortal time bias**. When the groups were fixed at time zero, in the same data, the hazard ratio was 1.02, so practically no effect.

The hormone study in Figure 1 was repaired by the same idea: the new analysis started the clock when a woman began the therapy, so early heart disease was counted.

## What this means for machine learning

**A good predictor is not always a cause.** Umbrellas predict rain well; handing them out changes nothing. A feature importance score tells you what a model uses, not what would happen if you changed that feature ([[Interpretability]]). To learn whether a *model* helps, treat its use as the treatment and randomize that ([[Evaluating Prediction Models in Practice]]).

**Shortcuts are unstable associations.** An image classifier trained on photos of cows on grass may learn to look for grass, and then it fails on a cow at the beach. The link between animal and background changes from place to place; the link between animal and shape does not. If the training photos also show cows without grass, looking for grass no longer works, and the model has to use the shape ([[Distribution Shift]]).

**Ablations are experiments.** An ablation removes or changes one part of a model to see what that part contributes. Change only this part, and keep the data, the effort spent on tuning and the random starting values the same. If two published models differ in ten ways, you cannot tell which of the ten made one of them better.

**Language models help with the list, not the design.** On 174 questions from published studies, a strong model named the right strategy (such as difference in differences) 81% of the time, but got every detail of the design right only 38% of the time (Sawarni et al., 2026). So ask it for confounders and selection effects you may have missed, and keep the choice of design for yourself.

## In practice

1. Write the question as an action: who, what change, compared with what, over what time.
2. Ask whether you can randomize anything: the treatment, an offer, the order of a rollout.
3. If not, write the target trial and fix time zero.
4. Draw the graph with someone who knows how treatment was really decided. Adjust for common causes, never for consequences.
5. Before you look at outcomes, check the overlap: for every kind of person, there should be some who were treated and some who were not.
6. Try to break the result with a placebo test, and report it beside the main number.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">People who use a fitness app weigh less. Give two explanations other than "the app works".</summary>

Confounding: people who care about fitness install the app and also exercise anyway. Reverse causation: people who already weigh less enjoy using it more, so the weight leads to the app and not the app to the weight. Offering the app to a random half of a group would separate both from a real effect.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You study whether a course raises pay, and adjust for the job title people hold a year <em>after</em> the course. What goes wrong?</summary>

The title is a mediator: the course may raise pay by leading to a better job, and comparing people with equal titles removes that part. Adjust for the title held *before* the course.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Four estimation methods, including double machine learning, give nearly the same effect, and the authors call the causal claim robust. What is missing?</summary>

All four rely on the same assumption, that no important confounder is missing. In Figure 3 nine methods agreed on an effect of a programme on earnings *before it began*. Ask for a placebo test and an account of how treatment was decided.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A clinic offers an app to a random half of its patients. 50% of those offered use it, and 10% of the others find it themselves. Blood pressure control is 4 points better in the offered group. What is the effect of using the app, and for whom?</summary>

The offer is an instrumental variable. It changed the use of the app for $$50 - 10 = 40\%$$ of patients, and these must explain all 4 points: $$4 / (0.50 - 0.10) = 10$$ points, for people who use the app if offered and not otherwise. It assumes that the offer does nothing except through the app.

</details>

## Learn more

- Hernán and Robins, [Causal Inference: What If](https://miguelhernan.org/whatifbook): free, careful with assumptions, the standard text for health data.
- Facure, [Causal Inference for the Brave and True](https://matheusfacure.github.io/python-causality-handbook/landing-page.html): a friendly free book with code; a good second step after this note.
- Neal, [Introduction to Causal Inference](https://www.bradyneal.com/causal-inference-course): video course and draft book for machine learning readers.
- Wager, [Causal Inference: A Statistical Learning Approach](https://web.stanford.edu/~swager/causal_inf_book.pdf): the book behind Stanford's STATS 361, for the mathematics of doubly robust methods.
- Cinelli, Forney and Pearl (2022), [A Crash Course in Good and Bad Controls](https://ftp.cs.ucla.edu/pub/stat_ser/r493.pdf): small graphs that show what to adjust for.
- On experiments: Kohavi et al. on [misread A/B tests](https://doi.org/10.1145/3534678.3539160), Netflix on [peeking](https://netflixtechblog.com/sequential-a-b-testing-keeps-the-world-streaming-netflix-part-1-continuous-data-cba6c7ed49df), Fabijan et al. on [uneven splits](https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf), Holtz et al. on [interference](https://arxiv.org/abs/2004.12489).
- Observational studies checked against trials: [Dickerman et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7076561/) on statins, [Gordon et al.](https://arxiv.org/abs/2201.07055) on advertising, [Chetty et al.](https://econpapers.repec.org/RePEc:cen:wpaper:26-69) on job training.
- Baker et al. (2025), [Difference-in-Differences Designs: A Practitioner's Guide](https://arxiv.org/abs/2503.13323), and Sawarni et al. (2026), [CausalReasoningBenchmark](https://arxiv.org/abs/2602.20571): sources of two examples above.
