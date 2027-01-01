---
title: Annotation and Human Evaluation
updated: 2027-01-01
order: 2
tags: [data-reliability, data, evaluation]
aliases: [Annotation, Human Evaluation, Inter-Annotator Agreement, Krippendorff's Alpha, Crowdsourcing]
---
> **Why it matters.** Most "ground truth" is a person's judgement: someone decided that the comment is toxic, the summary is faithful, the scan is abnormal. If the instructions were vague or the wrong people were asked, the model learns the wrong thing, and the evaluation cannot tell you so. This note is about collecting judgements that deserve to be trusted, and about knowing how far to trust them, including when the judge is a language model.

**Builds on:** [[Data Quality]] · [[Evaluation Metrics]] · [[Expectation and Variance]] · [[Experiments and Statistics]]<br>**Leads to:** [[Evaluating LLMs]] · [[Weak Supervision]] · [[RLHF and DPO]] · [[Evaluating Prediction Models in Practice]]
{: .nb-path}

## One standard or many opinions

Before writing any instructions, decide which of two questions you are asking ([Röttger et al., 2022](https://arxiv.org/abs/2112.07475)):

- **Prescriptive**: does this item meet *our* definition? You want every annotator to apply the same rule, for example a platform's content policy. Disagreement is a mistake, or a hole in the rule.
- **Descriptive**: what do *you* think of this item? You want to survey opinions. Disagreement is part of the answer.

The choice changes the labels a lot. Röttger et al. gave the same 200 posts to three groups of 20 people. Asked "do you personally feel this post is hateful?", they reached an agreement score of only 0.20 (Fleiss' kappa: 0 is chance, 1 is perfect). A second group got a detailed set of rules and reached 0.78. A third group got only a short definition of hate speech, without rules, and reached 0.15: a definition alone did not help.

## Get the task right before you scale it

### Write guidelines by testing them

Guidelines are finished when two people who have never talked to you label the same way. You get there in rounds:

1. Label 30 to 50 items yourself and write down every hesitation. Each hesitation is a missing rule.
2. Write short guidelines: the purpose, one test per label ("choose *faithful* only if every claim can be found in the source"), and examples of the **borderline** cases, not only the easy ones.
3. **Pilot**: have two or three people label the same items without discussing them.
4. Read every disagreement together. Decide whether it is a slip, an unclear rule or a real difference of opinion. Fix the rules, then repeat with *new* items.
5. Freeze the guidelines with a version number. If they change later, relabel what the change affects.

Keep each decision small. "Is any claim unsupported?" is easier to answer the same way twice than "rate the quality from 1 to 10". Let people go back and correct themselves, and give them an "unsure" option. Without it, a hard case becomes a guess that looks like any other label.

### Who annotates, and how you check them

Ask who has the knowledge the question needs. For simple judgements, several non-experts can replace an expert: on a task of rating emotions in headlines, [Snow et al. (2008)](https://aclanthology.org/D08-1027/) found that on average four non-expert labels per item matched the agreement of one expert. For judgements that need skill, more non-experts do not help, because they share the same blind spot. We will see a striking example below.

For subjective tasks, *who* also means whose view. [Sap et al. (2022)](https://arxiv.org/abs/2111.07997) found that ratings of toxicity were strongly associated with annotators' identity and beliefs, so a pool that lacks a group also lacks its judgement.

Three checks catch most careless work: a short qualification test before the task, some items with a known answer hidden among the real ones, and an early look at each person's labels, so that you correct a misunderstanding after 50 items and not after 5,000.

A newer problem is that the "person" may be passing the work to a chatbot. In a 2023 study on summarization, an estimated 30% of crowd workers did so when nothing was said about it. Asking them not to, and making copy-paste harder, cut this by about half but did not remove it ([Veselovsky et al., 2023](https://arxiv.org/abs/2310.15683)).

## Measuring agreement

Have at least two people label a random sample independently. If they disagree often, the labels cannot be reliable. If they agree, the labels may still be wrong: two people can share the same mistake.

### Why percent agreement is not enough

If 95% of comments are harmless, two annotators who always click "harmless" agree 100% of the time and have told you nothing. **Chance-corrected** scores compare the agreement you saw with the agreement you would expect from careless labelling with the same label frequencies:

- **Cohen's kappa** is for two annotators. [[Evaluating LLMs#Checking the judge with Cohens kappa|Evaluating LLMs]] works one out by hand.
- **Fleiss' kappa** extends the idea to more annotators, with the same number of labels for every item.
- **Krippendorff's alpha** allows any number of annotators, missing labels and ordered scales. It is a good default.

### Krippendorff's alpha by hand

Alpha compares how often the labels *disagree* with how often random labels would. It is one minus the ratio of observed to expected disagreement, so 1 means no disagreement at all and 0 means no better than chance:

$$
\alpha = 1 - \frac{D_o}{D_e} .
$$

Three people rate eight comments as 0 (fine), 1 (rude) or 2 (abusive). Two labels are missing. The numbers are invented.

| annotator | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| A | 0 | 0 | 2 | 1 | 0 | 1 | 0 | 1 |
| B | 0 | 0 | 2 | 1 | 0 | 2 | – | 1 |
| C | 0 | 1 | 2 | – | 0 | 2 | 0 | 1 |

**Observed.** How often do two labels of the same comment differ?

1. Only comments 2 and 6 have a disagreement.
2. In comment 2, A and B say 0 and C says 1. Count the pairs of labels that differ, in both directions: A–C, C–A, B–C, C–B, so 4.
3. Divide by the number of labels minus one: $$4 / 2 = 2$$. Each label was compared with two others, and without this step a comment with many labels would count too much.
4. Comment 6 also gives 2.

There are 22 labels in total, so

$$
D_o = \frac{2 + 2}{22} = 0.182 .
$$

**Expected.** How often would two labels differ if they had nothing to do with the comment? Put all 22 labels in a bag: ten 0s, seven 1s, five 2s. Draw two without replacement.

1. There are $$22 \cdot 21 = 462$$ ways to draw a first and a second label.
2. A 0 and a 1 can be drawn in $$10 \cdot 7$$ ways, a 0 and a 2 in $$10 \cdot 5$$, a 1 and a 2 in $$7 \cdot 5$$.
3. Each of these can also come in the opposite order, so count them twice:

$$
D_e = \frac{2\,(10 \cdot 7 + 10 \cdot 5 + 7 \cdot 5)}{22 \cdot 21} = \frac{310}{462} = 0.671 .
$$

**Result.** $$\alpha = 1 - 0.182 / 0.671 = 0.73$$: these people disagree about a quarter as often as random labels would. The plain agreement is 16 of 20 pairs, or 80%.

**Ordered scales.** So far, 0 against 2 is no worse than 0 against 1. If the scale is ordered, weight each disagreement by its squared distance: 1 for neighbours, 4 for 0 against 2. Both disagreements here are between neighbours, so $$D_o$$ stays the same, but $$D_e$$ rises to $$610/462 = 1.320$$ and $$\alpha$$ to 0.86. Always say which version you used.

### What counts as good

A common rule asks for $$\alpha \ge 0.8$$, with 0.67 as the floor for tentative conclusions. Krippendorff himself later called 0.8 "a pretty low standard" (quoted in Artstein and Poesio, 2008). No threshold fits every purpose, so report three things: the number, a confidence interval from a [[Experiments and Statistics#The bootstrap|bootstrap]] over items, and what people disagreed about. The interval matters: with only eight comments, ours runs from about 0.3 to 1.

### The kappa paradox

Kappa and alpha depend on how common each label is, not only on how careful people are. Take two annotators who are each right 90% of the time, independently of each other. They agree on $$0.9^2 + 0.1^2 = 82\%$$ of items whatever the labels are. When half the items are positive, their kappa is 0.64. When 5% are positive, it is 0.25 (Figure 1), although the annotators are exactly as good as before.

<figure class="nb-fig">
<svg viewBox="0 0 580 270" width="580" role="img" aria-label="Agreement and kappa of two equally good annotators as the positive class becomes rare: agreement stays at 0.82, kappa falls from 0.64 to below 0.1">
<line class="grid" x1="60" y1="182" x2="400" y2="182"/>
<line class="grid" x1="60" y1="144" x2="400" y2="144"/>
<line class="grid" x1="60" y1="106" x2="400" y2="106"/>
<line class="grid" x1="60" y1="68" x2="400" y2="68"/>
<line class="grid" x1="60" y1="30" x2="400" y2="30"/>
<line class="ax" x1="60" y1="220" x2="400" y2="220"/>
<line class="ax" x1="60" y1="220" x2="60" y2="30"/>
<text class="ts" x="54" y="224" text-anchor="end">0</text>
<text class="ts" x="54" y="186" text-anchor="end">0.2</text>
<text class="ts" x="54" y="148" text-anchor="end">0.4</text>
<text class="ts" x="54" y="110" text-anchor="end">0.6</text>
<text class="ts" x="54" y="72" text-anchor="end">0.8</text>
<text class="ts" x="54" y="34" text-anchor="end">1</text>
<text class="ts tc" x="60" y="236">0%</text>
<text class="ts tc" x="128" y="236">10%</text>
<text class="ts tc" x="196" y="236">20%</text>
<text class="ts tc" x="264" y="236">30%</text>
<text class="ts tc" x="332" y="236">40%</text>
<text class="ts tc" x="400" y="236">50%</text>
<text class="t tc" x="230" y="258">share of items that are truly positive</text>
<line class="c1 thick" x1="66.8" y1="64.2" x2="400" y2="64.2"/>
<path class="c2 thick" d="M66.8,207.5 L73.6,196.8 L80.4,187.4 L87.2,179.2 L94.0,172.0 L100.8,165.6 L107.6,159.9 L114.4,154.7 L121.2,150.1 L128.0,145.9 L141.6,138.5 L155.2,132.4 L168.8,127.2 L182.4,122.7 L196.0,118.9 L209.6,115.6 L223.2,112.7 L236.8,110.2 L250.4,108.1 L264.0,106.2 L277.6,104.6 L291.2,103.2 L304.8,102.0 L318.4,101.0 L332.0,100.2 L345.6,99.5 L359.2,99.0 L372.8,98.7 L386.4,98.5 L400.0,98.4"/>
<circle class="f2" cx="94" cy="172.0" r="4"/>
<text class="t" x="410" y="68.2">raw agreement: 0.82</text>
<text class="t" x="410" y="102.4">Cohen's kappa: 0.64</text>
<text class="ts" x="104" y="202">5% positive: kappa 0.25</text>
</svg>
<figcaption>Figure 1. Two annotators who are each right 90% of the time. As positive items become rare, their raw agreement does not move, but Cohen's kappa collapses, because two people who mostly say "no" would agree often by chance (computed).</figcaption>
</figure>

The low kappa is not a bug. With 5% positives, most of the items these annotators call positive are false alarms, so the positive label really is unreliable. But it means that you cannot compare kappa between datasets with different label frequencies. When a class is rare, also report agreement on that class alone: of the items one annotator marks positive, how many does the other mark positive too? Here it is 36%, against 90% for the negatives.

## From several labels to one, or not

### Majority vote and its weakness

Majority vote is the usual way to combine labels. It assumes that everyone is equally good and makes the same kind of errors. Suppose three people check a comment, and 30% of comments are toxic:

- A is careful: right 90% of the time on both kinds of comment.
- B and C flag nearly everything: they catch 95% of toxic comments but pass only 40% of the harmless ones.

A says "fine", B and C say "toxic". The majority says toxic. Now use what we know about each person. Imagine 1,000 comments, 300 toxic and 700 harmless, and count how many would get exactly these three votes:

- **Toxic comments.** A wrongly says "fine" for 10% of the 300, which leaves 30. B and C each flag 95% of those: $$30 \cdot 0.95 \cdot 0.95 = 27$$.
- **Harmless comments.** A rightly says "fine" for 90% of the 700, which leaves 630. B and C each wrongly flag 60% of those: $$630 \cdot 0.60 \cdot 0.60 = 227$$.

So only 27 of these 254 comments are toxic, a probability of 0.11. Two votes from people who always raise the alarm carry little information.

This is [[Bayes' Theorem]], if the three people make their errors independently:

$$
\frac{P(\text{toxic} \mid \text{votes})}{P(\text{fine} \mid \text{votes})} = \frac{0.3 \cdot 0.10 \cdot 0.95 \cdot 0.95}{0.7 \cdot 0.90 \cdot 0.60 \cdot 0.60} = \frac{0.027}{0.227} .
$$

In practice nobody hands you these error rates. The **Dawid–Skene** model estimates them from the labels alone: guess the true labels by majority vote, estimate each person's error rates against that guess, use the rates to improve the guess, and repeat. It needs enough labels per person to learn their habits. [[Weak Supervision]] explains why this works without any ground truth, and the [Crowd-Kit](https://github.com/Toloka/crowd-kit) library implements it.

### When disagreement is the signal

Some disagreement never goes away, because both readings are reasonable. Pavlick and Kwiatkowski (2019) asked many people how likely one sentence is to be true given another. For about 20% of the sentence pairs, the ratings formed two separate groups, and a pattern found in some raters held up in others (Figure 2). Asking more people did not bring the groups together.

<figure class="nb-fig">
<img src="/assets/img/notebook/annotation-human-evaluation-bimodal-judgements.png" alt="Three histograms of human ratings, each with two humps. Left: given a homeless man being observed by a man in business attire, are two men sleeping in a hotel? One group near -1.1 and one near 0. Middle: Paula swatted the fly; did the swatting happen in a forceful manner? Groups near 0 and 0.7. Right: someone confessed that a particular thing happened; did it happen? A wide group near 0 and a narrow one near 0.8. A dashed single bell curve fits none of them well." width="680" loading="lazy">
<figcaption>Figure 2. Three sentence pairs on which people split into two camps. The horizontal axis is how likely the second sentence (h) is, given the first (p); 0 is roughly neutral. The dashed curve assumes one shared opinion with noise around it, and misses both groups; the grey curves allow several groups. They were fitted to the blue ratings, and the held-out orange ratings show the same two groups. An average label would describe almost nobody.
<span class="nb-credit">Source: Pavlick and Kwiatkowski (2019), <a href="https://aclanthology.org/Q19-1043/">Inherent Disagreements in Human Textual Inferences</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

[Plank (2022)](https://arxiv.org/abs/2211.02570) calls this **human label variation**, to separate it from error. Two habits follow. Always store and publish the individual labels, not only the winner, since you cannot recover them later. And where variation is real, use the share of votes as the target ("70% say toxic") instead of a single class.

## Human evaluation of generated text

### Ask an easy question

There are three common formats:

| format | question | good for | watch out for |
|---|---|---|---|
| rating scale | "how fluent, 1 to 7?" | an absolute level | people use the scale differently and prefer the middle |
| comparison | "which is better, A or B?" | small differences | tells you which, not how good |
| marking errors | "highlight every mistake" | knowing *why* | slow, needs trained people |

Comparing is easier than scoring. For rating how positive words and phrases are, asking people to pick the best and worst of four gave scores as repeatable as a rating scale with 30% of the annotations ([Kiritchenko and Mohammad, 2017](https://aclanthology.org/P17-2074/)). Turning many pairwise votes into a ranking is covered in [[Evaluating LLMs#From pairwise votes to a leaderboard|Evaluating LLMs]].

Whatever the format, hide which system wrote which text, randomize the order, and ask about one quality at a time. A single "overall" score hides too much: [Hosking et al. (2024)](https://arxiv.org/abs/2309.16349) found that overall scores under-represent factual errors, and that people notice fewer factual errors when a text sounds confident.

### Untrained raters can rank systems wrongly

As text gets better, quick judgements get worse. Untrained people told GPT-3 text from human text no better than by guessing ([Clark et al., 2021](https://arxiv.org/abs/2107.00061)). In machine translation, Freitag et al. (2021) had professional translators mark every error in outputs that crowd workers had already ranked. The order changed completely (Figure 3): crowd workers had put one human translation in last place, below every machine, and the professionals put all three human translations on top.

<figure class="nb-fig">
<svg viewBox="0 0 580 285" width="580" role="img" aria-label="Ranks of ten English to German translations under crowd ratings and under professional error annotation; the three human translations move from ranks 1, 4 and 10 to 1, 2 and 3">
<text class="tb" x="200" y="20" text-anchor="end">crowd workers</text>
<text class="tb" x="380" y="20">professionals</text>
<line class="c2 thick" x1="210" y1="44" x2="370" y2="44"/>
<line class="c2 thick" x1="210" y1="119" x2="370" y2="69"/>
<line class="c2 thick" x1="210" y1="269" x2="370" y2="94"/>
<line class="cm" x1="210" y1="94" x2="370" y2="119"/>
<line class="cm" x1="210" y1="69" x2="370" y2="144"/>
<line class="cm" x1="210" y1="244" x2="370" y2="169"/>
<line class="cm" x1="210" y1="169" x2="370" y2="194"/>
<line class="cm" x1="210" y1="194" x2="370" y2="219"/>
<line class="cm" x1="210" y1="144" x2="370" y2="244"/>
<line class="cm" x1="210" y1="219" x2="370" y2="269"/>
<text class="tb" x="200" y="48" text-anchor="end">Human translation B  1</text>
<text class="tb" x="380" y="48">1  Human translation B</text>
<text class="tb" x="200" y="123" text-anchor="end">Human translation A  4</text>
<text class="tb" x="380" y="73">2  Human translation A</text>
<text class="tb" x="200" y="273" text-anchor="end">Human translation P  10</text>
<text class="tb" x="380" y="98">3  Human translation P</text>
<text class="t" x="200" y="98" text-anchor="end">Tohoku-AIP-NTT  3</text>
<text class="t" x="380" y="123">4  Tohoku-AIP-NTT</text>
<text class="t" x="200" y="73" text-anchor="end">OPPO  2</text>
<text class="t" x="380" y="148">5  OPPO</text>
<text class="t" x="200" y="248" text-anchor="end">eTranslation  9</text>
<text class="t" x="380" y="173">6  eTranslation</text>
<text class="t" x="200" y="173" text-anchor="end">Tencent  6</text>
<text class="t" x="380" y="198">7  Tencent</text>
<text class="t" x="200" y="198" text-anchor="end">Huoshan  7</text>
<text class="t" x="380" y="223">8  Huoshan</text>
<text class="t" x="200" y="148" text-anchor="end">Online-B  5</text>
<text class="t" x="380" y="248">9  Online-B</text>
<text class="t" x="200" y="223" text-anchor="end">Online-A  8</text>
<text class="t" x="380" y="273">10  Online-A</text>
</svg>
<figcaption>Figure 3. The same ten English-to-German translations ranked by two groups of people. Orange: written by humans; grey: machine translation systems. Translation P was a free paraphrase, which crowd workers marked down and professionals did not.
<span class="nb-credit">Data: Freitag et al. (2021), <a href="https://arxiv.org/abs/2104.14478">Experts, Errors, and Context</a>, Table 3 (WMT and MQM columns). Figure drawn for this notebook.</span></figcaption>
</figure>

### How many judgements, and from how many people

For a comparison between two systems, the number of independent votes you need depends on how big the preference is. To detect it 80% of the time at the usual 5% level:

| true preference for B | votes needed |
|---|---|
| 65% | 85 |
| 60% | 194 |
| 55% | 783 |

Halving the gap needs about four times the votes. Many published evaluations are too small to detect the differences they look for (Card et al., 2020).

The ratings must be independent, and often they are not. Suppose the same few people rate both systems on every item. Each person has a taste, and may like system B's style more than others do. More items average out the odd items and the noise, but not the taste of those few people. The table shows how uncertain the measured difference is, on a 0 to 1 scale, computed with the amounts of variation that Card et al. use for a noisy task:

| people | items | ratings per system | standard error |
|---|---|---|---|
| 3 | 100 | 300 | 0.068 |
| 3 | 500 | 1,500 | 0.065 |
| 10 | 100 | 1,000 | 0.039 |

Five times more items from the same three people add almost nothing; more people help. In the analysis, do not treat 1,500 ratings from three people as 1,500 independent facts: resample people as well as items in the bootstrap, or use a mixed-effects model, which gives each person their own offset.

## Language models as annotators

LLMs label quickly and cheaply, and are sometimes better than crowd workers. Baumann et al. (2025) repeated 37 labelling tasks from published social science studies with 18 models. Even with strong models, about 31% of the hypotheses they tested came out with a wrong conclusion. So the question is never "are LLMs good annotators?" but "is this model, with this prompt, good enough for this task?". Answering it takes human labels and three habits.

**Check it against several people.** High agreement with one person's labels means little if people disagree with each other. The **alternative annotator test** (Calderon et al., 2025) asks a fairer question: does the LLM agree with the other annotators about as well as each human does? Leave out one person at a time and compare the LLM with that person against the rest. The model passes if it matches or beats at least half of the people, after a small allowance for being cheaper. The authors ask for at least three annotators, and find 50 to 100 items enough in most cases. Passing means that the model behaves like one of your annotators; if they are all wrong in the same way, so is it.

**Then correct what is left.** Say a judge model marks 78% of 5,000 answers as correct. On 200 of those answers you also have human labels: people say 70% are correct, and the judge says 77% on the same 200. The judge is 7 points too generous, so subtract that:

$$
\hat\theta = 0.78 - (0.77 - 0.70) = 0.71 .
$$

This is **prediction-powered inference** (Angelopoulos et al., 2023). The correction makes the estimate right on average even when the judge is biased, provided that the 200 items are a random sample. A good judge makes the estimate more precise. If the judge and the people differ on 30 of the 200 answers, the 95% interval is $$\pm 5.4$$ points, against $$\pm 6.4$$ from the 200 human labels alone: as if you had labelled about 276. Quoting 78% with a tiny interval, because there were 5,000 answers, would be precise and wrong.

**Do not show people the model's answer first.** In an experiment with 410 annotators on subjective tasks, showing LLM suggestions did not make people faster. It pulled their labels toward the model, and the model then scored better when judged against those labels ([Schroeder et al., 2025](https://arxiv.org/abs/2507.15821)). Collect the labels that you use for testing without suggestions.

## Treat annotators fairly and write it down

**Pay for time, not per click.** A study of 2,676 Mechanical Turk workers found a median wage of about 2 dollars an hour, partly because searching for tasks and rejected work are unpaid ([Hara et al., 2018](https://arxiv.org/abs/1712.05796)). Time your own pilot, use the slower workers' times, and compute the hourly rate. As a reference, [Prolific](https://researcher-help.prolific.com/en/article/2273bd) requires at least 8 dollars an hour and recommends 12 (as of 2026).

**Tell people what they agree to**: the purpose, how the labels will be used, any upsetting content, and that they can stop. At a university, ask the ethics board before you start; paid labelling is not automatically exempt ([Shmueli et al., 2021](https://arxiv.org/abs/2104.10097)).

**Report enough for a reader to judge the labels.** An audit of 2,667 annotation tasks in language-processing papers from 2018 to 2025 found that only 34% released their guidelines, 19% described training and 35% gave an agreement value (Kunilovskaya et al., 2026). A short paragraph covers most of it:

- who the annotators were, how they were recruited and trained, and what they were paid per hour;
- the full guidelines, and the number of items, of people, and of labels per item;
- the agreement score, its type and its interval, how disagreements were settled, and what was filtered out;
- for an LLM annotator: the model version, the prompt, and the check against people.

Put the same facts in the dataset's datasheet ([[Data Quality#Writing the data down|Data Quality]]).

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Two people label six photos as cat (c) or dog (d). A: c c d d c d. B: c c d c c d. Compute the plain agreement and Krippendorff's alpha.</summary>

They agree on 5 of 6 photos, 83%. The one disagreement gives 2 ordered pairs, divided by $$2 - 1 = 1$$, so $$D_o = 2/12 = 0.167$$. The bag holds 7 c and 5 d, so $$D_e = 2 \cdot 7 \cdot 5 / (12 \cdot 11) = 70/132 = 0.530$$. Then $$\alpha = 1 - 0.167/0.530 = 0.69$$. With six items the interval would be very wide, so this is only an exercise.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Three colleagues rate 1,000 outputs of each of two systems. The difference looks highly significant when all ratings are treated as independent. What is wrong?</summary>

Each person's taste affects all of their ratings, and more items do not average it out, so the real uncertainty is much bigger than the test assumes. The result says something about these three colleagues, not about readers in general. Recruit more people, each rating fewer items, and use an analysis that accounts for the person.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A judge model calls 60% of 10,000 answers good. On a random 300 with human labels, the judge says 58% and people say 64%. What do you report?</summary>

The judge is 6 points too strict on the checked sample, so the corrected estimate is $$0.60 - (0.58 - 0.64) = 0.66$$. Report it with an interval that includes the uncertainty from the 300 human labels, which dominates. Do not report 60%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You are collecting labels for "is this joke offensive?" and agreement is low after two rounds of better guidelines. What do you do?</summary>

Ask whether you want one standard or people's opinions. If a policy must be applied, the rules still have a gap: read the disagreements and settle those cases in writing. If you want to know how people react, low agreement is a finding. Keep all the labels, report the distribution, describe who the annotators are, and train or test against the share of votes rather than a majority label.

</details>

## Learn more

- [Artstein and Poesio, Inter-Coder Agreement for Computational Linguistics](https://aclanthology.org/J08-4004/): the standard survey of kappa, alpha and how to interpret them.
- [Google PAIR, People + AI Guidebook: Data Collection + Evaluation](https://pair.withgoogle.com/chapter/data-collection/): practical advice on instructions, tools and working with labellers.
- [Stanford CS329X, Deep Dive into Data (slides)](https://web.stanford.edu/class/cs329x/slides_2324/s8_data.pdf): a clear walk through designing an annotation task, from the course on human-centred language technology.
- [Card et al., With Little Power Comes Great Responsibility](https://arxiv.org/abs/2010.06595): how many people and items an evaluation needs.
- [Calderon et al., The Alternative Annotator Test](https://arxiv.org/abs/2501.10970) and [Angelopoulos et al., Prediction-Powered Inference](https://arxiv.org/abs/2301.09633): checking an LLM annotator, and correcting for its errors.
- [Baumann et al., Large Language Model Hacking](https://arxiv.org/abs/2509.08825): how the choice of model and prompt can change a study's conclusion.
- [Hamel Husain, AI Evals FAQ](https://hamel.dev/blog/posts/evals-faq/): a practitioner's view for product teams, including the case for pass/fail labels and one responsible expert.
- [Kunilovskaya et al., Who Annotates in NLP?](https://arxiv.org/abs/2606.02255): what papers report about their annotators, and a minimum list.
