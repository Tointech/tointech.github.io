---
title: Evaluating Prediction Models in Practice
updated: 2027-01-02
order: 7
tags: [evaluation, data-reliability]
aliases: [External Validation, Decision Curve Analysis, Net Benefit]
---
> **Why it matters.** A model can rank cases well on a test set, with the risky ones above the safe ones, and still be useless, or harmful, when people act on it. The outcome also depends on the decision threshold, the probability above which people act, on whether the model works in a new place, on whether people ignore it or trust it too much, and on how its use changes the data. This note shows how to check each of these.

**Builds on:** [[Evaluation Metrics]] · [[Train, Validation and Test Sets]] · [[Distribution Shift]] · [[Calibration and Uncertainty]]<br>**Leads to:** [[Fairness in Machine Learning]] · [[Causal Inference]]
{: .nb-path}

## A better score is not a better outcome

Booking.com compared 23 pairs of models, a current one and its proposed successor. For each pair the team knew how much the offline score, the one on stored test data, improved. They also knew how much the business result changed in a randomized experiment, where chance decides which visitor gets which model. The correlation between the two was $$-0.1$$, with a 90% interval from $$-0.45$$ to $$0.27$$ (Bernardi et al., 2019). A correlation of 1 would mean that the two always rise together, and 0 that they have no linear relation. So a better score did not predict a better result. This was one website, so it need not hold everywhere, but it is a good warning.

The gap is easy to understand if you write down what must happen before a prediction helps anyone:

1. the inputs are available and correct **at the moment of the decision**;
2. the model works on **these** cases, not only on the test set;
3. its output leads to a **different action** from the one people would have taken anyway;
4. that action **improves the outcome**.

A test set checks part of step 2. If any step fails, the benefit is zero, however high the AUC is. (The AUC is the chance that the model ranks a random positive case above a random negative one: 1 is perfect, 0.5 is guessing.)

Schools in Wisconsin are a clear example. For a decade an early-warning system scored students by their risk of not finishing school. The scores were accurate: about 97% of students labelled low-risk graduated on time, against 70% of those labelled high-risk. But did the label help them? Perdomo et al. (2023) compared students just above and just below the cut-off between the two labels. Their scores are almost the same, so a difference in graduation should come from the label. The estimated effect on graduation was $$+5\%$$, with a 95% interval from $$-2\%$$ to $$+12\%$$. This interval contains 0, so the label may have had no effect at all. The ranking was good, but a benefit could not be shown.

So before choosing any metric, write one sentence: *who* sees the output, *when*, and *what they will do differently*. "A fraud analyst sees the ten riskiest payments every hour and phones the customer" can be evaluated. "The model detects fraud" cannot.

## Does the test look like the job?

Leakage, information in the test that will not exist in real use, makes a test too easy ([[Train, Validation and Test Sets]]). It is common: Kapoor and Narayanan (2023) found it reported in 294 papers from 17 fields. But a test set with no leakage in the usual sense can still ask the wrong question, in two ways.

**The prediction comes too late.** A warning is useful only before people already know. A widely used hospital alert for sepsis, a dangerous reaction to infection, had an AUC of 0.62 when predictions up to the formal diagnosis were counted. But doctors often suspect sepsis earlier and start treatment, and their orders appear in the data that the model reads. Counting only predictions made *before* any sign of treatment, the AUC was 0.47, no better than chance (Kamran et al., 2024). Part of the apparent skill was the model noticing that the doctors had noticed. The remedy: for each case, fix the moment when the decision would be made, and use only what was known then.

**The cases are too easy.** Clear cases are the easiest to collect and label. Take a crack detector (invented numbers) that finds 95% of large cracks and 50% of hairline cracks. On a test set with 80% large cracks, it finds $$0.8 \times 0.95 + 0.2 \times 0.50 = 86\%$$. In routine inspections, where 80% are hairline cracks, it finds $$0.2 \times 0.95 + 0.8 \times 0.50 = 59\%$$. The model did not change; the mix did. This is the **spectrum effect** (Usher-Smith et al., 2016). Test on the cases that will really arrive, doubtful ones included.

## Will it work somewhere else?

| Validation | Test data | Question it answers |
|---|---|---|
| **Internal** | Held-out cases from the same source | Did the model learn more than noise? |
| **Leave one site out** | Each site in turn, trained on the others | How much does performance vary between places? |
| **External** | A source that played no part in development | Does it work *there*? |

The maker of the sepsis alert had reported AUCs of 0.76 to 0.83. Independent researchers at one university hospital measured 0.63. At the score above which the alert was set to go off in their study, it missed 67% of the patients with sepsis while flagging 18% of all patients (Wong et al., 2021).

One reason for such drops is that the model learned the place instead of the task. Zech et al. (2018) trained a pneumonia detector on X-rays from two hospital systems. In one, 34% of the images showed pneumonia; in the other, 1%. An image from the first one is therefore far more likely to show pneumonia. Just sorting the images by hospital, without looking at any lung, gives an AUC of 0.861 on the pooled data, the images of both together. The trained model reached 0.931 on pooled test images, but 0.815 at a third hospital, where this shortcut does not help. So **report the score inside each site**. A pooled score can reward a model for recognizing where a case came from.

Size matters too. For one hospital risk model, Riley et al. (2024) calculated that 347 patients were enough to measure the AUC, but 949 (408 of them with the outcome) to check calibration properly, that is, whether a predicted 20% really happens in 20% of such cases. A common rule of thumb asks for 100 cases with the outcome and 100 without. If your set is small, say so and show the intervals.

Each validation speaks for one population, one period and one use. No model is "validated" for good.

## From a probability to a decision

### The threshold comes from the consequences

Start with a question you can ask any user: *"how many needless inspections would you accept to catch one real fault?"* Say the answer is 9. Catching one fault is then worth 9 inspections. Now look at 100 machines that all get the same probability of a fault, and assume that it is calibrated, so that at 20% there really are 20 faults among them. The gain is counted in inspections, and inspecting is worth it when the gain is larger than the number of needless inspections:

| probability | real faults | gain | needless inspections | inspect? |
|---|---|---|---|---|
| 20% | 20 | $$20 \times 9 = 180$$ | 80 | yes |
| 10% | 10 | $$10 \times 9 = 90$$ | 90 | break-even |
| 5% | 5 | $$5 \times 9 = 45$$ | 95 | no |

So this user should act above 10%. The threshold comes from the answer 9, and the model plays no part in it.

**In general**, suppose acting on a true case gains $$B$$ and acting on a false one costs $$C$$. With a calibrated probability $$p$$, you gain $$B$$ with probability $$p$$ and lose $$C$$ with probability $$1 - p$$. Acting is worth it when the average result is positive, which gives the threshold $$p_t$$:

$$
p\,B - (1 - p)\,C > 0 \quad\Longleftrightarrow\quad p > p_t = \frac{C}{B + C} .
$$

For the user above, $$B = 9$$ and $$C = 1$$ inspection, so $$p_t = 1/(9 + 1) = 0.1$$. People weigh costs differently, so evaluate a *range* of thresholds.

### Net benefit

The same exchange turns a whole test result into one number. For the user above, 9 false alarms cancel one true case. Say a model is tested on 1,000 cases and acts on 30 true ones and 90 false ones. The false alarms cancel $$90/9 = 10$$ true cases, so $$30 - 10 = 20$$ are left. Divided by the 1,000 cases, so that test sets of different sizes can be compared, that is $$20/1000 = 0.02$$.

**In general**, let $$\mathrm{TP}$$ be the number of true cases you act on (true positives) and $$\mathrm{FP}$$ the number of false ones (false positives). Acting above $$p_t$$ on $$n$$ test cases gives $$\mathrm{TP} \cdot B - \mathrm{FP} \cdot C$$ in total. Divide by $$B$$ to count in true cases, and by $$n$$ to get a value per case. With $$C/B = p_t/(1 - p_t)$$ from the formula above:

$$
\mathrm{NB}(p_t) = \frac{\mathrm{TP}}{n} - \frac{\mathrm{FP}}{n} \cdot \frac{p_t}{1 - p_t} .
$$

This is the **net benefit** (Vickers and Elkin, 2006). The factor $$p_t/(1 - p_t)$$ is an exchange rate: it says how many true cases one false alarm costs, $$1/9$$ for the user above. A model must beat two rivals that cost nothing to build: **act on everyone** and **act on no one**.

### A real model by hand

ADNEX estimates the probability that an ovarian tumour is malignant, which helps to choose between simple and more extensive surgery. It was tested on 894 women, of whom 434 had a malignant tumour (Van Calster et al., 2025). "Acting" here means the more extensive operation. At a threshold of 10%, the exchange rate is $$0.1/0.9 = 1/9$$. Acting on everyone reaches all 434 women with cancer and $$894 - 434 = 460$$ without, so its net benefit is $$434/894 - (460/894)/9$$; the model's is computed in the same way.

| Policy | TP | FP | Net benefit |
|---|---|---|---|
| Act on no one | 0 | 0 | 0 |
| Act on everyone | 434 | 460 | $$0.4855 - 0.5145/9 = 0.428$$ |
| Model, act above 10% | 414 | 164 | $$0.4631 - 0.1834/9 = 0.443$$ |

The model wins by 0.014 (before rounding), which sounds like nothing. Translate it into the decision. Compared with operating extensively on everyone, the model spares $$460 - 164 = 296$$ women a needless operation and misses $$434 - 414 = 20$$ cancers. At this threshold one missed cancer weighs as much as 9 needless operations, so the 20 missed ones cancel 180 of the 296. Per woman tested, the balance is $$(296 - 9 \times 20)/894 = 0.13$$: as good as sparing **13 women in 100 without missing one cancer**. The AUC of 0.91 tells you none of this.

Doing this at every threshold gives a **decision curve** (Figure 1). To read it, mark the thresholds that sensible users would choose, and check that the model is on top there. Do not use the curve to pick the threshold: that comes from the consequences.

<figure class="nb-fig">
<svg viewBox="0 0 560 290" width="560" role="img" aria-label="Decision curves: net benefit against threshold for a model, the same model with risks divided by five, acting on everyone and acting on no one">
<rect class="fm" x="96.7" y="25" width="256.7" height="205"/>
<line class="ax" x1="60" y1="230" x2="500" y2="230"/>
<line class="ax" x1="60" y1="230" x2="60" y2="20"/>
<text class="ts tc" x="60.0" y="246">0%</text>
<text class="ts tc" x="133.3" y="246">10%</text>
<text class="ts tc" x="206.7" y="246">20%</text>
<text class="ts tc" x="280.0" y="246">30%</text>
<text class="ts tc" x="353.3" y="246">40%</text>
<text class="ts tc" x="426.7" y="246">50%</text>
<text class="ts tc" x="500.0" y="246">60%</text>
<line class="grid" x1="60" y1="211.4" x2="500" y2="211.4"/>
<text class="ts" text-anchor="end" x="54" y="215.4">0</text>
<line class="grid" x1="60" y1="174.1" x2="500" y2="174.1"/>
<text class="ts" text-anchor="end" x="54" y="178.1">0.1</text>
<line class="grid" x1="60" y1="136.8" x2="500" y2="136.8"/>
<text class="ts" text-anchor="end" x="54" y="140.8">0.2</text>
<line class="grid" x1="60" y1="99.5" x2="500" y2="99.5"/>
<text class="ts" text-anchor="end" x="54" y="103.5">0.3</text>
<line class="grid" x1="60" y1="62.3" x2="500" y2="62.3"/>
<text class="ts" text-anchor="end" x="54" y="66.3">0.4</text>
<line class="grid" x1="60" y1="25.0" x2="500" y2="25.0"/>
<text class="ts" text-anchor="end" x="54" y="29.0">0.5</text>
<text class="t tc" x="280" y="270">threshold</text><text class="t tc" x="14" y="125" transform="rotate(-90 14 125)">net benefit</text>
<path class="c2 thick" d="M60.0,30.4 L66.3,32.1 L72.7,33.8 L79.0,35.5 L85.4,37.3 L91.7,39.1 L98.0,40.9 L104.4,42.8 L110.7,44.7 L117.0,46.6 L123.4,48.6 L129.7,50.6 L136.1,52.6 L142.4,54.7 L148.7,56.8 L155.1,59.0 L161.4,61.2 L167.8,63.5 L174.1,65.8 L180.4,68.1 L186.8,70.5 L193.1,73.0 L199.4,75.5 L205.8,78.0 L212.1,80.6 L218.5,83.3 L224.8,86.0 L231.1,88.8 L237.5,91.7 L243.8,94.6 L250.2,97.6 L256.5,100.6 L262.8,103.7 L269.2,107.0 L275.5,110.2 L281.8,113.6 L288.2,117.1 L294.5,120.6 L300.9,124.2 L307.2,127.9 L313.5,131.8 L319.9,135.7 L326.2,139.7 L332.6,143.9 L338.9,148.1 L345.2,152.5 L351.6,157.0 L357.9,161.6 L364.2,166.4 L370.6,171.3 L376.9,176.4 L383.3,181.6 L389.6,187.0 L395.9,192.5 L402.3,198.3 L408.6,204.2 L415.0,210.3 L421.3,216.7 L427.6,223.2 L434.0,230.0"/>
<path class="c3 thick dash" d="M60.0,211.4 L500.0,211.4"/>
<path class="cm thick" d="M67.3,36.0 L74.7,40.2 L82.0,47.1 L89.3,53.1 L96.7,58.1 L104.0,64.1 L111.3,67.4 L118.7,71.5 L126.0,77.4 L133.3,82.0 L140.7,88.2 L148.0,98.2 L155.3,108.7 L162.7,114.9 L170.0,126.4 L177.3,135.4 L184.7,150.8 L192.0,161.6 L199.3,178.2 L206.7,211.4 L214.0,211.4"/>
<path class="c1 thick" d="M67.3,32.0 L74.7,33.2 L82.0,35.6 L89.3,37.6 L96.7,40.3 L104.0,41.1 L111.3,42.9 L118.7,44.1 L126.0,44.6 L133.3,46.4 L140.7,47.9 L148.0,49.7 L155.3,50.8 L162.7,52.6 L170.0,54.8 L177.3,56.9 L184.7,57.7 L192.0,58.0 L199.3,61.0 L206.7,62.1 L214.0,63.5 L221.3,64.0 L228.7,65.9 L236.0,67.4 L243.3,68.1 L250.7,69.8 L258.0,72.1 L265.3,73.6 L272.7,75.0 L280.0,75.5 L287.3,77.2 L294.7,78.1 L302.0,78.4 L309.3,77.3 L316.7,79.6 L324.0,80.3 L331.3,81.6 L338.7,83.3 L346.0,83.6 L353.3,84.3 L360.7,84.8 L368.0,85.8 L375.3,88.3 L382.7,90.2 L390.0,91.8 L397.3,93.4 L404.7,93.7 L412.0,94.9 L419.3,96.4 L426.7,98.0 L434.0,99.5 L441.3,101.1 L448.7,100.9 L456.0,103.7 L463.3,105.7 L470.7,107.3 L478.0,108.7 L485.3,112.4 L492.7,114.8 L500.0,116.9"/>
<text class="t" x="392" y="74.5">model</text>
<text class="t" x="368.0" y="153.6">act on everyone</text>
<text class="t" x="221.3" y="198.3">act on no one</text>
<text class="t" x="76.1" y="148.0">same model,</text><text class="t" x="76.1" y="164.0">risks ÷ 5</text>
</svg>
<figcaption>Figure 1. Decision curves (computed) for ADNEX in 894 women. In the shaded range, 5% to 40%, the model (blue) is at least as good as both simple policies, though at 5% it hardly differs from acting on everyone. The grey curve is the same model with every probability divided by 5. Its AUC is identical, 0.911, but at a threshold of 10%, for example, it is worse than acting on everyone. Above 20% it never acts, because a probability divided by 5 is at most 20%.
<span class="nb-credit">Data: Van Calster et al. (2025), <a href="https://github.com/benvancalster/PerfMeasuresOverview">case-study predictions and outcomes</a>. Figure drawn for this notebook.</span></figcaption>
</figure>

Look at the grey curve. Dividing every risk by 5 leaves the ranking, and so the AUC, untouched. But a woman to whom the model gave 40% now gets 8% and falls below the 10% threshold. There the model now misses 119 of the 434 cancers, and its net benefit falls to 0.347, below acting on everyone. **A badly calibrated model can be worse than no model.** Accuracy and F1 do not protect you either. When Van Calster et al. corrected ADNEX's probabilities, which were too low for these patients, net benefit at 10% barely changed, while accuracy *fell* from 0.79 to 0.69. Higher probabilities put more women above 10%, so fewer cancers are missed and more operations are needless. Accuracy counts both mistakes as equal, and here they are not.

Net benefit has limits. If two nurses can see 20 patients a day, the useful number is how many real cases are among those 20. And it assumes that acting on a true case helps, which no test set can show.

## The person in the loop

"A human makes the final decision" sounds like a safety net. It is a claim to test. Vaccaro et al. (2024) pooled 106 experiments that measured people alone, AI alone, and both together (Figure 2). On average, people with AI did better than people alone, but *worse* than the better of the two alone. When the AI was the stronger partner, adding a person lowered performance. When the person was stronger, the pair beat both.

<figure class="nb-fig">
<img src="/assets/img/notebook/evaluating-in-practice-human-ai.png" alt="Forest plot with two columns. Human-AI synergy, compared with the best of human or AI alone: all effects about minus 0.23; AI better alone minus 0.54; human better alone plus 0.46; creation tasks plus 0.19 with an interval crossing zero; decision tasks minus 0.27. Human augmentation, compared with the human alone: all effects positive, about 0.64 overall." width="680" loading="lazy">
<figcaption>Figure 2. Left: the human-AI pair compared with the better of the two alone. Right: the pair compared with the human alone. Values above zero favour the pair. Each value is an effect size, a difference in performance divided by how much the results usually vary, so that different experiments can be averaged; n counts effect sizes, not people. The pair usually beats the human, but not the better partner, especially in tasks that require choosing between options.
<span class="nb-credit">Source: Vaccaro, Almaatouq and Malone (2024), <a href="https://doi.org/10.1038/s41562-024-02024-1">When combinations of humans and AI are useful</a>, Fig. 2 (first rows and axis only). CC BY 4.0.</span></figcaption>
</figure>

Why would a pair lose to one of its members? Because the person must know *when* the machine is wrong. If they cannot tell, they overrule good advice and accept bad advice. Accepting bad advice because a machine gave it is called **automation bias**. In one experiment, 27 radiologists read mammograms with suggestions from a supposed AI, some deliberately wrong. With a correct suggestion, all groups were right about 80% of the time. With a wrong one, the least experienced were right 20% of the time, and the very experienced only 46% (Dratsch et al., 2023).

So measure three things: the person, the model, and the person *with* the model. Include cases where the model is wrong, and count how often people catch it.

## Testing in the real world

**First, silently.** In a *silent trial*, or *shadow deployment*, the model runs on live data and nobody sees its output. This shows whether inputs arrive in time, how many alerts there would be, and how the model does on cases nobody selected. It cannot show how people will react.

**Then, with a control group.** Only a comparison with and without the model, ideally randomized, shows its effect ([[Causal Inference]]). Recent trials show three patterns:

- **The value can lie somewhere unexpected.** In a Swedish trial with 105,934 women, AI helped decide whether one or two radiologists should read each mammogram. Cancers that surfaced between screenings, which the screening may have missed, were no more frequent with AI: 1.55 per 1,000 women against 1.76 without it (Gommers et al., 2026). And there were 44% fewer readings to do (Hernström et al., 2025). So the clear gain was in the radiologists' time.
- **A good score can change nothing.** On one hospital ward, 10,422 visits were randomized to beds with or without a display of predicted risk. A large jump in the risk score did go with a hospital stay twice as long. Outcomes did not improve (Keim-Malpass et al., 2026). The display did not ask anyone to do anything in particular.
- **Strong alone, weak in use.** Language models given written medical cases named a relevant condition in 95% of them. Members of the public using the *same* models did so in fewer than 35%, no better than people using whatever source they liked (Bean et al., 2026). They left out details or did not follow correct suggestions. Benchmarks ([[Evaluating LLMs]]) did not predict this.

Choose the outcome with care. In a trial of a language-model assistant in Kenyan clinics, with 9,691 patients, records and treatment plans were clearly better, but the number of failed treatments did not clearly fall: the odds ratio was 0.77, with an interval from 0.55 to 1.08 (Agweyu et al., 2026). The odds are failures divided by non-failures; a ratio of 0.77 means 23% lower odds with the assistant, and 1 means no difference, which the interval still includes. Only about 2% of treatments failed, so proving a modest benefit needs a far larger trial. This is the usual dilemma: the outcome people care about is rare, and the one that is easy to measure may not matter. Report both, and say in advance which one decides.

## After launch, the model changes the data

**Some labels disappear.** A bank blocks a suspicious payment. Was it fraud? Nobody will ever know. Decisions determine which outcomes you see, the **selective labels** problem (Lakkaraju et al., 2017). One remedy is to let a small random share through. Stripe has described doing this with 5% of the payments it would have blocked. Say 50 such payments go through and 35 turn out to be fraud (invented numbers). They were chosen at random, so the same share, $$35/50 = 70\%$$, should hold approximately for all payments the model wanted to block. The random share costs money, and it is the price of knowing whether the model works.

**Success can look like failure.** A prediction that changes what happens is called **performative** (Perdomo et al., 2020). Figure 3 shows a simple case: everyone with a risk above 20% gets an action that lowers it. The better the action works, the fewer bad outcomes there are, and the worse the model *appears*, because the people it warned about are now fine. Someone may switch it off, or retrain it on the new data and teach it that those people were never at risk.

<figure class="nb-fig">
<svg viewBox="0 0 620 270" width="620" role="img" aria-label="Left: bad outcomes per 1,000 fall as the action removes more risk. Right: the AUC and the precision of alerts fall at the same time">
<line class="ax" x1="55" y1="215" x2="270" y2="215"/><line class="ax" x1="55" y1="215" x2="55" y2="35"/>
<text class="ts" text-anchor="end" x="49" y="219.0">0</text><line class="grid" x1="55" y1="215.0" x2="270" y2="215.0"/>
<text class="ts" text-anchor="end" x="49" y="160.7">40</text><line class="grid" x1="55" y1="156.7" x2="270" y2="156.7"/>
<text class="ts" text-anchor="end" x="49" y="102.3">80</text><line class="grid" x1="55" y1="98.3" x2="270" y2="98.3"/>
<text class="ts" text-anchor="end" x="49" y="44.0">120</text><line class="grid" x1="55" y1="40.0" x2="270" y2="40.0"/>
<text class="ts tc" x="55.0" y="231">0%</text>
<text class="ts tc" x="108.8" y="231">20%</text>
<text class="ts tc" x="162.5" y="231">40%</text>
<text class="ts tc" x="216.2" y="231">60%</text>
<text class="ts tc" x="270.0" y="231">80%</text>
<text class="t tc" x="162" y="253">risk removed by the action</text>
<path class="c3 thick" d="M55.0,69.2 L68.4,71.9 L81.9,74.6 L95.3,77.4 L108.8,80.1 L122.2,82.9 L135.6,85.6 L149.1,88.3 L162.5,91.1 L175.9,93.8 L189.4,96.6 L202.8,99.3 L216.3,102.1 L229.7,104.8 L243.1,107.5 L256.6,110.3 L270.0,113.0"/>
<text class="tb tc" x="162" y="20">bad outcomes per 1,000</text>
<line class="ax" x1="365" y1="215" x2="580" y2="215"/><line class="ax" x1="365" y1="215" x2="365" y2="35"/>
<text class="ts" text-anchor="end" x="359" y="219.0">0</text><line class="grid" x1="365" y1="215.0" x2="580" y2="215.0"/>
<text class="ts" text-anchor="end" x="359" y="175.2">0.2</text><line class="grid" x1="365" y1="171.2" x2="580" y2="171.2"/>
<text class="ts" text-anchor="end" x="359" y="131.5">0.4</text><line class="grid" x1="365" y1="127.5" x2="580" y2="127.5"/>
<text class="ts" text-anchor="end" x="359" y="87.8">0.6</text><line class="grid" x1="365" y1="83.8" x2="580" y2="83.8"/>
<text class="ts" text-anchor="end" x="359" y="44.0">0.8</text><line class="grid" x1="365" y1="40.0" x2="580" y2="40.0"/>
<text class="ts tc" x="365.0" y="231">0%</text>
<text class="ts tc" x="418.8" y="231">20%</text>
<text class="ts tc" x="472.5" y="231">40%</text>
<text class="ts tc" x="526.2" y="231">60%</text>
<text class="ts tc" x="580.0" y="231">80%</text>
<text class="t tc" x="472" y="253">risk removed by the action</text>
<path class="c1 thick" d="M365.0,48.0 L378.4,49.1 L391.9,50.2 L405.3,51.4 L418.8,52.5 L432.2,53.8 L445.6,55.0 L459.1,56.3 L472.5,57.7 L485.9,59.1 L499.4,60.5 L512.8,62.0 L526.2,63.6 L539.7,65.3 L553.1,67.0 L566.6,68.8 L580.0,70.7"/>
<path class="c2 thick" d="M365.0,153.7 L378.4,156.8 L391.9,159.8 L405.3,162.9 L418.8,166.0 L432.2,169.0 L445.6,172.1 L459.1,175.2 L472.5,178.2 L485.9,181.3 L499.4,184.4 L512.8,187.4 L526.2,190.5 L539.7,193.6 L553.1,196.6 L566.6,199.7 L580.0,202.7"/>
<text class="tb tc" x="472" y="20">measured model quality</text><text class="t" x="477.9" y="94.7">AUC</text><text class="t" x="459.1" y="158.1">precision of alerts</text>
</svg>
<figcaption>Figure 3. A useful model that appears to decay (computed). Risks are spread around a mean of 10%, and people above 20% receive an action that removes part of their risk. If the action removes half of it, bad outcomes fall from 100 to 81 per 1,000 (left). The precision of the alerts, the share of warned people who do have a bad outcome, is also halved, from 28% to 14%, and the AUC falls from 0.76 to 0.71 (right).</figcaption>
</figure>

**Harm can look like success.** Suppose a scarce treatment goes only to patients with a good predicted outcome. The others do worse without it, and the prediction comes true. The AUC may even *rise* while patients are harmed: a **self-fulfilling prophecy** (Van Amsterdam et al., 2025). So a change in AUC after launch cannot tell you by itself whether the model helps. You need a comparison group.

In daily monitoring, start with the fast and simple signals: missing fields, changed units, the number of alerts, how often people follow them. Much of what looks like a change in the world is a bug in one's own pipeline, the steps that collect and prepare the inputs (Huyen, 2022), so check that before retraining. Calibration and outcomes come later, as fast as the labels arrive. Decide *before* launch who looks at these numbers and what makes you switch the model off.

## A plan you can use

| Stage | Main question | Stop if |
|---|---|---|
| 1. One-sentence use | Who does what differently? | Nobody can say |
| 2. Internal validation | Better than a simple baseline, without leakage? | A plain rule does as well |
| 3. External validation | Calibrated and useful *here*? | Net benefit is below acting on everyone or on no one |
| 4. Silent run | Do inputs arrive in time? How many alerts? | More alerts than people can handle |
| 5. Test with users | Is the person better with the model? | People cannot catch its errors |
| 6. Randomized rollout | Does the outcome improve? | Harm, or too little gain for the cost |
| 7. Monitoring | Does it still help? | A limit agreed in advance is crossed |

Not every model needs all seven. A film recommender can go from step 2 to a randomized test quickly; a model that decides on treatment or credit should earn every step. When you report, include the moment of prediction, who was left out, the number of cases *with* the outcome, results per site and per group ([[Fairness in Machine Learning]]), and uses you have *not* tested.

## Check yourself
<details class="nb-check" markdown="1">
<summary markdown="span">Of 1,000 machines, 50 have a fault. A model flags 40 faulty and 110 healthy ones. You would accept 19 needless inspections to catch one fault. Is the model worth using?</summary>

The threshold is $$p_t = 1/(19 + 1) = 0.05$$ and the exchange rate $$0.05/0.95 = 1/19$$. The model flags $$40/1000 = 0.040$$ true and $$110/1000 = 0.110$$ false cases, so $$\mathrm{NB} = 0.040 - 0.110/19 = 0.034$$. Inspecting every machine finds all 50 faults at the price of 950 needless inspections, which gives $$0.050 - 0.950/19 = 0$$, and inspecting none gives 0. The model is the best of the three.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Two models have the same AUC. How can one be worse than having no model?</summary>

AUC depends only on the ranking. If a model's probabilities are far too low, a user who acts above 10% acts too rarely and misses many real cases, like the grey curve in Figure 1. Recalibrating on local data can fix this without changing the AUC.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Six months after launch, the precision of an alert has fallen from 30% to 15%. A colleague wants to retrain on the recent data. What could go wrong?</summary>

Perhaps the alert works: people act on it, the bad outcome is prevented, and true alarms are recorded as false. Retraining on those labels teaches the model that such cases are safe. First look for faults in the input data, check whether people act on the alert, and compare outcomes with a group without the model.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A chatbot scores 95% on a professional exam. Your company wants to offer it to customers for advice. Which study would you run?</summary>

The 95% says that the model knows the answers when the question is complete. Customers forget details, misread replies and may ignore good advice. Run a randomized study with real users and realistic problems: one group with the chatbot, one with the sources they use now. Measure what the users *decide*.
</details>

## Learn more
- Chip Huyen (2022), [Data Distribution Shifts and Monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html), notes for Stanford's [CS 329S](https://stanford-cs329s.github.io/syllabus.html) — feedback loops and what to monitor.
- Christian Kästner, [Machine Learning in Production](https://mlip-cmu.github.io/book/) — the book of the CMU course, free online; read the chapters on model quality and on testing in production.
- Vickers, Van Calster and Steyerberg (2019), [A simple, step-by-step guide to interpreting decision curve analysis](https://doi.org/10.1186/s41512-019-0064-7) — start here for net benefit; [the original paper](https://doi.org/10.1177/0272989X06295361) is Vickers and Elkin (2006).
- The *BMJ* guide of 2024 to evaluating prediction models: [part 1, overview](https://doi.org/10.1136/bmj-2023-074819), [part 2, external validation](https://doi.org/10.1136/bmj-2023-074820), [part 3, sample size](https://doi.org/10.1136/bmj-2023-074821) (Riley et al.).
- Van Calster et al. (2025), [32 performance measures compared](https://doi.org/10.1016/j.landig.2025.100916) ([preprint](https://arxiv.org/abs/2412.10288)) — which ones reward the right probabilities.
- Tests that misled: [Kapoor and Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804) on leakage, [Usher-Smith et al. (2016)](https://doi.org/10.1136/bmj.i3139) on the spectrum effect, [Wong et al. (2021)](https://doi.org/10.1001/jamainternmed.2021.2626) and [Kamran et al. (2024)](https://doi.org/10.1056/aioa2300032) on the sepsis alert, [Zech et al. (2018)](https://arxiv.org/abs/1807.00431) on X-rays.
- Good scores, unclear benefit: [Bernardi et al. (2019)](https://doi.org/10.1145/3292500.3330744) at Booking.com, [Perdomo et al. (2023)](https://arxiv.org/abs/2304.06205) in schools.
- People and AI: [Vaccaro et al. (2024)](https://doi.org/10.1038/s41562-024-02024-1), [Dratsch et al. (2023)](https://doi.org/10.1148/radiol.222176).
- Randomized trials: [Hernström et al. (2025)](https://doi.org/10.1016/S2589-7500(24)00267-X) and [Gommers et al. (2026)](https://doi.org/10.1016/S0140-6736(25)02464-X) on mammography, [Keim-Malpass et al. (2026)](https://doi.org/10.1038/s41598-026-39051-z) on a hospital ward, [Bean et al. (2026)](https://doi.org/10.1038/s41591-025-04074-y) on the public using LLMs, [Agweyu et al. (2026)](https://doi.org/10.1038/s41591-026-04503-6) in Kenyan clinics.
- After launch: [Perdomo et al. (2020)](https://arxiv.org/abs/2002.06673) on performative prediction, [Van Amsterdam et al. (2025)](https://doi.org/10.1016/j.patter.2025.101229) on self-fulfilling prophecies, [Lakkaraju et al. (2017)](https://doi.org/10.1145/3097983.3098066) on selective labels, and [Stripe's slides](https://www.slideshare.net/MichaelManapat/counterfactual-evaluation-of-machine-learning-models) on random holdouts.
- What to report: [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378) for clinical models, and [Model Cards](https://arxiv.org/abs/1810.03993) (Mitchell et al., 2019) for any model.
