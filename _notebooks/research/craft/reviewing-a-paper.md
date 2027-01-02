---
title: Reviewing a Paper
updated: 2027-01-02
order: 2
tags: [research-craft, reviewing, critical-thinking]
aliases: [Peer Review, Critical Reading, Becoming a Good Reviewer]
---
> **Why it matters.** Reviewing is a good way to train your judgement. You must decide what a paper really claims, whether its evidence supports that, and which of your doubts could change the verdict. Then you defend your answer in writing. The same habits help you find the weak points in your own project before somebody else does.

**Builds on:** [[Reading Papers]] · [[Experiments and Statistics]]<br>**Leads to:** [[Reimplementing a Paper]] · [[Writing a Paper]] · [[Evaluating LLMs]]
{: .nb-path}

## What a review is for

Before a conference or journal accepts a paper, a few other researchers read it and write **reviews**. A review has two readers. The **editor** (at a journal) or **area chair** (at a conference) must decide whether to accept the paper, and needs to know what the paper adds and whether it can be trusted. The **authors** need to know what to fix. A review that only says "weak accept, nice paper" (a weak accept is a score just above the line for acceptance) helps neither, because it gives no reasons. A list of twenty small complaints does not help either, because it does not say which of them matter.

A useful stance comes from Jakob Foerster and Tim Rocktäschel: for a while, see yourself as a collaborator on the paper, but an unusually critical one, who looks for holes so that they can be closed. Two other stances are easy to fall into, and both decide before looking at the evidence. The *prosecutor* collects faults to justify a rejection. The *fan* is impressed by the topic, the authors or the size of the experiment, and stops checking.

Being critical is not the same as being negative. It means that your belief in each claim is as strong as the evidence for it, no more and no less. Sometimes the critical conclusion is "this is right, and it matters more than the authors say".

## Read for the goal first

The tempting way to review is to read from start to end, write down every objection, and turn the list into a score. Michael Bernstein's research course at Stanford (CS 197) warns that this produces nitpicking: a list of problems that does not say which ones affect the paper's main contribution. He proposes three questions instead, in this order:

1. **What goal is the paper trying to achieve?** You may have to work this out, because authors do not always say it well.
2. **How well does it achieve that goal?**
3. **How could it have achieved the goal better?**

In practice this takes three passes, similar to those in [[Reading Papers]]:

| Pass | What you do | What you write down |
| --- | --- | --- |
| **Skim**, under an hour | Title, abstract, introduction, figures, conclusion | The goal and the main claims, in your own words. What evidence would convince you? |
| **Read closely**, several hours | Every section, with the appendix when a claim depends on it | For each claim: where the evidence is, and your doubts |
| **Compare**, as needed | The two or three closest earlier papers | What is really new, and whether the comparison is fair |

The last question of the first pass is the important one. **Decide what evidence you would need before you look at the evidence.** For a method that claims to be faster, for example, you might write down "training time on the same GPU". If the paper then shows a well-made table that counts only the number of operations, you will notice that the time is missing. Without the written note it is easy to accept the table that happens to be there.

Foerster and Rocktäschel suggest reserving 6 to 12 hours per paper, and more for your first ones. If you do not have the time or the background, decline early, or tell the area chair which part you cannot judge.

## How to think while you read

The running example is invented. A paper called *Easy First* trains a speech recognizer by showing it the easy recordings before the hard ones. A larger, already trained recognizer decides which recordings are easy. The abstract says:

> Training on easy examples first lowers the word error rate from 12.0% to 11.4% and makes the model more robust to noise, because easy examples give cleaner gradients early in training.

The word error rate counts the words the recognizer gets wrong, misses or adds, relative to the number of words that were spoken. At 12.0%, it makes 12 such errors for every 100 spoken words. Lower is better. The **gradients** are the signals from the training examples that say how to change the model's weights, and "cleaner" means that they vary less at random from one batch of examples to the next.

The experiments section of this invented paper adds three facts that we will use below. The new method was run with 12 different settings, such as how long to stay with the easy recordings, and the best one is reported. The baseline, which trains in random order, was run with one setting. Every result comes from a single training run.

### Say it better than the authors did

The philosopher Daniel Dennett recommends a set of rules that he credits to Anatol Rapoport. Before criticizing, restate the other side's position so clearly and fairly that they would thank you for it, list what you agree with, and say what you learned from them. Only then criticize.

This is polite, but the main benefit is to you. If you cannot restate the idea, you have not understood it, and your objection may be to something the paper never said. For *Easy First*, a fair restatement is: "The order of training examples is a free choice that most people leave to chance. This paper asks whether a stronger model can choose a better order."

### Split it into claims

The sentence from the abstract contains three different claims:

- **A number:** the error rate falls from 12.0% to 11.4%.
- **A generalization:** the model is more robust to noise.
- **A cause:** it works *because* of cleaner gradients.

Each needs its own evidence. The number needs a fair comparison with the baseline. The generalization needs a test on noisy recordings. The cause needs an experiment that changes how much the gradients vary and nothing else. Suppose the paper contains one table, with error rates on clean recordings. That table can support only the number. It contains no noisy recordings and no measurement of gradients, so the other two claims have no evidence at all. You found that without any expert knowledge of speech.

Question every statement in the paper in this way, even a small one in the method section. Is it clear? Why is it a reasonable thing to do? Does the paper support it fully, or only partly? Would it still make sense outside the paper, with real data and limited computing time? Is it close to something already proposed? Each answer usually raises the next question. Keep going until you are satisfied, or until only the authors can answer.

### Look for a rival explanation

If you take only one habit from this note, take this one. For the central result, ask: **if the authors' explanation were wrong, what else could produce the same table?** Then check whether the paper rules it out. For the drop from 12.0% to 11.4% in *Easy First* there are at least four other explanations:

| Rival explanation | Why it is plausible here | What would rule it out |
| --- | --- | --- |
| **Unequal effort** | The new method was tried with 12 settings, the baseline with one | The same number of settings tried for both |
| **Chance** | One training run per method, and two runs of the same method also differ | Several runs with different random seeds, and a confidence interval for each result |
| **Extra information** | The larger model was trained on far more data. Its judgement of what is easy passes on some of what it learned there, which the baseline never gets | A difficulty score that uses no outside model |
| **Something simpler** | A short recording has fewer words to get wrong, so the easy ones may mostly be the *short* ones | Sorting by length alone |

Ask about these four in any machine learning paper that reports a better score: tuning, chance, extra information (or test data that leaked into training), and a simpler cause. The last row also shows why knowing earlier work matters. Sorting speech recordings by length in the first epoch (the first pass over the training data) is a known trick. The speech recognizer Deep Speech 2 did it in 2015. Its word error rate on development data, which is data held out for making choices, was 9.52% with sorting and 9.78% without it (Amodei et al., 2015). That order can help is therefore already known. The open question for *Easy First* is whether an order chosen by a larger model beats sorting by length.

### Put a number on your doubt

"The gain may be due to chance" is easy to write about any paper. A short calculation tells you whether to insist on it.

The calculation needs to know how much the error rate changes from run to run. The paper does not say, so look for it in similar papers or ask the authors. Here we assume a standard deviation of 0.3 percentage points, which means that single runs typically land about 0.3 points above or below their mean. The authors of *Easy First* tried 12 settings and reported the best. Suppose also that none of the 12 is truly better than the baseline.

The 12 scores still differ. By luck, some settings look better than the baseline and some look worse, and the authors report the best one. So the paper shows a gain although nothing has improved.

How large is this gain? Treat the 12 scores as 12 random numbers from a normal distribution (the bell curve), all centred on the baseline's true score, and none influencing another. The best of 12 such numbers lies on average 1.63 standard deviations on the good side of the centre. Figure 1 shows this value for other counts as well. One standard deviation is 0.3 points here, so

$$
1.63 \times 0.3 \approx 0.49 \text{ points}.
$$

The paper reports a gain of 12.0 − 11.4 = 0.6 points. Picking the best of 12 already explains about 0.49 of them, if the choice was made on the same test score that is reported. If it was made on separate validation data, the lucky part does not carry over to the test score, and this argument falls away.

Now the comment is backed by a number, and it also says what to do: repeat the best setting and the baseline with new seeds. The setting was chosen for its luck in the old runs, and new runs do not repeat that luck. The opposite can happen too. If the gain were 3 points, luck would still explain only about 0.49 of them, and you should drop the complaint.

<figure class="nb-fig">
<svg viewBox="0 0 620 284" width="620" role="img" aria-label="Expected gain by luck against the number of settings tried. It rises from 0 at one setting to 1.16 at 5, 1.63 at 12 and 2.04 at 30 standard deviations">
<line class="ax" x1="60" y1="230" x2="580" y2="230"/>
<text class="ts" text-anchor="end" x="52" y="234">0</text>
<line class="grid" x1="60" y1="185.0" x2="580" y2="185.0"/>
<text class="ts" text-anchor="end" x="52" y="189.0">0.5</text>
<line class="grid" x1="60" y1="140" x2="580" y2="140"/>
<text class="ts" text-anchor="end" x="52" y="144">1</text>
<line class="grid" x1="60" y1="95.0" x2="580" y2="95.0"/>
<text class="ts" text-anchor="end" x="52" y="99.0">1.5</text>
<line class="grid" x1="60" y1="50" x2="580" y2="50"/>
<text class="ts" text-anchor="end" x="52" y="54">2</text>
<text class="ts tc" x="60.0" y="248">1</text>
<text class="ts tc" x="131.7" y="248">5</text>
<text class="ts tc" x="257.2" y="248">12</text>
<text class="ts tc" x="400.7" y="248">20</text>
<text class="ts tc" x="580.0" y="248">30</text>
<path class="c1 thick" d="M60.0 230.0 L77.9 179.2 L95.9 153.8 L113.8 137.3 L131.7 125.3 L149.7 115.9 L167.6 108.3 L185.5 101.9 L203.4 96.3 L221.4 91.5 L239.3 87.2 L257.2 83.3 L275.2 79.8 L293.1 76.7 L311.0 73.7 L329.0 71.0 L346.9 68.5 L364.8 66.2 L382.8 63.9 L400.7 61.9 L418.6 59.9 L436.6 58.1 L454.5 56.3 L472.4 54.7 L490.3 53.1 L508.3 51.5 L526.2 50.1 L544.1 48.7 L562.1 47.4 L580.0 46.1"/>
<circle class="f2" cx="131.7" cy="125.3" r="5"/>
<text class="t" x="139.7" y="145.3">1.16</text>
<circle class="f2" cx="257.2" cy="83.3" r="5"/>
<text class="t" x="265.2" y="103.3">1.63</text>
<text class="t" x="60" y="24">gain by luck (standard deviations)</text>
<text class="t tc" x="320" y="272">settings tried, all equally good</text>
</svg>
<figcaption>Figure 1. The gain you should expect from luck alone when the best of several equally good settings is reported (computed, for independent normal scores). At 12 settings it is 1.63 standard deviations. The first few extra settings add the most luck: picking the better of 2 already gives 0.56 standard deviations, while going from 20 to 30 settings adds only 0.17.</figcaption>
</figure>

### Look for what is not there

Mistakes on the page are easier to see than things that are missing. An experiment at the BMJ, a medical journal, shows how hard reviewing is. Researchers inserted nine major errors into each of three papers and sent them to several hundred of the journal's reviewers. On average the reviewers reported about three of the nine (Schroter et al., 2008).

Figure 2 shows which ones. The error found most often was a flaw in the main design: the way people were assigned to the groups being compared was biased, so the groups may have differed from the start. 58% of reviewers reported it. Only 29% reported that the abstract disagreed with the results, and only 7% that the text disagreed with the tables. Those last two errors need no medical knowledge. You find them by comparing the numbers in two places.

<figure class="nb-fig">
<svg viewBox="0 0 640 316" width="640" role="img" aria-label="Bar chart of the share of reviewers who reported each inserted error, from 58 percent for biased assignment to groups down to 7 percent for text that disagrees with tables">
<line class="ax" x1="240" y1="14" x2="240" y2="288"/>
<text class="ts tc" x="240" y="306">0%</text>
<line class="grid" x1="360" y1="14" x2="360" y2="288"/>
<text class="ts tc" x="360" y="306">20%</text>
<line class="grid" x1="480" y1="14" x2="480" y2="288"/>
<text class="ts tc" x="480" y="306">40%</text>
<line class="grid" x1="600" y1="14" x2="600" y2="288"/>
<text class="ts tc" x="600" y="306">60%</text>
<rect class="f1" x="240" y="20" width="348" height="18"/>
<text class="t" text-anchor="end" x="230" y="34">biased assignment to groups</text>
<text class="t" x="594" y="34">58%</text>
<rect class="f1" x="240" y="47" width="258" height="18"/>
<text class="t" text-anchor="end" x="230" y="61">conclusions go too far</text>
<text class="t" x="504" y="61">43%</text>
<rect class="f1" x="240" y="74" width="258" height="18"/>
<text class="t" text-anchor="end" x="230" y="88">low response rate</text>
<text class="t" x="504" y="88">43%</text>
<rect class="f1" x="240" y="101" width="228" height="18"/>
<text class="t" text-anchor="end" x="230" y="115">counts of people do not match</text>
<text class="t" x="474" y="115">38%</text>
<rect class="f1" x="240" y="128" width="198" height="18"/>
<text class="t" text-anchor="end" x="230" y="142">study poorly justified</text>
<text class="t" x="444" y="142">33%</text>
<rect class="f1" x="240" y="155" width="180" height="18"/>
<text class="t" text-anchor="end" x="230" y="169">measure not shown to be valid</text>
<text class="t" x="426" y="169">30%</text>
<rect class="f1" x="240" y="182" width="174" height="18"/>
<text class="t" text-anchor="end" x="230" y="196">abstract disagrees with results</text>
<text class="t" x="420" y="196">29%</text>
<rect class="f1" x="240" y="209" width="168" height="18"/>
<text class="t" text-anchor="end" x="230" y="223">no reason for the sample size</text>
<text class="t" x="414" y="223">28%</text>
<rect class="f1" x="240" y="236" width="144" height="18"/>
<text class="t" text-anchor="end" x="230" y="250">people left out of the analysis</text>
<text class="t" x="390" y="250">24%</text>
<rect class="f2" x="240" y="263" width="42" height="18"/>
<text class="t" text-anchor="end" x="230" y="277">text disagrees with tables</text>
<text class="t" x="288" y="277">7%</text>
<rect class="f1" x="470" y="236" width="12" height="12"/>
<text class="ts" x="488" y="246">major</text>
<rect class="f2" x="470" y="258" width="12" height="12"/>
<text class="ts" x="488" y="268">minor</text>
</svg>
<figcaption>Figure 2. Share of reviewers who reported each planted error, averaged over three papers and three study groups: the nine major errors, and one of the five minor ones (orange).
<span class="nb-credit">Data: Schroter et al. (2008), <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC2586872/">What errors do peer reviewers detect, and does training improve their ability to detect them?</a>, Table 5. Unweighted average. Figure drawn for this notebook.</span></figcaption>
</figure>

So do not trust that you will notice such things while reading. Use a short checklist, at the end, when you think you are finished:

- Do the numbers in the abstract, the text and the tables agree?
- Which comparison would a sceptic expect, and is it there?
- Are failures shown, or only averages and chosen examples?
- How many runs were made, how many settings were tried for each method, and was the test set used to choose between them? ([[Experiments and Statistics]])
- Does the conclusion reach further than the data: other languages, larger models, real users?

### Doubt yourself as well

Your own score also depends partly on chance and taste. In 2014 the machine learning conference NeurIPS had some of its papers judged by two separate groups of reviewers, to see how much they agree. When that experiment was analysed again, about half of the variation in reviewers' quality scores came from the reviewers' personal opinions and not from the papers (Cortes and Lawrence, 2021). One source of such opinions is the quick objection that fits almost any paper. The guidelines of ACL Rolling Review, the shared review system of the large conferences on language processing, list objections of this kind, which experienced reviewers also make. Before you write one of them, ask what it would take to make it a real one:

| Reflex | What is wrong with it | When it is fair |
| --- | --- | --- |
| "Not novel" | Without a reference, nobody can check it | You name the paper and the part that overlaps |
| "Not state of the art" (not the best score so far) | A paper can teach something without having the best score | The authors claim to have the best score |
| "Too simple" | Simple methods are easier to use and to trust | There is an even simpler method, and the paper does not compare with it |
| "Obvious" | Many findings look obvious once you know them | You can point to where it was already tested |
| "They should also try X" | There is always another experiment | A claim fails without X |
| "The authors admit a limitation" | You punish honesty | The limitation defeats the main claim |

Two more checks. Would you raise this objection if the result had agreed with what you believe? Would you raise it if the paper came from a group you admire? If either answer is no, the objection comes from you and not from the paper.

## Decide what matters

By now you have a page of doubts, and they are not equal. Sort each one with two questions: does it threaten a central claim, and what would settle it (Figure 3)?

<figure class="nb-fig">
<svg viewBox="0 0 680 246" width="680" role="img" aria-label="Decision diagram. A doubt first meets the question whether it threatens a central claim. If not, it is a minor point or suggestion. If yes, the next question is what would settle it: the paper already does, so drop it; a short answer would, so ask a question; new evidence or a weaker claim is needed, so it is a main concern">
<rect class="fm" x="4" y="84" width="108" height="52" rx="4"/>
<text class="tb tc" x="58.0" y="106.0">one doubt</text>
<text class="t tc" x="58.0" y="124.0">from your notes</text>
<line class="cm" x1="112" y1="110" x2="144" y2="110"/>
<path class="cm" d="M137 105 L144 110 L137 115"/>
<rect class="f1" fill-opacity="0.16" x="146" y="84" width="124" height="52" rx="4"/>
<text class="t tc" x="208" y="106">Does it threaten</text>
<text class="t tc" x="208" y="124">a central claim?</text>
<line class="cm" x1="270" y1="110" x2="314" y2="110"/>
<path class="cm" d="M307 105 L314 110 L307 115"/>
<text class="ts tc" x="292" y="102">yes</text>
<rect class="f1" fill-opacity="0.16" x="316" y="84" width="124" height="52" rx="4"/>
<text class="t tc" x="378" y="106">What would</text>
<text class="t tc" x="378" y="124">settle it?</text>
<line class="cm" x1="208" y1="136" x2="208" y2="182"/>
<path class="cm" d="M203 175 L208 182 L213 175"/>
<text class="ts" x="216" y="162">no</text>
<rect class="fm" x="146" y="184" width="124" height="52" rx="4"/>
<text class="tb tc" x="208.0" y="206.0">minor point</text>
<text class="t tc" x="208.0" y="224.0">or suggestion</text>
<path class="cm" d="M456 110 V36 H466"/>
<line class="cm" x1="464" y1="36" x2="474" y2="36"/>
<path class="cm" d="M467 31 L474 36 L467 41"/>
<rect class="fm" x="476" y="10" width="200" height="52" rx="4"/>
<text class="ts tc" x="576" y="30">the paper already does</text>
<text class="tb tc" x="576" y="49">drop it</text>
<line class="cm" x1="440" y1="110" x2="474" y2="110"/>
<path class="cm" d="M467 105 L474 110 L467 115"/>
<rect class="f1" fill-opacity="0.16" x="476" y="84" width="200" height="52" rx="4"/>
<text class="ts tc" x="576" y="104">a short answer</text>
<text class="tb tc" x="576" y="123">question to the authors</text>
<path class="cm" d="M456 110 V184 H466"/>
<line class="cm" x1="464" y1="184" x2="474" y2="184"/>
<path class="cm" d="M467 179 L474 184 L467 189"/>
<rect class="f2" fill-opacity="0.16" x="476" y="158" width="200" height="52" rx="4"/>
<text class="ts tc" x="576" y="178">new evidence, or a weaker claim</text>
<text class="tb tc" x="576" y="197">main concern</text>
</svg>
<figcaption>Figure 3. Sorting a doubt (schematic). Only the doubts that end in the bottom right box should decide whether you recommend to accept or reject the paper.</figcaption>
</figure>

For *Easy First*:

- **Main concern:** the new method got 12 settings and the baseline one, with a single run each. If the gain is chance, the paper's main result is gone.
- **Main concern:** no comparison with sorting by length. If that does equally well, the larger model is not needed.
- **Fix the claim:** robustness to noise was never tested. The authors can test it or delete the sentence.
- **Question:** was the best setting chosen on the test data?
- **Minor:** the paper's Figure 2 has no axis label.

Keep the list of main concerns short. In a list of fifteen points the important ones are hard to find, and the authors may answer the twelve easy ones and leave out the three that matter.

Then judge the value of the paper separately from its correctness. Conferences such as NeurIPS ask about four things: quality (is the work sound?), clarity (is it well explained?), significance (will others use it or build on it?) and originality (what is new?). A paper can be correct and add little, or be incomplete and change how people think. Ask what a reader could do or understand after this paper that they could not before.

## Write the review

The form differs between venues, but this order works almost everywhere:

1. **Summary.** Two to four neutral sentences. If the authors would not agree with them, you have misunderstood something, so reread the paper.
2. **Strengths.** Specific ones. They tell the area chair what would be lost if the paper is rejected.
3. **Main concerns**, most important first. For each: what the paper claims, what is missing, why it matters, and what would resolve it.
4. **Questions** whose answers could change your mind.
5. **Minor points**, marked as not affecting the decision.
6. **Recommendation** (accept or reject, often as a score), with the one or two reasons that decided it, and how sure you are. Say so if you do not know part of the field well.

A good comment tells the authors what they can do about it. A poor one does not:

| Instead of | Write |
| --- | --- |
| "The experiments are weak." | "Table 1 reports one run per method. Please report at least five seeds for the baseline and the best setting, because the 0.6-point gain is close to what picking the best of 12 runs gives by chance." |
| "Not novel." | "Deep Speech 2 (Section 3.3) already sorts by length in the first epoch. Please explain what a learned difficulty score adds, and compare with it." |
| "The writing is unclear." | "I could not tell whether 'difficulty' in Section 3 is computed once or updated during training. The cost in Section 5 depends on this." |
| "The authors failed to understand that..." | "The paper does not discuss..." Write about the paper, not the people. |

Here is a short but complete review of the invented paper:

> **Summary.** The paper asks whether the order of training examples, usually random, can be chosen by a stronger model. Recordings are scored by a larger recognizer and presented from easy to hard. On one dataset the word error rate falls from 12.0% to 11.4%.
>
> **Strengths.** The question is practical, and the method needs no change to the model. The description is clear enough that I could implement it.
>
> **Main concerns.** (1) The proposed method was tuned over 12 settings and the baseline over one, with one run each. With run-to-run variation of about 0.3 points, the best of 12 equal settings would look about 0.5 points better by chance. Equal tuning and five seeds for both would resolve this. (2) Easy recordings are likely to be short, and sorting by length is a known technique (Amodei et al., 2015). Without this baseline I cannot tell whether the larger model is needed. (3) The abstract claims robustness to noise, but all tests use clean recordings. Please test it or remove the claim.
>
> **Questions.** Was the best setting chosen on validation or test data? What does scoring the training set cost, compared with training?
>
> **Minor, not affecting my score.** Figure 2 has no label on the vertical axis.
>
> **Recommendation.** Reject in the current form, because the main result may be explained by tuning. I would raise my score if the gain holds under (1) and exceeds the baseline in (2). Confidence: high on the experiments, moderate on earlier work in speech.

It is polite, each statement in it can be checked against the paper, and it tells the authors exactly what would change the reviewer's mind. Its length is not what makes it good, although length does impress people. In a controlled experiment at NeurIPS 2022, people rated the quality of reviews on a 7-point scale. Some of the reviews had been made longer with text that added nothing, and these were rated almost half a point higher than the originals (Goldberg et al., 2023). So a long review, including your own, is not a sign of a good one.

## After the authors reply

At many conferences the authors can answer the reviews before the decision is made. Read their response as if you hoped to be wrong. For each concern, write whether it is resolved, partly resolved or open, and why. "I have read the response and keep my score" wastes the authors' work, because it does not say what was still missing. If you asked for three things and got all three, raise your score, or explain why you do not.

Then read the other reviews. If another reviewer saw something you missed, say so. If you disagree, argue from the paper and not from the scores. Changing your mind because of evidence is good reviewing. Changing it because you are outnumbered is not.

Some rules are not optional:

- **Confidentiality.** Do not share the paper or use its ideas before it is public.
- **Conflicts of interest.** Report it if you have a personal reason to favour or reject the paper, for example because an author is a colleague. Many venues hide the authors' names from reviewers, so do not search for them.
- **Language models.** Whether a large language model (LLM) such as ChatGPT may help with a review differs by venue and by year. At the conference ICML 2026 each reviewer was assigned either a rule that forbids LLMs or a rule that allows limited use. ICLR 2027 allows assistance but requires disclosure, along with the assessment you wrote yourself. Pasting a confidential paper into an outside service may break the first rule in this list. There is also a practical reason for care: when errors were planted in machine learning papers, three leading models with the same prompt found 64%, 44% and 11% of them (Zubeldia et al., 2026). So even the best of the three missed more than a third of the errors. And if the model forms the opinion, you do not practise forming one yourself.

## How to train

Can reviewing be learned? Two studies help to answer this. The BMJ experiment with the planted errors also gave some of its reviewers a short training, and this had only a slight effect on how many errors they found. The other experiment took place at the conference ICML in 2020. Volunteers, over 90% of them students or recent graduates, each reviewed a paper as a test. The 52 who wrote the best reviews were invited to join and guided through the process, and their reviews were rated *better* than those of the regular reviewers (Stelmakh et al., 2020). They were selected as well as guided, so the study does not show that guidance alone works. But it does show that you do not need to be senior to review well. Together the two studies suggest that one short course changes little, and that repeated practice with feedback is the better bet.

The difficulty is the feedback, since a reviewer rarely learns what they missed. These exercises create it:

**1. Review first, then compare.** Choose a paper on OpenReview, a website where conferences such as ICLR publish their papers together with the reviews. Do not look at the reviews yet. Write your own review, with a score. Then read the real reviews, the authors' reply and the final decision. For each point you missed, write down *why*: you did not know the earlier work, did not check the table, or believed the abstract. If you do only one exercise, do this one, because the real reviews tell you what you missed. They are not perfect, so also note where you think the reviewers were wrong.

**2. One claim in fifteen minutes.** Take one sentence from an abstract. Write three rival explanations and, for each, an experiment whose result would look different if it were true. Then see whether the paper did it.

**3. Predict before you look.** After the method section, stop. Write which experiments you expect and what results would convince you. Then turn the page and compare. An experiment on your list but not in the paper may be a gap in their evidence. An experiment in the paper but not on your list is an idea you can use next time.

**4. Argue both sides.** Write the strongest case for accepting the paper, then the strongest case for rejecting it, half a page each. If one side is much harder to write, look there for what you have not understood.

**5. Change roles.** Alec Jacobson and Colin Raffel run seminars where each student reads the same paper in a different role: peer reviewer, archaeologist (what came before and after), researcher (what comes next), practitioner (would you pay for it?), hacker (build a small version). With two or three friends you can do this every week. Alone, change role from paper to paper.

**6. Plant errors.** Swap papers with a friend after each of you has changed a few things: a number in the abstract, a missing baseline, a conclusion that goes too far. See how many you find. It is a small version of the BMJ experiment, and like those reviewers you will probably miss some.

**7. Review your own draft.** Leave it for a few days, then write a real review of it, with a recommendation. Each rival explanation you find tells you which experiment to run next.

A plan for two months, at three to four hours a week. A practice review can be shorter than a real one: one page, on the main claims only.

| Weeks | Practice | You are ready to move on when |
| --- | --- | --- |
| 1–2 | Exercise 2, four times a week, on papers you already know | You find a rival explanation without a prompt |
| 3–5 | Exercises 1 and 3, one paper a week | You find most of the main concerns the real reviewers agreed on |
| 6–7 | Exercises 4 and 5, one paper a week, with others if possible | You can defend a paper you dislike |
| 8 | Exercise 7, on your own work or a friend's | You change something because of it |

Keep a **log of misses**, one line each: the paper, what you missed, and the kind of miss. After ten papers a pattern appears. Some people never check tuning, others never open the appendix. Turn your three most common misses into questions at the top of your personal checklist. Then look for a first real review: for a workshop (a smaller meeting, often held next to a conference), or of a paper your supervisor is reviewing, if the venue allows you to help and your name is declared.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A paper says: "Our data-cleaning step improves accuracy from 81.0% to 82.1%, which shows that label noise was limiting the model." Name the separate claims, and a rival explanation for the second.</summary>

The first claim is a number: accuracy rises by 82.1 − 81.0 = 1.1 points. The second is a cause: label noise, meaning training examples with a wrong label, was holding the model back. But suppose the cleaning step removed the suspicious examples. Then it also made the dataset smaller, may have removed hard or unusual examples that were labelled correctly, and may have changed how many examples each class has. Any of these could have moved the score. Two experiments separate them. Remove the same number of examples from each class at random. If accuracy rises just as much, the labels were not the reason. Or correct the wrong labels without removing anything. If accuracy rises now, the labels were the reason.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Runs vary with a standard deviation of 0.2 points. The authors tried 5 variants and report the best, which is 0.9 points above the baseline. Is "this may be selection by chance" a main concern?</summary>

Not by itself. If all 5 variants were only as good as the baseline, the best of them would still look better by 1.16 standard deviations on average (read at 5 settings in Figure 1). One standard deviation is 0.2 points here, so luck gives about $$1.16 \times 0.2 = 0.23$$ points, about a quarter of the reported 0.9. You can ask for more seeds as an improvement. Then look for an explanation that could produce the whole 0.9, such as a poorly tuned baseline or extra information.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You wrote: "The method is tested only on images; the authors should add text and audio." When is this a main concern, and when is it a suggestion?</summary>

It depends on the claim. If the paper says the method works for any kind of data, the tests on images do not show that it works for text or audio, so the authors must test it there or narrow the claim. If the paper says "for images", it is a suggestion for future work and should not lower the score.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You read a paper and find nothing wrong with it. What do you do before writing "strong accept"?</summary>

Finding nothing does not mean that nothing is there. The reviewers in the BMJ experiment found about three of the nine planted errors and missed the other six, two thirds of them. Go through the checklist for missing things, compare the abstract with the tables, and write the best case for rejection. If you still find no main concern, recommend acceptance and say what you checked. "I verified the proof of Theorem 1 and the comparison in Table 2" tells the area chair what your praise is based on.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The other two reviewers gave high scores and you gave a low one, because the baseline was not tuned. The authors reply with a tuned baseline, and the gain shrinks from 2 points to 1.5, with intervals that do not overlap. What do you do?</summary>

Your concern was justified, because tuning the baseline took away 0.5 points of the gain. The remaining 1.5 points are larger than the run-to-run variation, since even the confidence intervals of the two methods do not overlap. So the claim holds in a slightly smaller form. Say exactly that, ask for the new numbers to replace the old ones in the paper, and raise your score. The reason to move is the new experiment, not the other two scores.

</details>

## Learn more

- Foerster and Rocktäschel, [How to ML Review](https://docs.google.com/document/d/1ApQjLIP29vHhs3uOWO3V6sn0GLJnPPfAPdeoz5_Kwys/): a practical guide from accepting the invitation to the discussion, with a link to a thread of strong real reviews.
- Michael Bernstein (Stanford CS 197), [Publication Culture and Peer Review](https://hci.stanford.edu/courses/cs197/slides/09-peer-review.pdf): the three-question method.
- Stanford CS 326, [review guidelines](https://web.stanford.edu/class/cs326/review.html): a one-page review format for every paper in a course, good for private practice.
- [ICLR 2026 Reviewer Guide](https://iclr.cc/Conferences/2026/ReviewerGuide): a step-by-step process and two complete sample reviews, one positive and one negative.
- [ACL Rolling Review guidelines](https://aclrollingreview.org/reviewerguidelines): the full list of lazy objections, with the reason each one is a problem.
- [NeurIPS 2026 reviewing guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines): how the criteria change for theory, applied and negative-result papers.
- Jacobson and Raffel, [Role-Playing Paper-Reading Seminars](https://colinraffel.com/blog/role-playing-seminar.html): how to run a reading group where everyone has a job.
- Dennett's version of [Rapoport's rules](https://www.themarginalian.org/2014/03/28/daniel-dennett-rapoport-rules-criticism/): how to criticize fairly.
- Evidence about reviewing: [Schroter et al. (2008)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2586872/) on errors that reviewers miss, [Stelmakh et al. (2020)](https://arxiv.org/abs/2011.15050) on new reviewers, [Cortes and Lawrence (2021)](https://arxiv.org/abs/2109.09774) on subjectivity, [Goldberg et al. (2023)](https://arxiv.org/abs/2311.09497) on judging reviews, and [Zubeldia et al. (2026)](https://arxiv.org/abs/2611.17052) on AI reviewers.
- Rules on AI use: [ICML 2026 reviewer instructions](https://icml.cc/Conferences/2026/ReviewerInstructions) and [ICLR 2027 policy for reviewers](https://iclr.cc/Conferences/2027/AIPolicyForReviewers).
- The example's earlier work: [Amodei et al. (2015)](https://arxiv.org/abs/1512.02595), Deep Speech 2, Section 3.3.
