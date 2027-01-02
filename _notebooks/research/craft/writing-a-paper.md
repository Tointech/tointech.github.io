---
title: Writing a Paper
updated: 2027-01-02
order: 6
tags: [research-craft, writing, papers]
aliases: [Paper Writing, Scientific Writing, Rebuttal]
---
> **Why it matters.** Other people can only use a result that they understand, and the reviewers who decide whether a paper is published have little time for it. Writing is also a test of the research itself: trying to state exactly what you found, and pointing to the evidence for it, often shows you that an experiment is missing.

**Builds on:** [[Reading Papers]] · [[Experiments and Statistics]] · [[Organizing a Research Project]]<br>**Leads to:** [[Figures and Tables]] · [[Reimplementing a Paper]] · [[Annotation and Human Evaluation]]
{: .nb-path}

## Start from one message

A project produces dozens of results. A paper communicates one idea and the evidence for it. Simon Peyton Jones, a computer scientist known for his talk on writing papers, calls it the "ping": one clear idea that the reader can reuse. One idea is enough because readers forget most of a paper. They rarely take away more than a few sentences, says Neel Nanda, who has supervised more than twenty papers. If you do not decide which sentences those are, readers may remember a detail and forget the main point.

To find the message:

1. **List what you learned**, not what you did. "We trained 80 models" is an activity. "Averaging late checkpoints gives most of the gain of an ensemble" is a finding. (A **checkpoint** is a copy of the model's weights saved at one moment of training. An **ensemble** is a group of separately trained models whose predictions are averaged.)
2. **Say what changes.** Before your paper people believed or did A; after it they should believe or do B.
3. **Tell it to someone outside the project** in two minutes, then ask them to repeat it. What they repeat is the message you really gave. What they ask about is something you forgot to explain.

Do this early. Most people have an idea, do the research, and then write the paper. Peyton Jones recommends starting to write before the research is done, because writing shows what you do not yet understand. It also shows which experiments you need. Put an empty figure into your outline for each planned experiment and ask: if it came out the way I hope, would it support the message? If not, do not run that experiment.

## Give every claim its evidence

A **claim** is a statement that could turn out false, such as "our method makes smaller errors than the usual one". The introduction makes the claims, and the rest of the paper has to support them. So before you write, make a small table with one row per claim.

The example used throughout this note is invented. A team wants to predict how much electricity a region will use in the next hours (load forecasting). They study **tail averaging**: averaging the weights of the last ten checkpoints of one training run, and using the average as the model. Their reason is that each training step uses a small random batch of data, so the weights keep jumping a little around a good value. The team calls these jumps optimizer noise and hopes that they cancel in the average. They test it on 8 datasets. On each one they train with 10 different random seeds, and compare the average with the last checkpoint of the same run. The baseline is that last checkpoint, the model people normally use.

| Claim | Evidence | What a sceptic will say |
| --- | --- | --- |
| It lowers error by 4.5% on average | Table 1: 8 datasets, 10 paired seeds, 95% CI 3.6 to 5.4 | Was the baseline tuned as carefully? |
| That is most of an ensemble's gain, at a fifth of the training cost | Fig. 3: an ensemble of 5 models lowers error by 6.0%, and $$4.5/6.0 = 75\%$$; it needs 5 training runs instead of 1 | Is prediction cost also counted? |
| It works by cancelling optimizer noise | Fig. 4: the gain falls to 1.1% when the final learning rate is close to zero | Could a longer run give the same gain? |
| It does not help when the data changed during training | Table 2: on 2 of the 8 datasets the gain is 0.2%, CI −0.9 to 1.3 | Can I tell in advance? |

In the table, "paired" means that both models come from the same seed, so their errors are subtracted seed by seed. A 95% CI (confidence interval) is the range in which the true average gain plausibly lies. In the first row it runs from 3.6 to 5.4, so a true gain of zero is very unlikely. In the last row it runs from −0.9 to 1.3 and contains zero, so the team cannot claim any gain on those two datasets.

<figure class="nb-fig">
<svg viewBox="0 0 660 318" width="660" role="img" aria-label="A tree. At the top, the message that averaging late checkpoints gives most of an ensemble's gain. Below it four claims, on size, cost, reason and limit. Below each claim, the table or figure that supports it">
<rect class="fm" x="90" y="10" width="480" height="48" rx="4"/>
<text class="ts tc" x="330" y="30">message</text>
<text class="tb tc" x="330" y="48">Averaging late checkpoints gives most of an ensemble’s gain</text>
<path class="cm" d="M85 104 V82 H110 V58"/>
<rect class="f1" fill-opacity="0.16" x="9" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="85" y="124">it works</text>
<text class="t tc" x="85" y="144">error falls by 4.5%</text>
<text class="t tc" x="85" y="162">on average</text>
<line class="c2" x1="85" y1="222" x2="85" y2="182"/>
<path class="c2" d="M80 189 L85 181 L90 189"/>
<rect class="f2" fill-opacity="0.16" x="9" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="85" y="242">Table 1</text>
<text class="t tc" x="85" y="262">8 datasets, 10 seeds,</text>
<text class="t tc" x="85" y="280">95% CI 3.6 to 5.4</text>
<line class="cm" x1="248" y1="104" x2="248" y2="58"/>
<rect class="f1" fill-opacity="0.16" x="172" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="248" y="124">it is cheap</text>
<text class="t tc" x="248" y="144">75% of the gain</text>
<text class="t tc" x="248" y="162">for 1/5 of the cost</text>
<line class="c2" x1="248" y1="222" x2="248" y2="182"/>
<path class="c2" d="M243 189 L248 181 L253 189"/>
<rect class="f2" fill-opacity="0.16" x="172" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="248" y="242">Fig. 3</text>
<text class="t tc" x="248" y="262">error against</text>
<text class="t tc" x="248" y="280">training cost</text>
<line class="cm" x1="412" y1="104" x2="412" y2="58"/>
<rect class="f1" fill-opacity="0.16" x="336" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="412" y="124">we know why</text>
<text class="t tc" x="412" y="144">it cancels</text>
<text class="t tc" x="412" y="162">optimizer noise</text>
<line class="c2" x1="412" y1="222" x2="412" y2="182"/>
<path class="c2" d="M407 189 L412 181 L417 189"/>
<rect class="f2" fill-opacity="0.16" x="336" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="412" y="242">Fig. 4</text>
<text class="t tc" x="412" y="262">vary the final</text>
<text class="t tc" x="412" y="280">learning rate</text>
<path class="cm" d="M575 104 V82 H550 V58"/>
<rect class="f1" fill-opacity="0.16" x="499" y="104" width="152" height="70" rx="4"/>
<text class="tb tc" x="575" y="124">we know when not</text>
<text class="t tc" x="575" y="144">no gain when</text>
<text class="t tc" x="575" y="162">the data changes</text>
<line class="c2" x1="575" y1="222" x2="575" y2="182"/>
<path class="c2" d="M570 189 L575 181 L580 189"/>
<rect class="f2" fill-opacity="0.16" x="499" y="222" width="152" height="70" rx="4"/>
<text class="tb tc" x="575" y="242">Table 2</text>
<text class="t tc" x="575" y="262">the 2 datasets</text>
<text class="t tc" x="575" y="280">where it fails</text>
<text class="ts tc" x="330" y="312">blue: claims, stated in the introduction · orange: evidence, in the experiments section</text>
</svg>
<figcaption>Figure 1. The skeleton of the invented tail-averaging paper (schematic). Every claim supports the message, and every claim points down to a specific table or figure. An experiment that supports none of the claims belongs in the appendix. A claim with no table or figure below it must be tested, weakened or deleted.</figcaption>
</figure>

Some claims say more than others, and each kind needs its own evidence:

- **"There is a case where..."** needs one example that is beyond doubt.
- **"X usually improves Y"** needs many datasets or settings, and a statement of how they were chosen. Otherwise the reader may think that you kept only the ones where it worked.
- **"X is better than Z"** needs Z tuned with the same effort as X, and confidence intervals or a paired test, so that the reader can see that the difference is not chance ([[Experiments and Statistics]]).
- **"X works because of M"** needs an experiment that changes M itself and shows that the effect changes with it. In the example, X is tail averaging and M is optimizer noise. The learning rate sets how far the weights move in each step, so with a final learning rate of almost zero the weights hardly jump any more. There is then little noise to cancel, and the gain falls from 4.5% to 1.1%, as the explanation predicts. An experiment that only removes X shows *that* X matters, not *why*.

Papers often make the last kind of claim without such an experiment. Lipton and Steinhardt (2018) list speculation presented as explanation among the common faults of machine learning papers. You do not have to delete a guess, but say that it is one. "We suspect that..." is honest; "This is because..." needs an experiment.

## Organize the paper around its main claim

Do not tell the reader what you did in the order in which you did it. Order the paper by what the reader needs in order to follow the main claim. Mensh and Kording (2017) describe this order as **context, content, conclusion**, and use it for the whole paper, for each section and for each paragraph (Figure 2). The introduction is context, the results are content, the discussion is conclusion. Inside a paragraph, the first sentence says what it is about, the middle brings the new material, and the last says what to remember. Without context the reader asks "why are you telling me this?"; without a conclusion, "so what?".

<figure class="nb-fig">
<img src="/assets/img/notebook/writing-a-paper-structure.png" alt="Diagram in three columns, section, paragraph and intra-paragraph, for abstract, introduction, results and discussion. Colours mark context in blue, content in black and conclusion in red. The introduction narrows from a big problem to the paper's gap, the results are a chain of logical steps, and the discussion moves from conclusion through limitations to the wider contribution" width="560" loading="lazy">
<figcaption>Figure 2. The structure of a paper at three scales. Blue is context, black is content, red is conclusion. The same pattern appears in the whole paper, in each section and in each paragraph; the abstract contains all three.
<span class="nb-credit">Source: Mensh and Kording (2017), <a href="https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005619">Ten simple rules for structuring papers</a>, PLOS Computational Biology, Fig. 1. CC BY 4.0. Resized.</span></figcaption>
</figure>

To test a draft, copy only the first sentence of every paragraph into a new file. They should read as a rough summary of the paper. Where one of these sentences does not follow from the one before, a reader of the full paper will lose the thread too.

### Title and abstract

These have far more readers than the rest. A good **title** states what was found, in words a colleague would search for. "On the Role of Averaging in Forecasting" names a topic but not what was found. "Averaging Late Checkpoints Recovers Most of an Ensemble's Gain in Load Forecasting" states the finding. A reader who trains ensembles knows at once that the paper concerns them.

An **abstract** gives the problem, why it is open, what you did, the evidence with a number, and what follows. For the example:

> Ensembles make load forecasts more accurate but multiply the training cost. Much of their gain comes from averaging out noise, and we ask whether one training run already contains enough variety to do the same. We average the last ten checkpoints of a single run. On eight datasets this lowers error by 4.5%, which is 75% of the gain of a five-model ensemble at one fifth of its training cost. It gives no gain on the two datasets whose behaviour changed during training, so we recommend checking validation error over time first.

The sentences follow the list above: the problem, why it is open, what the team did, the evidence with its numbers, and what follows for the reader. The last sentence tells the reader what to do. Endings such as "we discuss implications" say that a discussion exists, not what it concludes.

### Introduction

A guide by Jennifer Widom, a computer scientist at Stanford, warns that by the end of the introduction a referee (another word for reviewer) has probably made an initial decision, and reads the rest looking for evidence to support it. The structure she teaches answers five questions, about one paragraph each:

| Question | In the example | Typical failure |
| --- | --- | --- |
| **What is the problem?** | Ensembles cut the forecast error but cost five times as much to train. | Starting with "Deep learning has achieved great success" |
| **Why does it matter?** | Forecasts are retrained weekly for thousands of substations. | "Increasingly important", with no reason |
| **Why is it hard?** | One run ends at one point, which optimizer noise has pushed a little off the best one. Lowering the learning rate early removes the noise but also stops the learning. | Describing the difficulty of your method, not of the problem |
| **Why is it unsolved?** | Earlier work assumes that only separate runs can remove the noise. | A list of papers that does not say what they all leave open |
| **What did we do and find?** | Averaging ten checkpoints recovers 75% of the gain, except where the data changes. | Holding back the result to create suspense |

Then list two to four contributions. Each should be **refutable**, which means that an experiment could show it to be false, and it should point to the section that supports it. Weak: "We study the properties of tail averaging." No result could contradict this, so it tells the reader nothing about what you found. Strong: "We show that tail averaging recovers 75% of a five-model ensemble's error reduction at one fifth of the training cost (Section 4.1)."

### The other sections

- **Method.** Give the idea in plain words and a small example first, then the general case. Say which parts are already known and which are yours.
- **Experiments.** Organize by claims, not by the order in which you ran things. Make each heading the finding: "The gain disappears when the data changes", not "Results on datasets G and H".
- **Related work.** Compare, do not list. Group papers by approach or shared assumption, then say what is different here.
- **Limitations.** Be specific. "May not generalize to all datasets" is true of every paper, so it says nothing. "No gain on the two datasets where electricity prices, and with them people's habits, changed during the training period" helps readers decide whether the method suits their data. Authors often fear that an honest limitation will cost them the paper. The checklist that the conference NeurIPS asks authors to fill in says that it is worse when a reviewer finds a limitation you did not mention.

## Put information where readers expect it

George Gopen and Judith Swan's "The Science of Scientific Writing" (1990) argues that readers look for certain information in certain *places*. When it is somewhere else, they spend their effort on working out the sentence and have less left for the science. The main expectations are:

1. **The verb follows the subject closely.** Until the verb arrives, the reader is waiting.
2. **The end of a sentence is the stress position.** Readers naturally emphasize what comes last, so the new and important information belongs there.
3. **The beginning is the topic position.** It says who or what the sentence is about, and it should be something the reader already knows.

Take this draft sentence:

> A 4.5% reduction in forecasting error, which is comparable to what has been observed with ensembling approaches in a number of previous studies, was obtained by tail averaging.

There are 20 words between the subject ("reduction") and its verb ("was obtained"). The end of the sentence, where the reader looks for the new information, holds the method's name, which is already known by this point in the paper. The new information, the 4.5%, stands at the start. Revised:

> Tail averaging reduces forecasting error by 4.5%. A five-model ensemble reduces it by 6.0%, but costs five times as much to train.

The revision also changed the content. "Comparable to ensembling" did not say how close the two are, and the new version has to give the number: 4.5% against 6.0%. The same rule also connects one sentence to the next: what was new at the end of one sentence becomes the known start of the next (Figure 3).

<figure class="nb-fig">
<svg viewBox="0 0 640 250" width="640" role="img" aria-label="Three example sentences. The end of each sentence, its stress position, is linked by an arrow to the start of the next sentence, its topic position">
<text class="tb tc" x="150" y="20">topic position: known</text>
<text class="tb tc" x="470" y="20">stress position: new</text>
<rect class="f1" fill-opacity="0.16" x="60" y="36" width="180" height="36" rx="4"/>
<rect class="f2" fill-opacity="0.16" x="260" y="36" width="340" height="36" rx="4"/>
<text class="t tc" x="150" y="59">We</text>
<text class="t tc" x="430" y="59">average the weights of the last ten checkpoints.</text>
<rect class="f1" fill-opacity="0.16" x="60" y="108" width="180" height="36" rx="4"/>
<rect class="f2" fill-opacity="0.16" x="260" y="108" width="340" height="36" rx="4"/>
<text class="t tc" x="150" y="131">These checkpoints</text>
<text class="t tc" x="430" y="131">differ mainly by optimizer noise.</text>
<rect class="f1" fill-opacity="0.16" x="60" y="180" width="180" height="36" rx="4"/>
<rect class="f2" fill-opacity="0.16" x="260" y="180" width="340" height="36" rx="4"/>
<text class="t tc" x="150" y="203">This noise</text>
<text class="t tc" x="430" y="203">mostly cancels in the average.</text>
<path class="c2" d="M430 72 V90 H150 V104"/>
<path class="c2" d="M145 98 L150 106 L155 98"/>
<path class="c2" d="M430 144 V162 H150 V176"/>
<path class="c2" d="M145 170 L150 178 L155 170"/>
<text class="ts tc" x="320" y="240">what was new at the end of one sentence is known at the start of the next</text>
</svg>
<figcaption>Figure 3. Old information first, new information last (schematic). Each sentence starts from something the previous one has just introduced, so the reader never has to hold an unexplained term. After the principles in Gopen and Swan (1990); example sentences written for this note.</figcaption>
</figure>

When the text is complete, read it once more for these points:

- Use one name for each thing. If you write "tail averaging" on one page and "checkpoint smoothing" on the next, readers will think you mean two methods.
- After "this", say what you mean: "this gain", not only "this".
- Replace "performance" with what you measured, such as error or training time.
- Cut "very" and "clearly". They add no information.
- Write "on 6 of the 8 datasets", not "on most datasets".

## Outline first, then get fresh readers

If you find out that the order of your argument is wrong, you can fix an outline in minutes, but not eight written pages. So expand in steps, with feedback at each one: message, claims with evidence, one line per paragraph, then text. As a rough calendar, Nanda suggests switching to writing about a month before the deadline, and Jakob Foerster having a complete draft one week before.

- **Use fresh readers one at a time.** Each person can read your paper for the first time only once, and after that they know what you meant. So show a draft to one person, fix what confused them, and give the next version to somebody new.
- **Ask where they got lost, not whether they liked it.** The cause is often elsewhere: if someone misunderstood Section 4, the missing definition may be in Section 2.
- **Cut.** Foerster suggests trying to delete about a third of the words of the first full draft. Words that only repeat or announce something can go without loss.

## Expect noise in reviewing, and answer it with evidence

At a large machine learning conference, typically three reviewers write reports and give scores. An **area chair** then reads the reports, runs the discussion and recommends a decision. At NeurIPS, one of the largest of these conferences, the reviewers judge quality (are the claims supported?), clarity, significance (will others use it?) and originality. NeurIPS 2026 accepted 25.7% of the 30,709 papers submitted to its main track, the part of the conference for regular research papers.

How reliable is the decision? In 2021 NeurIPS tested this. It sent 882 submissions to two committees that decided independently of each other. Both accepted 99 papers, both rejected 580, and on the other 203, or 23.0%, they disagreed (Figure 4).

Is 23.0% a lot? Compare it with two committees that accept papers at random, at the same rate:

1. First find the rate. A paper that both committees accepted counts as two acceptances, and a paper on which they disagreed counts as one. Together that is $$2 \times 99 + 203 = 401$$ acceptances in $$2 \times 882 = 1764$$ decisions, a rate of $$p = 401/1764 = 0.227$$.
2. Random committees accept each paper with probability $$p$$ and reject it with probability $$1 - p$$. The first accepts and the second rejects with probability $$p(1-p) = 0.227 \times 0.773 \approx 0.176$$. The opposite case is equally likely.
3. So they would disagree on $$2p(1-p) \approx 35.1\%$$ of papers.

The real committees disagreed less often than a lottery would, 23.0% against 35.1%, but they still disagreed on almost one paper in four. Chance matters even more for the accepted papers. Of the 401 acceptances, 203 were for papers that the other committee rejected. So if one committee accepted a paper, the chance that the other rejected it was $$203/401 = 50.6\%$$, about the same as a coin flip.

<figure class="nb-fig">
<svg viewBox="0 0 640 208" width="640" role="img" aria-label="Two stacked bars for 882 submissions. NeurIPS 2021 committees: 99 accepted by both, 203 by one, 580 by neither. Random decisions: 46 by both, 310 by one, 527 by neither">
<text class="tb" x="166" y="20" text-anchor="end">both accept</text>
<text class="tb tc" x="280" y="20">one accepts</text>
<text class="tb tc" x="480" y="20">both reject</text>
<text class="t" x="130" y="54" text-anchor="end">NeurIPS 2021</text>
<text class="ts" x="130" y="70" text-anchor="end">two committees</text>
<rect class="f1" fill-opacity="0.6" x="140.0" y="34" width="52.9" height="46"/>
<text class="tb tc" x="166.9" y="54">99</text>
<rect class="f2" fill-opacity="0.6" x="193.9" y="34" width="109.5" height="46"/>
<text class="tb tc" x="249.1" y="54">203</text>
<text class="ts tc" x="249.1" y="71">23.0%</text>
<rect class="fm" x="304.4" y="34" width="314.6" height="46"/>
<text class="tb tc" x="462.2" y="54">580</text>
<text class="ts tc" x="462.2" y="71">65.8%</text>
<text class="t" x="130" y="126" text-anchor="end">at random</text>
<text class="ts" x="130" y="142" text-anchor="end">22.7% accepted</text>
<rect class="f1" fill-opacity="0.6" x="140.0" y="106" width="23.8" height="46"/>
<text class="tb tc" x="152.4" y="126">46</text>
<rect class="f2" fill-opacity="0.6" x="164.8" y="106" width="167.6" height="46"/>
<text class="tb tc" x="249.1" y="126">310</text>
<text class="ts tc" x="249.1" y="143">35.1%</text>
<rect class="fm" x="333.4" y="106" width="285.6" height="46"/>
<text class="tb tc" x="476.7" y="126">527</text>
<text class="ts tc" x="476.7" y="143">59.7%</text>
<line class="ax" x1="140" y1="162" x2="620" y2="162"/>
<line class="ax" x1="140.0" y1="162" x2="140.0" y2="167"/>
<text class="ts tc" x="140.0" y="181">0</text>
<line class="ax" x1="248.8" y1="162" x2="248.8" y2="167"/>
<text class="ts tc" x="248.8" y="181">200</text>
<line class="ax" x1="357.7" y1="162" x2="357.7" y2="167"/>
<text class="ts tc" x="357.7" y="181">400</text>
<line class="ax" x1="466.5" y1="162" x2="466.5" y2="167"/>
<text class="ts tc" x="466.5" y="181">600</text>
<line class="ax" x1="575.4" y1="162" x2="575.4" y2="167"/>
<text class="ts tc" x="575.4" y="181">800</text>
<text class="ts tc" x="380" y="200">number of submissions</text>
</svg>
<figcaption>Figure 4. Decisions of two independent committees on the same 882 submissions, compared with two committees that accept 22.7% of papers at random (computed). The two committees agreed on most rejections, but only 99 papers were accepted by both.
<span class="nb-credit">Data: <a href="https://blog.neurips.cc/2021/12/08/the-neurips-2021-consistency-experiment/">The NeurIPS 2021 Consistency Experiment</a>. Figure drawn for this notebook.</span></figcaption>
</figure>

So a good paper can be rejected by bad luck, and one rejection does not show that the work is wrong. Do not change the whole project because of a single review that the others contradict. But if two reviewers misunderstood the same thing without having talked to each other, the cause is probably your text, so fix it.

The **rebuttal** is your answer to the reviews before the decision. It does not change most scores. In a study of the conference ICLR in 2024 and 2025, 75 to 81% of the single scores were the same after the rebuttal as before (Kargaran et al., 2025). Most of the changes came in papers close to the line between acceptance and rejection, where a small change can decide. Answers that explained something and gave evidence went together with higher scores. Vague defences mostly did not. In practice:

1. **Write for the area chair too**, who may read only the reviews and your response.
2. **Answer first, then explain.** "Are these averages over several runs?" gets "Yes, over 10 seeds", then the details.
3. **Do it now instead of promising it.** If a reviewer asks for an experiment that you can run in time, run it and give the number. "We will add this" gives them nothing to judge.
4. **Admit what is true.** To "averaging is well known", do not reply "we respectfully disagree". Reply: "We agree, and cite its origins in Section 2. What was not known is when it fails; Table 2 shows this."

## Know the rules before you submit

Rules change every year, so read those of your venue early. Three points cause the most trouble:

- **Language models.** As of December 2026, ICLR, ICML and CVPR 2027 all require a statement on AI use, but they differ on what it must cover: ICML exempts grammar fixes, CVPR does not. An AI system cannot be an author, and the human authors answer for every sentence and reference. NeurIPS 2026 rejected papers with two or more invented references, so open every paper you cite ([[Hallucination and Grounding]]).
- **Authorship.** Agree on it early, in writing. Listing a well-known person who did not contribute, called **gift authorship**, is unethical, because every author vouches for the work.
- **Double submission.** The same work may not be under review at the same time at two venues with proceedings (the published collection of a conference's papers). Putting a preprint, your own version of the paper, on the website arXiv is normally fine. But you cannot take back the licence you choose there, and arXiv also publishes the LaTeX source you upload, including the comments in it. Delete private comments first.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A draft lists this contribution: "We conduct extensive experiments that demonstrate the effectiveness of our approach." What is wrong with it, and how would you rewrite it?</summary>

It describes what the authors did, not what they found. It also cannot be refuted, because "extensive" and "effectiveness" have no number that a test could contradict. Say what was compared, on what, by how much, and where to look: "On eight load-forecasting datasets, tail averaging lowers error by 4.5% (95% CI 3.6 to 5.4) with no additional training runs (Table 1)".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Removing module X lowers accuracy by 2 points. May you write "X helps because it captures long-range dependencies"?</summary>

No. The experiment supports "X helps". The word "because" adds a second claim, about the reason, and that claim needs its own test. A long-range dependency is a link between two distant parts of the input, such as a pronoun and a name ten sentences earlier. So test X on inputs with such links and on inputs without them. If the explanation is right, X should help in the first group and make little difference in the second. Without such a test, write "we suspect".

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Improve this sentence: "An investigation of the effect of batch size, which prior studies have often left out of their analysis, on validation loss was performed by us."</summary>

"We measured how batch size affects validation loss, which earlier studies often left out." The subject and verb are now together, the action is a verb ("measured") instead of a noun ("investigation"), and the sentence ends on the new point, that earlier studies left this out.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two committees review the same papers and each accepts 30%. They disagree on 24% of all papers. Of the papers accepted by one committee, what share does the other reject?</summary>

They disagree on a paper when only the first accepts it or only the second does. Both committees accept 30%, so the two cases are equally common, 12% of all papers each. Of the 30% that the first committee accepts, the second therefore rejects $$0.12/0.30 = 40\%$$. The 24% sounds small, but two of every five accepted papers would have been rejected by the other committee.

</details>

## Learn more

- Simon Peyton Jones, [How to Write a Great Research Paper](https://simon.peytonjones.org/great-research-paper/): slides and a 34-minute talk; start here if you read only one.
- Gopen and Swan, [The Science of Scientific Writing](https://cseweb.ucsd.edu/~swanson/papers/science-of-writing.pdf): reader expectations, with four real passages revised step by step.
- Mensh and Kording, [Ten simple rules for structuring papers](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1005619): context, content, conclusion at every scale.
- Jennifer Widom (Stanford), [Tips for Writing Technical Papers](https://cs.stanford.edu/people/widom/paper-writing.html): the five-question introduction and many small rules.
- Kristin Sainani (Stanford), [Writing in the Sciences](https://www.coursera.org/learn/sciwrite): an online course that trains sentence and paragraph editing.
- Neel Nanda, [Highly Opinionated Advice on How to Write ML Papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers), and Jakob Foerster, [How to ML Paper](https://docs.google.com/document/d/16R1E2ExKUCP5SlXWHr-KzbVDx9DBUclra-EbU8IB-iE/mobilebasic): practical templates for machine learning.
- Lipton and Steinhardt, [Troubling Trends in Machine Learning Scholarship](https://arxiv.org/abs/1807.03341): what goes wrong in papers.
- Parikh, Batra and Lee, [How we write rebuttals](https://deviparikh.substack.com/p/how-we-write-rebuttals-dc84742fece1), and Kargaran et al., [on ICLR rebuttals](https://arxiv.org/abs/2511.15462): the method, and data on what changes.
- Rules: [NeurIPS 2026 handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook) and [reflections on its review process](https://blog.neurips.cc/2026/12/04/), [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist), AI policies of [ICLR 2027](https://iclr.cc/Conferences/2027/AIPolicyForAuthors) and [ICML 2027](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors), [CVPR 2027 author guidelines](https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines).
