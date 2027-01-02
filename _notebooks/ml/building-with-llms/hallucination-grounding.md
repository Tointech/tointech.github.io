---
title: Hallucination and Grounding
updated: 2027-01-02
order: 3
tags: [llms, evaluation, multimodal]
aliases: [Hallucination, Grounding, Factuality, Semantic Entropy]
---
> **Why it matters.** Language models state false things in the same fluent voice as true ones. In a story that is harmless; in a legal brief, a drug leaflet or a tax form it is not. Search and citations help, but both fail in ways that are easy to miss. This note explains where false statements come from, and how to measure and reduce them.

**Builds on:** [[Language Models]] · [[Retrieval-Augmented Generation]] · [[Calibration and Uncertainty]]<br>**Leads to:** [[Evaluating LLMs]] · [[Vision-Language Models]] · [[Reinforcement Learning for Reasoning]]
{: .nb-path}

## Two questions in one word
A **hallucination** is content presented as fact that is not supported. The word hides two questions that need different tests:

- **Factuality:** is it true in the world? "The Eiffel Tower was finished in 1899" fails (it was 1889).
- **Faithfulness:** does it follow from the source the model was given? A summary that says profits rose when the report says they fell fails.

The two come apart. An answer can be faithful to a wrong document, and a summary can add a true fact that the article never mentions. Before you compare two published "hallucination rates", ask which of the two each one counts.

## Why models invent facts
### Facts seen once
Imagine training data with 1,000 statements of birthdays and no mistakes. Celebrities appear again and again, but 200 of the statements are about people who appear exactly once, say in a local obituary. What happens when the model generates a new birthday statement?

A birthday has no pattern: nothing in a name tells you the date. So everything depends on whether the person was in the data. How often will the next statement concern someone who was *not*? The **Good–Turing estimate** answers this without knowing all the people in the world: the probability that the next item is new is about the share of items seen exactly once. Here 200 of the 1,000 statements are such items, so it is

$$
\frac{200}{1000} = 20\% .
$$

The reason is this. If many items have appeared only once so far, there must be many more like them that have not appeared yet. If every item had appeared many times, you would have seen nearly all of them.

Now assume the model is **calibrated**, which means that its probabilities match how often things really happen. It then gives new people about the total probability they really have, 20%. Then it talks about unseen people 20% of the time, and each time it must pick a date. A blind guess is wrong with probability $$364/365$$, almost always. So about 20% of its birthday statements are false, although the training data had no error at all. This is the core of an argument by Kalai and Vempala (2024).

The argument is about a *base* model, one that is trained only to write text with the same statistics as its training data. Hallucination is not unavoidable for every model: one that answers a fixed list of questions correctly and otherwise says "I don't know" never hallucinates. The birthday errors come from the goal of imitating text, and training with a different goal can avoid them.

### Rare facts in real data
The prediction that rare facts suffer can be checked. Kandpal et al. (2023) counted, for each trivia question, how many pretraining documents mention both the subject of the question and its answer (Figure 1). For BLOOM, an open language model whose largest version has 176 billion parameters, accuracy rises from 25% with about 10 such documents to above 55% with 10,000. Removing the documents and training again lowered accuracy on those questions, so the link is causal and not only a correlation.

<figure class="nb-fig">
<img src="/assets/img/notebook/hallucination-grounding-long-tail-accuracy.png" alt="Line plot of question-answering accuracy against the number of relevant pretraining documents on a log scale from 1 to a million, for six BLOOM models from 560 million to 176 billion parameters. All curves rise. The largest model goes from about 0.25 to 0.62, the 7.1B model from 0.09 to 0.42, and the smallest stays near 0.02 until about 1000 documents." width="560" loading="lazy">
<figcaption>Figure 1. Accuracy on trivia questions, without any search, against the number of pretraining documents that mention both the subject and the answer. Bigger models need fewer repetitions, but every curve falls towards the left, where rare facts live.
<span class="nb-credit">Source: Kandpal et al. (2023), <a href="https://arxiv.org/abs/2211.08411">Large Language Models Struggle to Learn Long-Tail Knowledge</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

A larger model does better, but slowly: the authors estimate that it would need about a quadrillion ($$10^{15}$$) parameters to do well on the rare questions, several thousand times as many as BLOOM. It is far cheaper to find the right page and put it in the prompt.

Another idea is to teach the missing facts by [[Fine-Tuning and LoRA|fine-tuning]], that is, by training the finished model a little further on them. Gekhman et al. (2024) found that facts the base model did not know are learned slowly, and that once they are learned the model does worse on *other* questions. A likely reason is that it learns a habit: answer even when nothing inside supports the answer. Use fine-tuning for format and behaviour, and keep facts in a store that you can search.

## Does the model know that it does not know?
Partly. Lindsey et al. (2025) at Anthropic traced signals inside Claude 3.5 Haiku that have a readable meaning ([[Mechanistic Interpretability|mechanistic interpretability]]). In their picture, *declining is the default*. A "can't answer" signal is on unless something turns it off, and a familiar person or topic does that (Figure 2).

<figure class="nb-fig">
<svg viewBox="0 0 680 262" width="680" role="img" aria-label="Three questions pass through two internal signals. For Michael Jordan the known-entity signal is on, it suppresses the default cannot-answer signal, and the answer is right. For the unknown name Michael Batkin the known-entity signal is off, cannot-answer stays on, and the model declines. For Andrej Karpathy's papers the name is known, cannot-answer is suppressed, but the fact is missing, so the model hallucinates.">
<text class="tb tc" x="90" y="16">question about</text>
<text class="tb tc" x="278" y="16">“known entity”</text>
<text class="tb tc" x="466" y="16">“can’t answer”</text>
<text class="tb tc" x="616" y="16">output</text>
<rect class="fb" x="4" y="30" width="172" height="56" rx="6"/><rect class="cm" x="4" y="30" width="172" height="56" rx="6"/>
<text class="t tc" x="90" y="54">Michael Jordan</text><text class="ts tc" x="90" y="72">his sport</text>
<line class="c3 thick" x1="176" y1="58" x2="206" y2="58"/>
<polygon class="f3" points="214,58 205,53 205,63"/>
<rect class="f3" fill-opacity="0.2" x="214" y="36" width="128" height="44" rx="6"/><rect class="c3" x="214" y="36" width="128" height="44" rx="6"/>
<text class="t tc" x="278" y="62">on</text>
<line class="c2 thick" x1="342" y1="58" x2="394" y2="58"/><line class="c2 thick" x1="395" y1="49" x2="395" y2="67"/>
<rect class="fm" fill-opacity="0.06" x="402" y="36" width="128" height="44" rx="6"/><rect class="cm dash" x="402" y="36" width="128" height="44" rx="6"/>
<text class="t tc" x="466" y="62">suppressed</text>
<line class="cm" x1="530" y1="58" x2="550" y2="58"/><polygon class="fm" points="558,58 549,53 549,63"/>
<text class="tb tc" x="618" y="55">“Basketball”</text><text class="ts tc" x="618" y="72">right</text>
<rect class="fb" x="4" y="108" width="172" height="56" rx="6"/><rect class="cm" x="4" y="108" width="172" height="56" rx="6"/>
<text class="t tc" x="90" y="132">Michael Batkin</text><text class="ts tc" x="90" y="150">an unknown name</text>
<line class="cm dash" x1="176" y1="136" x2="206" y2="136"/>
<polygon class="fm" points="214,136 205,131 205,141"/>
<rect class="fm" fill-opacity="0.06" x="214" y="114" width="128" height="44" rx="6"/><rect class="cm dash" x="214" y="114" width="128" height="44" rx="6"/>
<text class="t tc" x="278" y="140">off</text>
<line class="cm dash" x1="342" y1="136" x2="394" y2="136"/><line class="cm" x1="395" y1="127" x2="395" y2="145"/>
<rect class="f1" fill-opacity="0.2" x="402" y="114" width="128" height="44" rx="6"/><rect class="c1" x="402" y="114" width="128" height="44" rx="6"/>
<text class="t tc" x="466" y="140">on</text>
<line class="cm" x1="530" y1="136" x2="550" y2="136"/><polygon class="fm" points="558,136 549,131 549,141"/>
<text class="tb tc" x="618" y="133">“I don’t know”</text><text class="ts tc" x="618" y="150">declines</text>
<rect class="fb" x="4" y="186" width="172" height="56" rx="6"/><rect class="cm" x="4" y="186" width="172" height="56" rx="6"/>
<text class="t tc" x="90" y="210">Andrej Karpathy</text><text class="ts tc" x="90" y="228">a paper he wrote</text>
<line class="c3 thick" x1="176" y1="214" x2="206" y2="214"/>
<polygon class="f3" points="214,214 205,209 205,219"/>
<rect class="f3" fill-opacity="0.2" x="214" y="192" width="128" height="44" rx="6"/><rect class="c3" x="214" y="192" width="128" height="44" rx="6"/>
<text class="t tc" x="278" y="218">on</text>
<line class="c2 thick" x1="342" y1="214" x2="394" y2="214"/><line class="c2 thick" x1="395" y1="205" x2="395" y2="223"/>
<rect class="fm" fill-opacity="0.06" x="402" y="192" width="128" height="44" rx="6"/><rect class="cm dash" x="402" y="192" width="128" height="44" rx="6"/>
<text class="t tc" x="466" y="218">suppressed</text>
<line class="cm" x1="530" y1="214" x2="550" y2="214"/><polygon class="fm" points="558,214 549,209 549,219"/>
<text class="tb tc" x="618" y="211">wrong paper</text><text class="ts tc" x="618" y="228">hallucination</text>
</svg>
<figcaption>Figure 2. How a familiar name can cause a hallucination (schematic). The "can't answer" signal is on by default and "known entity" suppresses it. The third row is the failure: the name is familiar, so "can't answer" is switched off, but the model does not know the requested fact.
<span class="nb-credit">After Lindsey et al. (2025), <a href="https://transformer-circuits.pub/2025/attribution-graphs/biology.html">On the Biology of a Large Language Model</a>. Figure drawn for this notebook.</span></figcaption>
</figure>

Recognizing a *name* and knowing a *fact* are different things, but the "can't answer" signal reacts to the name. Asked for a paper by Andrej Karpathy, a well-known AI researcher, the model named a famous one that he did not write. The signals also cause the behaviour. Michael Batkin is an invented person, and asked for his sport the model normally declines. When the researchers forced the "known answer" signal on, the model named some sport. (They had to change the signal strongly, so other parts of the model must play a role as well.)

There are two common ways to find out how unsure a model is:

- **Look inside.** A [[Interpretability#Probing representations|probe]] is a small classifier that reads the model's hidden states and predicts whether the answer will be right. It adds almost no cost, but needs access to the weights and examples of answers marked right or wrong, and a probe trained on one dataset often fails on another (Orgad et al., 2024).
- **Ask several times.** Sample several answers and measure how much their meanings disagree. This is **semantic entropy**; [[Calibration and Uncertainty]] works through it by hand. It needs only the model's outputs, but it cannot detect a false statement that the model repeats every time, because then the answers agree.

Setting the temperature to 0 does not help either. The model then always picks its most probable next token, so it gives the same answer each time, and that answer can be wrong.

## Make "I don't know" pay
### Accuracy rewards guessing
If a wrong answer and "I don't know" both score 0, guessing never hurts, and a model trained and ranked that way learns to guess. Kalai et al. (*Nature*, 2026) show the effect with a simple safeguard: let the model answer twice, and abstain (give no answer) if the two answers disagree. On SimpleQA, a set of 4,326 short and deliberately hard factual questions, GPT-5 had these shares of right, wrong and declined answers:

| | Right | Wrong | Abstains | Right among answered |
|---|---|---|---|---|
| plain | 0.49 | 0.44 | 0.07 | 53% |
| with safeguard | 0.42 | 0.14 | 0.44 | 75% |

(The paper reports the share of right answers, 0.49 and 0.42, and the score when each wrong answer costs 1 point, 0.05 and 0.28. The share of wrong answers is the difference, $$0.49 - 0.05 = 0.44$$ and $$0.42 - 0.28 = 0.14$$, and the rest abstained. The last column is right divided by right plus wrong, for example $$0.49/0.93 = 53\%$$.) The safeguard removes about two thirds of the errors. Yet by accuracy, the share of right answers, it looks worse, 42% against 49%, and accuracy fell for all four models they tested.

Now let a right answer earn 1 point and a wrong answer cost $$\lambda$$ points. The plain model then scores $$0.49 - 0.44\lambda$$ and the one with the safeguard $$0.42 - 0.14\lambda$$. To find the penalty from which the safeguard wins, set the two scores equal:

$$
0.49 - 0.44 \lambda = 0.42 - 0.14 \lambda \quad\Rightarrow\quad \lambda = \frac{0.07}{0.30} \approx 0.23 .
$$

If a wrong answer costs more than about a quarter of what a right one gains, the safeguard is worth it. An accuracy leaderboard does not show this.

### Permission works better than a number
Can you just write "answer only if you are 90% sure"? Moon (2026) tested this on open models of 3 to 8 billion parameters. Adding a line that allows only an answer or "I abstain" raised the share of questions on which the models abstained from 20% to 91%. Changing the required confidence from 50% to 90% then changed this share by only −0.8 percentage points. The models reacted to the *permission*, not to the *number*.

So give an explicit way to abstain, and put the threshold outside the model: compute a confidence score, for example from the disagreement between several answers. On questions from your own domain whose answers you know, check how often the model is right at each score. Then let your program, not the model, decide from which score on an answer is shown.

The same scoring works as a training reward. **TruthRL** (Wei et al., 2025) gives +1 for a right answer, 0 for abstaining and −1 for a wrong one. Without search, Qwen2.5-7B, an open model with 7 billion parameters, went from 61% wrong and 23% right to 13% wrong and 19% right. When training rewarded only right answers and treated abstaining like a wrong one, the result was 71% wrong and 29% right, so the model never abstained. TruthRL made far fewer errors but also gave fewer right answers, 19% instead of 29%. So also count the questions that the model declined but could have answered.

## Grounding claims in evidence
**Grounding** means that each claim can be traced to something outside the model's memory: a passage, a database row, a tool result, a region of an image. [[Retrieval-Augmented Generation]] explains how documents are searched and put into the prompt. Here we look at how the result can still be unsupported.

### Search helps, if every claim is checked
WikiChat, a system from Stanford, writes an answer from the model, splits it into claims, drops the claims that Wikipedia does not support, and writes the reply from what is left plus retrieved text. In conversations with real users about recent topics, 97.9% of its claims were supported, against 42.9% for GPT-4 alone (Semnani et al., 2023). Yet the 40 users rated the two systems 3.8 and 3.4 out of 5, a much smaller gap. This suggests that readers do not always notice unsupported claims.

### Search alone is not enough
Commercial legal research tools were advertised as avoiding hallucinations because they search real case law. Magesh et al. (2024), also at Stanford, wrote 202 questions and checked the answers by hand (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/hallucination-grounding-legal-tools.png" alt="Left: stacked bars of accurate, incomplete and hallucinated answers. Lexis 65, 18 and 17 percent; Westlaw 42, 25 and 33; Practical Law 20, 63 and 17; GPT-4 49, 8 and 43. Right: share hallucinated among direct answers with error bars: Lexis about 0.20, Westlaw 0.43, Practical Law 0.46, GPT-4 0.47." width="680" loading="lazy">
<figcaption>Figure 3. Three legal research tools with retrieval, and GPT-4 without it, on 202 questions. Left: all answers. Right: direct answers only. Practical Law looks safe on the left because it often gives no direct answer.
<span class="nb-credit">Source: Magesh et al. (2024), <a href="https://arxiv.org/abs/2405.20362">Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools</a>, Fig. 4. CC BY 4.0.</span></figcaption>
</figure>

The typical error was not an invented case. The link led to a real document that did not say what the tool claimed, had been overruled, or came from the wrong court. Poor retrieval was one cause, but so was wrong reasoning about a good source, so a better search engine alone fixes only part of the problem.

Search can also make a model answer when it should decline. Joren et al. (2025) asked whether the retrieved text was **sufficient** to answer the question. When it was not, strong models often answered wrongly instead of declining. Over all questions, Claude 3.5 Sonnet declined 84% without retrieval and 52% with it. Part of that drop is useful, because more answers were right. In the other part the model answered without a good basis and was wrong. A useful guard is a separate step before the answer: "Do these passages contain what is needed?"

### Three ways a citation can be wrong
1. **It does not exist.** Rao et al. (2026) checked more than 200,000 links from commercial models and research agents; 3–13% were probably invented.
2. **It exists but does not support the claim.** This is far more common. Onweller et al. (2026) tested models that write long cited reports. Among the leading ones, more than 94% of the links worked, but the page supported the attached claim in only 39–77% of cases.
3. **It supports the claim, but the model did not use it.** It answers from memory and then looks for a matching page, so the citation says nothing about how the answer was reached.

More searching is not automatically safer. When Onweller et al. raised the limit from 2 to 150 tool calls, the share of supported claims fell from 80% to 58% for one agent and from 79% to 17% for another, while the pages stayed on topic. (A language model did the grading, so trust the trend more than the exact values.)

## Measure it claim by claim
A long answer mixes true and false, so one verdict for the whole answer says little. **FActScore** (Min et al., 2023) splits it into **atomic facts**, short statements that are each true or false, and reports the share that a trusted source supports. This share is a precision: of everything the answer claims, how much is right? On biographies ChatGPT scored 58%, and less for people who are mentioned less often.

A high share of right claims does not mean that whole answers are right. If each claim is right with probability 0.95, independently, an answer with 30 claims is fully right with probability

$$
0.95^{30} \approx 0.21 .
$$

So 95% of the claims are right, but only 21% of the answers contain no error. Always say which of these two rates you report.

Precision alone also rewards saying little. An answer with 19 supported claims out of 20 has precision 0.95; one with 40 out of 50 has only 0.80 but tells the reader twice as much. Report the number of supported claims next to the precision.

The checker is usually a language model too, and neither it nor the people it is compared with are always right. In one study such a checker agreed with human annotators on 72% of the facts; in a sample of 100 disagreements, the checker was right 76 times and the humans 19 (Wei et al., 2024). Label a sample yourself and measure how often the checker agrees with you, corrected for agreement by chance ([[Evaluating LLMs#Checking the judge with Cohens kappa|Cohen's kappa]]), before you trust a difference of two or three points.

## When the source is an image
A [[Vision-Language Models|vision-language model]] reads an image and answers questions about it in text. Here the image is the source. But the part that writes the answer is a language model, and from its training text it has learned what is usual, for example that bananas are yellow. Leng et al. (2024) showed a model a *black* banana and asked for its colour (Figure 4). With a clear image it says black. When more and more random noise is added to the image, "yellow" becomes the most probable answer.

<figure class="nb-fig">
<img src="/assets/img/notebook/hallucination-grounding-language-prior-banana.png" alt="Left: a fruit bowl with a black banana, clear and with noise, and the question The color of the banana is. Logits with the clear image: black 16.72, dark 14.45, yellow 11.27, green 12.30. With the noisy image: black 12.57, dark 11.84, yellow 14.74, green 13.57. Right: log-probabilities against noise steps from 0 to 900; black falls from about minus 0.5 to minus 4.7 while yellow rises from about minus 6.5 to minus 1.4 and overtakes it after 800 steps." width="680" loading="lazy">
<figcaption>Figure 4. A black banana under growing noise. When the image becomes unreadable, the answer moves to the usual colours, yellow and green.
<span class="nb-credit">Source: Leng et al. (2024), <a href="https://arxiv.org/abs/2311.16922">Mitigating Object Hallucinations in Large Vision-Language Models through Visual Contrastive Decoding</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

So a right answer about a yellow banana proves little: the model could have given it without looking. To test whether it looks, use cases where the usual answer is wrong. Show two images that differ in one detail and need different answers, and give a point only if both are right. Or cover the region that matters and ask again; if the answer stays the same, it did not come from there.

## What to do in practice
1. **Define the error.** Unfaithful, untrue, or both? What does a wrong answer cost compared with no answer?
2. **Collect 100–200 real questions**, including some that cannot be answered from your sources. Grade answers as right, wrong or declined, and note the cause of every wrong one: not retrieved, not sufficient, misread, invented.
3. **Repair the most frequent cause.** If the passage was missing, work on retrieval. If it was there and misread, try a stronger model or fewer passages.
4. **Verify after writing.** Compare each claim with its cited passage, and delete or mark the ones that fail. Use code where you can: does the link open, does the quoted sentence occur in the source, do the numbers match?
5. **Allow the model to decline**, and let your program decide which answers to show. Choose the confidence threshold on questions that you have not used for anything else.
6. **Show the evidence.** Put the quoted sentence next to the claim, so that a person can check it quickly.

None of the methods above brings the rate to zero for open questions. Where an error is serious, a person must check.

## Check yourself
<details class="nb-check" markdown="1">
<summary markdown="span">In a corpus of 5,000 error-free statements of the form "person X was born in town Y", 1,500 are about people who appear only once. What error rate do you expect from a calibrated base model that writes such statements? Would cleaning the data lower it?</summary>

About $$1500/5000 = 30\%$$, a little less because a common town is sometimes guessed right (see [Facts seen once](#facts-seen-once)). Cleaning would not help: there are no errors in the data. A search tool, or training that teaches the model to say "I don't know", would.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">System A is right on 60% of the questions, wrong on 30%, and declines 10%. System B: 50%, 10%, 40%. From which penalty on do you prefer B?</summary>

Let a right answer earn 1 point and a wrong one cost $$\lambda$$. Set $$0.60 - 0.30\lambda = 0.50 - 0.10\lambda$$. Then $$0.10 = 0.20\lambda$$, which gives $$\lambda = 0.5$$. If a wrong answer costs more than half of what a right one gains, choose B.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">A detector flags 80% of false claims and 10% of true ones. In your answers 5% of the claims are false. What share of the flagged claims is really false?</summary>

Take 1,000 claims: 50 false, 950 true. It flags 80% of the 50, which is 40, and 10% of the 950, which is 95. Of the 135 flagged claims, $$40/135 \approx 30\%$$ are really false. Seven of ten alarms are wrong. So look the claim up before you delete it.
</details>
<details class="nb-check" markdown="1">
<summary markdown="span">Every link in a generated report opens, and every page is about the right topic. Why is that not enough?</summary>

The page may not support the sentence it is attached to, which is the most common citation failure. Compare the claim with the text of the page, not only with its topic.
</details>

## Learn more
- Lilian Weng (2024), [Extrinsic Hallucinations in LLMs](https://lilianweng.github.io/posts/2024-07-07-hallucination/): a clear overview of causes, detection and repair up to mid-2024.
- Kalai et al. (2026), [Evaluating large language models for accuracy incentivizes hallucinations](https://www.nature.com/articles/s41586-026-10549-w), and OpenAI's [short post](https://openai.com/index/why-language-models-hallucinate/) on it. The birthday argument is from Kalai and Vempala (2024), [Calibrated Language Models Must Hallucinate](https://arxiv.org/abs/2311.14648).
- Anthropic (2025), [Tracing the thoughts of a large language model](https://www.anthropic.com/research/tracing-thoughts-language-model): the readable version of the circuit in Figure 2.
- Stanford [CS224V](https://web.stanford.edu/class/cs224v/schedule.html) (Fall 2026), lecture "How to RAG without hallucination", with the [WikiChat](https://arxiv.org/abs/2305.14292) paper: building a claim-checking pipeline.
- Training and detection: Gekhman et al. (2024), [Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://arxiv.org/abs/2405.05904); Orgad et al. (2024), [LLMs Know More Than They Show](https://arxiv.org/abs/2410.02707).
- Abstaining: Moon (2026), [Abstention Is Not Threshold Compliance](https://arxiv.org/abs/2611.14661); Wei et al. (2025), [TruthRL](https://arxiv.org/abs/2509.25760).
- Grounding: Joren et al. (2025), [Sufficient Context](https://arxiv.org/abs/2411.06037); Rao et al. (2026), [Detecting and Correcting Reference Hallucinations](https://arxiv.org/abs/2604.03173); Onweller et al. (2026), [Cited but Not Verified](https://arxiv.org/abs/2605.06635).
- Measuring: Min et al. (2023), [FActScore](https://arxiv.org/abs/2305.14251); Wei et al. (2024), [Long-form factuality in large language models](https://arxiv.org/abs/2403.18802).
