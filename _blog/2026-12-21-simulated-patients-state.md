---
layout: post
title: Where simulated patients for training AI doctors stand (end of 2026)
date: 2026-12-21
category: research
tags: [medical-agents, reinforcement-learning, state-of-the-field]
related_posts: false
description: "How simulated patients came to train AI doctors with reinforcement learning, what the evidence says about them, and where the field is still weak."
og_image: /assets/img/blog/preview-simulated-patients.png
last_modified_at: 2026-12-25
_styles: |
  /* an enlarged figure covers the menu bar; on a phone, dense figures keep a readable size and slide sideways */
  .medium-zoom-overlay, .medium-zoom-image--opened { z-index: 1040; }
  @media (max-width: 768px) {
    .fig-scroll { overflow-x: auto; }
    .fig-scroll > * { min-width: 50rem; }
  }
# published: false # DRAFT: remove this line to publish
redirect_from: /journal/2026-12-21-simulated-patients-state/ # its address before the journal became the blog
---

To learn how to take a history, a medical student practises on actors who play patients. AI doctors now learn in a similar way, except that the patient is another language model. In about two years this **simulated patient** went from a way to test chatbots to the environment in which they are trained with reinforcement learning. This note explains how these patients are built, what the evidence says about them, and where the field is still weak. It ends with the common pipeline of current systems.

<details markdown="1">
<summary>Contents</summary>

<!-- prettier-ignore -->
- TOC
{:toc}

</details>

## TL;DR

- **Training against a simulated patient works, mostly as measured in simulation.** Doctors trained this way ask better questions and diagnose better than the same model before training. One study confirmed the gain with people playing the patients, and found it smaller than in simulation.
- **Test patients have become rich.** Simulators built for evaluation offer dozens of personalities and behaviours, and doctors score much lower on the difficult ones.
- **Simulated patients are too easy.** They cooperate more, vary less and hide less than real people, so scores measured on them tend to be optimistic.
- **Outside medicine, the choice of simulated user clearly changes the trained assistant.**
- **Evidence from real patients is thin.** The largest study is a randomised trial with 2,069 patients, which measured the consultation, not health. The other two studies covered here had 100 and 20 patients and no control group.

## Why simulate a patient at all

Language models pass medical exams, but an exam question hands over the whole case. In a consultation the information sits in the patient's head and comes out only if someone asks. The two skills are different:

- In [MediQ](https://arxiv.org/abs/2406.00922) (2024), simply prompting strong models to ask questions before answering made them **worse**, by 11.3% on average.
- In [AgentClinic](https://arxiv.org/abs/2405.07960) (2024), turning exam questions into conversations could push accuracy below a tenth of its original value.
- In an [Oxford trial with 1,298 people](https://doi.org/10.1038/s41591-025-04074-y) (_Nature Medicine_, 2026), language models named the relevant condition in 94.9% of cases when given the full scenario. People using the same models managed it in fewer than 34.5%.

Asking is a sequence of decisions, which suits reinforcement learning (RL). But RL needs thousands of practice conversations, including bad ones, and nobody can run those on real patients. Hence the simulator.

<figure class="nb-fig">
<div class="fig-scroll">
<svg viewBox="0 0 710 262" width="710" role="img" aria-label="Training loop: a case record and a set of rules define the patient simulator, which talks with the doctor agent; a judge scores the transcript and the reward updates the doctor">
<defs><marker id="sp1-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="fb" x="10" y="40" width="150" height="66"/><rect class="ax thin" x="10" y="40" width="150" height="66"/>
<text class="tb tc" x="85" y="67">Case record</text>
<text class="ts tc" x="85" y="86">symptoms, diagnosis</text>
<rect class="fb" x="225" y="40" width="160" height="66"/><rect class="ax thin" x="225" y="40" width="160" height="66"/>
<text class="tb tc" x="305" y="67">Patient simulator</text>
<text class="ts tc" x="305" y="86">a language model</text>
<rect class="fb" x="520" y="40" width="160" height="66"/><rect class="ax thin" x="520" y="40" width="160" height="66"/>
<text class="tb tc" x="600" y="67">Doctor agent</text>
<text class="ts tc" x="600" y="86">the model being trained</text>
<rect class="fb" x="225" y="180" width="160" height="66"/><rect class="ax thin" x="225" y="180" width="160" height="66"/>
<text class="tb tc" x="305" y="207">Patient rules</text>
<text class="ts tc" x="305" y="226">what to reveal, how to talk</text>
<rect class="fb" x="520" y="180" width="160" height="66"/><rect class="ax thin" x="520" y="180" width="160" height="66"/>
<text class="tb tc" x="600" y="207">Judge</text>
<text class="ts tc" x="600" y="226">rules or a language model</text>
<line class="ax" x1="160" y1="73" x2="223" y2="73" marker-end="url(#sp1-a)"/>
<line class="ax" x1="305" y1="180" x2="305" y2="108" marker-end="url(#sp1-a)"/>
<line class="ax" x1="385" y1="62" x2="518" y2="62" marker-end="url(#sp1-a)"/>
<text class="ts tc" x="452" y="54">answers</text>
<line class="ax" x1="520" y1="86" x2="387" y2="86" marker-end="url(#sp1-a)"/>
<text class="ts tc" x="452" y="102">questions</text>
<line class="ax" x1="570" y1="106" x2="570" y2="178" marker-end="url(#sp1-a)"/>
<text class="ts" x="562" y="146" style="text-anchor:end">transcript</text>
<line class="ax" x1="630" y1="180" x2="630" y2="108" marker-end="url(#sp1-a)"/>
<text class="ts" x="638" y="146">reward</text>
</svg>
</div>
<figcaption>The training loop. Only the doctor learns.</figcaption>
</figure>

Background: [Markov Decision Processes](/notebooks/ml/reinforcement-learning/markov-decision-processes/), [Policy Gradients](/notebooks/ml/reinforcement-learning/policy-gradients/), [LLM Agents and Tool Use](/notebooks/ml/llms/agents/).

## How a simulated patient is built

Most designs combine the same four parts.

1. **A case record.** Symptoms, history, medications and the true diagnosis. It comes from exam questions, public datasets such as DDXPlus, de-identified hospital records, or a language model that writes the case.
2. **A disclosure rule.** When does a fact come out? The simplest patient answers whatever is asked. Stricter ones hold back a fact until the question is specific enough, or until the doctor has earned some trust.
3. **A persona.** Personality, health literacy, mood and length of replies.
4. **A checker.** Small models leak facts, contradict the record or fail to end the conversation. [Baichuan-M2](https://arxiv.org/abs/2509.02208) therefore checks each reply against the record before sending it, and [Doctor-R1](https://arxiv.org/abs/2510.04284) automatically discarded 13.8% of its simulated conversations.

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/patient-sim-residencyrl-case.png" alt="A patient case from ResidencyRL: summary, demographics, personality and a block of critical hidden information with the trigger that reveals it" width="1301" height="562" loading="lazy" data-zoomable></div>
<figcaption>What a patient simulator is given. This patient volunteers little, and her new blood-pressure drug, the cause of her swelling, comes out only if the doctor asks for its exact name or class. Fig. 2 of <a href="https://arxiv.org/abs/2608.07418">ResidencyRL</a> (Liévin et al., 2026, CC BY 4.0).</figcaption>
</figure>

## Three lines of work

### 1. Doctors trained against a simulated patient

[AMIE](https://arxiv.org/abs/2401.05654) (Google, 2024) set the pattern: one model played patient, doctor and critic, and the improved conversations became training data. It was not RL, but in a blinded text-based exam with human actors it was rated above primary care physicians on 28 of 32 axes scored by specialists. Since 2025 most work uses RL.

| System                                                        | Training patient                                                   | Reward                                     |
| ------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------ |
| [DoctorAgent-RL](https://arxiv.org/abs/2505.19630) (2025)     | Answers when asked, may refuse                                     | Rules: diagnosis, advice, useful questions |
| [Doctor-R1](https://arxiv.org/abs/2510.04284) (2025)          | Persona, reveals facts gradually                                   | Rubric at every turn, plus the diagnosis   |
| [Baichuan-M3](https://arxiv.org/abs/2602.06570) (2026)        | Passive; 25% of episodes start mid-visit with a patient's question | Rubrics per stage                          |
| [ATPO](https://arxiv.org/abs/2603.02216) (2026)               | Answers from a list of facts                                       | Correct answer to an exam question         |
| [MedExAgent](https://arxiv.org/abs/2605.07058) (2026)         | Seven kinds of noise, such as omissions and wrong self-diagnosis   | Diagnosis, tools, exam cost                |
| [ResidencyRL](https://arxiv.org/abs/2608.07418) (2026)        | Personality, hidden facts, some adversarial patients               | Rubric minus safety penalties              |
| [CoE-Agent](https://arxiv.org/abs/2611.35995) (2026)          | Its beliefs shift as the doctor talks to it                        | RL over a graph of questions and exams     |
| [Psychiatric intake](https://arxiv.org/abs/2610.40476) (2026) | Some facts need trust; mood changes during the talk                | Rubric minus safety penalties              |
| [PsyInterview-Gym](https://arxiv.org/abs/2612.01102) (2026)   | Four model families, nine ways of presenting symptoms              | Agreement with known symptom scores        |

Two patterns stand out. First, **the effort goes into the reward**. Papers compare reward designs in detail, from simple rules to rubrics written for each case. Second, **the doctor exploits whatever is easy**. Baichuan's team reports that its earlier rubrics led to padding, templates and invented details. A [study with fully controlled simulators](https://arxiv.org/abs/2611.12728) found that rewarding only the final outcome can teach a doctor to ask one question and commit.

There is also a practical reason to keep the patient simple: Baichuan-M3 went back to a mostly passive patient because more proactive ones made the simulator unstable.

For a closer look at one system, see the [ResidencyRL note](/blog/2026-12-06-reading-residencyrl/).

### 2. Patients built to test doctors

A second group builds much richer patients for evaluation.

- **[PatientSim](https://arxiv.org/abs/2505.17818)** combines personality, language level, memory and confusion into 37 personas on top of real hospital records.
- **[MedDialBench](https://arxiv.org/abs/2604.06846)** changes five behaviours at graded severity. Invented symptoms cut accuracy 1.7 to 3.4 times more than withheld ones. Asking more questions recovers what was withheld, but does not fix what was invented.
- **[VeriSim](https://arxiv.org/abs/2604.10441)** adds realistic communication noise. Accuracy falls by 15 to 25 points and conversations get 34 to 55% longer.
- **[INTERACT-Med](https://arxiv.org/abs/2612.00262)** derives 107 patient behaviours from 339 publications. From fully cooperative patients to the hardest setting, the share of key facts found drops from 78.1% to 49.3%, and correct decisions from 77.9% to 59.1%. Doctors get only 22.8% of distorted facts corrected.

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/patient-sim-interactmed.png" alt="One clinical case played by a cooperative patient, an information-gated patient, a patient who seeks reassurance and a patient who distorts facts, with good and bad physician replies" width="1402" height="754" loading="lazy" data-zoomable></div>
<figcaption>One case, four patients. The cooperative patient answers a broad question fully; the gated one needs a targeted question; the third seeks reassurance; the last mixes up two symptoms. Overview figure of <a href="https://arxiv.org/abs/2612.00262">INTERACT-Med</a> (Hu et al., 2026, CC BY 4.0).</figcaption>
</figure>

The shared lesson is that a doctor's score depends heavily on who plays the patient. A single accuracy number without a description of the patient says little.

### 3. Simulated users outside medicine

The most direct evidence that the training partner matters comes from general assistants.

- **[Suh et al.](https://arxiv.org/abs/2605.09808)** kept everything fixed except the simulated user, then tested the results on 283 real people. Training against a role-playing language model gave no gain over the untrained assistant (51% win rate). Training against a simulator tuned on real user messages did (58%).
- **[MIMESIS](https://arxiv.org/abs/2610.09484)** trained a simulator on real conversations and 13 human behaviour patterns. Agents trained against it did better than agents trained against GPT-5.5, under all nine unseen simulated users.
- **[BluePen](https://arxiv.org/abs/2612.17625)** shows the failure case. When the simulated user cooperated fully, the agent learned one catch-all question that made the user reveal nearly everything. Its score rose by 14 points, with no real skill behind it.

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/patient-sim-suh.png" alt="Left: the same assistant is trained against a role-playing language model or a learned user simulator, then evaluated with real users. Right: example conversations with each simulated user" width="1889" height="739" loading="lazy" data-zoomable></div>
<figcaption>Judging a simulator by the assistant it trains. The role-playing user (blue) is polite and complete; the learned one (yellow) writes like a real person. Fig. 1 of <a href="https://arxiv.org/abs/2605.09808">Suh et al.</a> (2026, CC BY 4.0).</figcaption>
</figure>

## Are simulated patients like real ones?

They look right, but they do not behave right. In [one study](https://arxiv.org/abs/2607.08625), human graders told simulated from real chats only 55% of the time, close to guessing. Comparisons of behaviour are less flattering.

**They are too easy.** A [study of 31 simulated users](https://arxiv.org/abs/2603.11245) in customer service found most of them more cooperative and uniform than people, which raises the agent's success rate:

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/patient-sim-sim2real.png" alt="Agent success rate with each of 31 simulated users compared with the 63.6 percent success rate with real people; most proprietary models are above the human line" width="1543" height="821" loading="lazy" data-zoomable></div>
<figcaption>Success rate of the same agent with different simulated users. Dashed line: real people (63.6%). Points to the right of it are easier than reality. Fig. 8 of <a href="https://arxiv.org/abs/2603.11245">Zhou et al.</a> (2026, CC BY 4.0).</figcaption>
</figure>

In medicine, [Patients With Personality](https://arxiv.org/abs/2606.17441) replayed 92 real primary-care visits with different simulators. Two widely used ones made the task easier than the real visit for every doctor model, and shrank the gap between the best and worst at identifying the cause from 0.23 to 0.11–0.13. A simulator that holds facts back came closer:

<figure class="nb-fig">
<img src="/assets/img/blog/patient-sim-pwp-difficulty.png" alt="Contextual error rate and cause identification for three doctor models with real visits, PWP, PatientSim and AgentClinic" width="1069" height="661" loading="lazy" data-zoomable style="width:100%;max-width:560px">
<figcaption>Real visits (black) against three simulators. PatientSim and AgentClinic give lower error and higher accuracy than reality. Fig. 6 of <a href="https://arxiv.org/abs/2606.17441">Schlager et al.</a> (2026, CC BY-NC-ND 4.0).</figcaption>
</figure>

**They are too average.** [_The Average Patient_](https://arxiv.org/abs/2611.11679) compared 17 language models with real questionnaire data. At the same total score, simulated patients varied 1.5 to 11 times less than real people, and on most questionnaires reported nearly every symptom at a middling level. Real patients often say "not at all" (Fig. 1 of the paper shows the contrast). Better prompts, personas and larger models reduced the problem without removing it. Giving the model a real symptom profile to put into words recovered half to two thirds of the variation.

**They predict real use poorly.** The Oxford trial repeated its experiment with simulated participants. They identified the condition in 60.7% of cases, against fewer than 34.5% for people, and their results only weakly predicted which scenarios people would struggle with.

## What happens with real people

| Study                                                             | Who played the patient                                    | Result                                                                                                                                                    |
| ----------------------------------------------------------------- | --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [AMIE](https://arxiv.org/abs/2401.05654), 2024                    | Actors, 149 scenarios                                     | Rated above physicians on most axes, in text chat                                                                                                         |
| [DoctorAgent-RL](https://arxiv.org/abs/2505.19630), later version | 20 real patients, online                                  | Exact diagnosis in 70%. No control group                                                                                                                  |
| [AMIE in clinic](https://arxiv.org/abs/2603.08448), 2026          | 100 real patients before a clinic visit                   | No conversation had to be stopped for safety; the final diagnosis was in its list in 90% of cases. No control group                                       |
| [PreA](https://doi.org/10.1038/s41591-025-04176-7), 2026          | 2,069 real patients before a specialist visit, randomised | Consultations 28.7% shorter than usual care; patients rated communication higher, and specialists rated coordination higher. Health outcomes not reported |
| [Psychiatric intake](https://arxiv.org/abs/2610.40476), 2026      | 32 psychiatrists playing patients                         | The trained model beat its base model in 76.7% of 60 matched pairs                                                                                        |

PreA is by far the largest of these. It takes the history before the patient sees a specialist and writes a report for the doctor. It was refined on 300 simulated patients with expert feedback; the paper mentions no RL. The trial shows that such a tool can save time and ease communication in two busy hospitals in western China. It does not show better health.

The psychiatric study also measured the gap between simulated and human patients directly. With the simulated patient instead of psychiatrists, the trained model's interviews shrank from a median of 60 doctor turns to 16, scores rose, and the apparent benefit of training grew from 0.21 to 0.34. The benefit was real, but the simulator overstated it.

## Where the direction stands

| Question                                                  | Status at the end of 2026                                                                                                          |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Can RL with a simulated patient improve a doctor model?   | Yes. Shown by many groups, mostly in simulation                                                                                    |
| Does the improvement carry over to human actors?          | Yes in the one study that compared a model before and after training (psychiatric intake). The gain was smaller than in simulation |
| Does a difficult patient lower a doctor's score?          | Yes, consistently. In the one study that compared them, invented facts did more harm than withheld ones                            |
| Does the choice of simulated user change what is learned? | Yes, shown for general assistants outside medicine                                                                                 |
| Are simulated patients realistic?                         | In wording, often. In behaviour and variety, not yet                                                                               |
| Do AI doctors built this way improve real care?           | One randomised trial (PreA) found shorter and better-rated consultations. Effects on health are unknown                            |

## Open problems

1. **Testing on other patients.** A doctor trained and tested on the same simulator may have learned its habits. Testing on unseen simulators, as PsyInterview-Gym does, is still the exception.
2. **Measuring realism by behaviour.** "Looks human" is a weak test. Better ones compare how much is volunteered, how much patients differ, and how hard they are for a doctor.
3. **Independence.** Patient, doctor and judge often come from the same model family, which can flatter the result.
4. **Real patients.** Controlled studies of health outcomes are the missing step. PreA shows that a large randomised trial is possible.

## How to read a paper in this area

- **Who is the patient?** Look for the model, the disclosure rule and an example conversation.
- **Is the test patient different from the training patient?** If not, treat the gain as an upper bound.
- **Is the judge also the training reward?** If so, look for human ratings or a second judge.
- **How many training runs?** Many ablations rest on a single run.
- **What does the doctor do differently?** Read the questions, not only the accuracy. A higher score with fewer, broader questions can be a shortcut.

Background: [Evaluation Metrics](/notebooks/ml/foundations/evaluation-metrics/), [Train, Validation and Test Sets](/notebooks/ml/foundations/train-validation-test/).

## The common pipeline of current systems

<figure class="nb-fig">
<div class="fig-scroll">
<svg viewBox="0 0 710 300" width="710" role="img" aria-label="Pipeline: cases, patient simulator, consultations, reward and policy update form the training stage; the testing stage goes from the same simulator to unseen simulators, human actors and real patients">
<defs><marker id="sp2-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text class="tb" x="5" y="18">a</text><text class="t" x="22" y="18">Training</text>
<rect class="ax thin" x="5" y="32" width="116" height="58"/><text class="tb tc" x="63" y="57">1 Cases</text><text class="ts tc" x="63" y="75">write and check</text>
<rect class="ax thin" x="151" y="32" width="116" height="58"/><text class="tb tc" x="209" y="57">2 Patient</text><text class="ts tc" x="209" y="75">rules and persona</text>
<rect class="ax thin" x="297" y="32" width="116" height="58"/><text class="tb tc" x="355" y="57">3 Consultation</text><text class="ts tc" x="355" y="75">several per case</text>
<rect class="ax thin" x="443" y="32" width="116" height="58"/><text class="tb tc" x="501" y="57">4 Reward</text><text class="ts tc" x="501" y="75">rubric or rules</text>
<rect class="ax thin" x="589" y="32" width="116" height="58"/><text class="tb tc" x="647" y="57">5 Update</text><text class="ts tc" x="647" y="75">usually GRPO</text>
<line class="ax" x1="121" y1="61" x2="149" y2="61" marker-end="url(#sp2-a)"/>
<line class="ax" x1="267" y1="61" x2="295" y2="61" marker-end="url(#sp2-a)"/>
<line class="ax" x1="413" y1="61" x2="441" y2="61" marker-end="url(#sp2-a)"/>
<line class="ax" x1="559" y1="61" x2="587" y2="61" marker-end="url(#sp2-a)"/>
<path class="ax" d="M647,90 V116 H355 V92" marker-end="url(#sp2-a)"/>
<text class="ts tc" x="501" y="132">repeat with the updated doctor</text>
<text class="tb" x="5" y="172">b</text><text class="t" x="22" y="172">Testing: from the easiest evidence to the strongest</text>
<rect class="ax thin" x="5" y="186" width="150" height="58"/><text class="tb tc" x="80" y="211">6 Same simulator</text><text class="ts tc" x="80" y="229">new cases</text>
<rect class="ax thin" x="188" y="186" width="150" height="58"/><text class="tb tc" x="263" y="211">7 Other simulators</text><text class="ts tc" x="263" y="229">another model family</text>
<rect class="ax thin" x="371" y="186" width="150" height="58"/><text class="tb tc" x="446" y="211">8 Human actors</text><text class="ts tc" x="446" y="229">blinded comparison</text>
<rect class="ax thin" x="554" y="186" width="150" height="58"/><text class="tb tc" x="629" y="211">9 Real patients</text><text class="ts tc" x="629" y="229">in clinic or online</text>
<line class="ax" x1="155" y1="215" x2="186" y2="215" marker-end="url(#sp2-a)"/>
<line class="ax" x1="338" y1="215" x2="369" y2="215" marker-end="url(#sp2-a)"/>
<line class="ax" x1="521" y1="215" x2="552" y2="215" marker-end="url(#sp2-a)"/>
<text class="ts tc" x="80" y="264">most papers</text><text class="ts tc" x="263" y="264">some papers</text><text class="ts tc" x="446" y="264">two in this review</text><text class="ts tc" x="629" y="264">three in this review</text>
</svg>
</div>
<figcaption>The pipeline shared by most current systems. Evidence gets rarer from left to right in panel b.</figcaption>
</figure>

1. **Cases.** Collect or generate patient records, check them for consistency and remove near-duplicates.
2. **Patient.** Give a language model the record, a disclosure rule and a persona, often with a checker on its replies.
3. **Consultation.** Let the doctor model talk to the patient, several times for each case.
4. **Reward.** Score each conversation with rules (was the diagnosis right?), a rubric applied by a judge model, or both, with penalties for unsafe behaviour.
5. **Update.** Make the better conversations more likely, usually with GRPO, and repeat.
6. **Same simulator, new cases.** The basic check that something was learned.
7. **Other simulators and benchmarks.** Shows that the doctor did not just learn one patient's habits.
8. **Human actors.** Blinded comparison with the untrained model or with physicians.
9. **Real patients.** Studies in clinics or online. Among the systems covered here, only AMIE, DoctorAgent-RL and PreA have reported one.

The training half of this pipeline is now routine. The testing half is where most of the uncertainty sits.

## Further reading

- Tu et al., [Towards Conversational Diagnostic AI](https://arxiv.org/abs/2401.05654) (AMIE, 2024).
- Liévin et al., [ResidencyRL](https://arxiv.org/abs/2608.07418) (2026): the most complete training environment so far.
- Zhang et al., [Learning Depression Interviewing through Virtual Patient Interaction](https://arxiv.org/abs/2612.01102) (PsyInterview-Gym, 2026): training and testing on different simulator families.
- Hu et al., [INTERACT-Med](https://arxiv.org/abs/2612.00262) (2026): the broadest list of patient behaviours.
- Suh et al., [judging a user simulator by the assistant it trains](https://arxiv.org/abs/2605.09808) (2026).
- Sun et al., [The Average Patient](https://arxiv.org/abs/2611.11679) (2026): how simulated answers differ from real ones.
- Tao et al., [An LLM chatbot to facilitate primary-to-specialist care transitions](https://doi.org/10.1038/s41591-025-04176-7) (PreA, 2026): the randomised trial with 2,069 patients.
- Bean et al., [Reliability of LLMs as medical assistants for the general public](https://doi.org/10.1038/s41591-025-04074-y) (2026).
