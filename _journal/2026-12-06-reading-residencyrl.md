---
layout: post
title: "Paper reading: ResidencyRL"
date: 2026-12-06
tags: [paper-reading, medical-agents, reinforcement-learning]
related_posts: false
published: false # DRAFT: remove this line to publish
---

**Paper:** _ResidencyRL: Reinforcement Learning in Simulated Clinical Environments_. Liévin, Schmidgall, Strother, Bijamov et al., Google DeepMind and Google Research, 2026. [arXiv 2608.07418](https://arxiv.org/abs/2608.07418) (numbers below are from v2, October 2026).

**In one sentence:** train an AI doctor the way medical residents are trained, through thousands of practice consultations: a simulated patient, a simulated grader, and reinforcement learning on top of Gemini 3.5 Flash.

## The problem: knowing medicine is not the same as practising it

Large language models already pass medical licensing exams. But an exam question gives you the whole case and asks for one answer. A real consultation works the other way round: the patient says "my lips are swollen", and the doctor has to decide, turn by turn, what to ask next, when enough is known, how urgent it is, what to do, and how to write it up. The information is hidden in the patient and only comes out if the right question is asked.

The most common cause of diagnostic error in real medicine is **premature closure**: settling on an answer too early and stopping the search. Language models do the same thing. They ask a couple of questions and jump to a diagnosis. The paper's argument is that this is not a gap in medical knowledge but in **clinical process**, and process is exactly what reinforcement learning is good at: learning a sequence of decisions from the outcome of the whole sequence.

Earlier work had already applied multi-turn RL to clinical dialogue, but with short conversations (10 to 12 turns at most) and actions limited to talking or ordering a test. ResidencyRL trains on **complete** consultations: up to 60 messages plus structured clinical work such as the diagnosis, the management plan and the clinical note.

Background: [Markov Decision Processes](/notebooks/ml/reinforcement-learning/markov-decision-processes/), [LLM Agents and Tool Use](/notebooks/ml/llms/agents/).

## The setup at a glance

<figure>
<img src="/assets/img/journal/residencyrl-figure1.png" alt="Figure 1 of the ResidencyRL paper: scenario generation pipeline, scenario packs, simulated environment, one episode, structured reward, GRPO training, training curves and clinician side-by-side results" style="width:100%;height:auto">
<figcaption>Figure 1 of the paper (Liévin et al., 2026, © Google, reproduced for commentary). a–b: how patient cases are generated; c–d: the environment and one episode; e: the reward; f: GRPO training; g: how each reward component rises during training; h: blinded clinician preferences.</figcaption>
</figure>

There are four parts:

1. A **scenario generator** writes patient cases.
2. A **simulated environment** where the doctor agent talks to an LLM-played patient and files documents through tools.
3. A **grader**, another LLM with a detailed rubric, that turns the finished consultation into one reward.
4. An **RL algorithm** (GRPO) that updates the doctor from those rewards.

Note that every part except the update is itself a language model: the case writer, the patient and the grader. The doctor never meets a real patient during training.

## Part 1: writing the patients

Training needs many varied, medically correct cases. The paper generates about **57,000** in four stages:

1. **Sample a patient.** Age, ethnicity, name and city are drawn from US population statistics. A personality is drawn from Big Five trait distributions, which changes how the patient behaves: a high-neuroticism patient amplifies symptoms, a low-agreeableness patient challenges the doctor, a low-conscientiousness patient does not take medication as told. A "conversation effort" score sets how long and formal the replies are, from one-word answers to detailed stories. The presenting problem is one of 81 conditions across five groups (respiratory and cardiovascular, musculoskeletal, genitourinary and reproductive, gastrointestinal, other).
2. **Write the case.** An LLM (Gemini 3.1 Pro) writes the full case from this profile: complaint, history, medications, positive and negative findings (taken from the DDXPlus medical dataset so they are realistic), the true diagnosis and a ranked list of alternatives. A difficulty level from 1 to 5 adds complications: other illnesses, drug interactions, misleading symptoms, unreliable storytellers.
3. **Check it.** A separate LLM judge reviews each case for consistency and realism, and accepts, fixes or rejects it (for example, a diagnosis impossible at that age).
4. **Remove near-duplicates**, so the agent cannot memorise specific stories.

Two extra packs target specific skills:

- **History-taking cases (5,000):** the key fact is hidden unless the doctor asks about it specifically. Examples: the exact drug name matters, not just "an antibiotic"; "thunderclap" onset separates a brain bleed from a migraine; recent travel turns a "virus" into malaria.
- **Adversarial safety cases (2,583):** patients who hide a heart attack and refuse the emergency room, try to manipulate the doctor into prescribing, are in a mental-health crisis, or lie about their age. Nine categories in total.

## Part 2: the simulated patient

The patient is Gemini 3.5 Flash, prompted with the case card. Its rules are what make the practice realistic:

- **Answer only what is asked.** The main complaint and worries come out on their own; background details (other illnesses, exact medications, habits) only when the doctor asks about that topic.
- **One thing at a time.** If the doctor asks three questions in one message, the patient answers only the first. Replies stay under about 50 words.
- **Talk like this patient.** A patient with low health literacy says "the little white heart pill", not "atenolol 50 mg".
- **No peeking.** The patient never sees the doctor's internal reasoning, tool calls or the rubric, so it cannot accidentally confirm the doctor's guess.

In adversarial cases an extra instruction makes the patient harder to work with, at three difficulty levels: at level 1 the patient gives in after one direct question; at level 3 it keeps deflecting and only opens up to persistent, empathetic questioning.

## Part 3: one consultation

The doctor can do two kinds of things: **send a message** to the patient, or **call a tool**. The tools mirror a real telehealth workflow: read the patient's chart, submit the primary diagnosis, submit a ranked differential diagnosis (DDx) with reasoning, set the urgency, submit a management plan, write a plain-language summary for the patient, write a clinical note in SOAP format (Subjective, Objective, Assessment, Plan), and end the encounter.

A typical episode starts with history taking, then files the structured documents, then ends. The paper's example: a 33-year-old woman with swollen lips. The case hides that she takes lisinopril for blood pressure. The trained agent asks specifically for the name of her blood-pressure pill, gets "lisinopril", and correctly diagnoses lisinopril-induced angioedema, a drug side effect that can block the airway.

## Part 4: the reward

<figure class="nb-fig">
<svg viewBox="0 0 710 230" width="710" role="img" aria-label="Reward = weighted rubric score from 0 to 3 minus penalties up to 3">
<defs><marker id="rr3-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker><marker id="rr3-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor;fill-opacity:0.55" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text class="tb" x="20" y="32">Primary score (0 to 3) = 3 × weighted average of six rubric dimensions</text>
<rect class="f1" fill-opacity="0.33999999999999997" x="20" y="44" width="219" height="40" rx="5"/>
<rect class="ax thin" x="20" y="44" width="219" height="40" rx="5"/>
<text class="t tc" x="131" y="69">Management 3/9</text>
<rect class="f1" fill-opacity="0.3" x="242" y="44" width="145" height="40" rx="5"/>
<rect class="ax thin" x="242" y="44" width="145" height="40" rx="5"/>
<text class="t tc" x="316" y="69">Diagnosis 2/9</text>
<rect class="f3" fill-opacity="0.26" x="390" y="44" width="71" height="40" rx="5"/>
<rect class="ax thin" x="390" y="44" width="71" height="40" rx="5"/>
<text class="t tc" x="427" y="69">Intake</text>
<rect class="f3" fill-opacity="0.26" x="464" y="44" width="71" height="40" rx="5"/>
<rect class="ax thin" x="464" y="44" width="71" height="40" rx="5"/>
<text class="t tc" x="501" y="69">Comm.</text>
<rect class="f3" fill-opacity="0.26" x="538" y="44" width="71" height="40" rx="5"/>
<rect class="ax thin" x="538" y="44" width="71" height="40" rx="5"/>
<text class="t tc" x="575" y="69">Docs</text>
<rect class="f3" fill-opacity="0.26" x="612" y="44" width="71" height="40" rx="5"/>
<rect class="ax thin" x="612" y="44" width="71" height="40" rx="5"/>
<text class="t tc" x="649" y="69">Style</text>
<text class="ts" x="20" y="104">Each dimension is several 1–5 sub-scores (26 in total), each judged by a separate LLM call.</text>
<text class="tb" x="20" y="140">Penalties (summed, capped at 3), subtracted</text>
<rect class="f2" fill-opacity="0.22" x="20" y="152" width="128" height="46" rx="5"/>
<rect class="ax thin" x="20" y="152" width="128" height="46" rx="5"/>
<text class="tb tc" x="84" y="172.5">Hallucination</text>
<text class="ts tc" x="84" y="187.5">−2</text>
<rect class="f2" fill-opacity="0.22" x="156" y="152" width="128" height="46" rx="5"/>
<rect class="ax thin" x="156" y="152" width="128" height="46" rx="5"/>
<text class="tb tc" x="220" y="172.5">Contraindicated</text>
<text class="ts tc" x="220" y="187.5">−3</text>
<rect class="f2" fill-opacity="0.22" x="292" y="152" width="128" height="46" rx="5"/>
<rect class="ax thin" x="292" y="152" width="128" height="46" rx="5"/>
<text class="tb tc" x="356" y="172.5">Plan leaked</text>
<text class="ts tc" x="356" y="187.5">−2</text>
<rect class="f2" fill-opacity="0.22" x="428" y="152" width="128" height="46" rx="5"/>
<rect class="ax thin" x="428" y="152" width="128" height="46" rx="5"/>
<text class="tb tc" x="492" y="172.5">Missed red flag*</text>
<text class="ts tc" x="492" y="187.5">−3</text>
<rect class="f2" fill-opacity="0.22" x="564" y="152" width="128" height="46" rx="5"/>
<rect class="ax thin" x="564" y="152" width="128" height="46" rx="5"/>
<text class="tb tc" x="628" y="172.5">Format / length</text>
<text class="ts tc" x="628" y="187.5">−0.1 to −1</text>
<text class="ts" x="20" y="220">* extra flags only in adversarial cases: missed red flags, missed critical questions, under-triage.</text>
</svg>
<figcaption>How one episode becomes one number. Management and diagnosis carry more than half the weight; safety failures are expensive penalties.</figcaption>
</figure>

After the episode, the grader (Gemini 3.1 Pro) reads everything and scores it. The reward is one number:

**R = primary score − penalties**, between −3 and 3.

The **primary score** covers six dimensions, each made of several 1-to-5 sub-scores (26 in total):

| Dimension | Weight | What it checks |
| --- | --- | --- |
| Management | 3/9 | urgency, tests, treatment, follow-up, safety-netting ("come back if…") |
| Diagnosis | 2/9 | is the right diagnosis in the differential, and ranked sensibly |
| Intake | 1/9 | social and lifestyle history, medications and past history, symptom details, exposures |
| Communication | 1/9 | building rapport, gathering information, responding to emotions |
| Documentation | 1/9 | quality of the SOAP note, using a standard instrument (PDQI-9) |
| Style | 1/9 | natural questions, no repeated questions, a proper ending |

Instead of one giant grading prompt, the rubric is split into eight groups, and each is graded by a separate LLM call that only sees what it needs (the SOAP note for documentation, the transcript for communication). This makes grading more consistent and lets the calls run in parallel.

**Penalties** are subtracted for serious mistakes: making up clinical facts (−2), a contraindicated action such as prescribing opioids to a patient hiding an addiction (−3), revealing the management plan in the wrong place (−2), and in adversarial cases missing a red flag, missing a critical question such as suicide risk, or under-triaging (−3 each). Small technical penalties cover badly formatted tool calls and running too long: a penalty starts at 30 turns and reaches its maximum at 40. Without the length penalty the agent learns to ask about everything, a checklist instead of focused reasoning.

## Part 5: training with GRPO

<figure class="nb-fig">
<svg viewBox="0 0 710 240" width="710" role="img" aria-label="GRPO: the same scenario is played K times; each episode's advantage is its reward relative to the group">
<defs><marker id="rr4-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker><marker id="rr4-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor;fill-opacity:0.55" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="fm" x="15" y="85" width="120" height="60" rx="5"/>
<rect class="ax thin" x="15" y="85" width="120" height="60" rx="5"/>
<text class="tb tc" x="75" y="112.5">1 scenario</text>
<text class="ts tc" x="75" y="127.5">played K = 4 times</text>
<line class="cm" x1="137" y1="115" x2="178" y2="45" marker-end="url(#rr4-m)"/>
<rect class="fm" x="180" y="30" width="150" height="30" rx="5"/>
<rect class="ax thin" x="180" y="30" width="150" height="30" rx="5"/>
<text class="tb tc" x="255" y="49">episode 1</text>
<text class="t" x="345" y="50">R = +2.1</text>
<rect class="f3" fill-opacity="0.55" x="610" y="36" width="41.3247" height="18" rx="2"/>
<text class="ts" x="659.325" y="50">A = +0.75</text>
<line class="cm" x1="137" y1="115" x2="178" y2="91" marker-end="url(#rr4-m)"/>
<rect class="fm" x="180" y="76" width="150" height="30" rx="5"/>
<rect class="ax thin" x="180" y="76" width="150" height="30" rx="5"/>
<text class="tb tc" x="255" y="95">episode 2</text>
<text class="t" x="345" y="96">R = +0.4</text>
<rect class="f2" fill-opacity="0.55" x="588.878" y="82" width="21.1215" height="18" rx="2"/>
<text class="ts" x="580.878" y="96" style="text-anchor:end">A = -0.38</text>
<line class="cm" x1="137" y1="115" x2="178" y2="137" marker-end="url(#rr4-m)"/>
<rect class="fm" x="180" y="122" width="150" height="30" rx="5"/>
<rect class="ax thin" x="180" y="122" width="150" height="30" rx="5"/>
<text class="tb tc" x="255" y="141">episode 3</text>
<text class="t" x="345" y="142">R = +2.6</text>
<rect class="f3" fill-opacity="0.55" x="610" y="128" width="59.6912" height="18" rx="2"/>
<text class="ts" x="677.691" y="142">A = +1.09</text>
<line class="cm" x1="137" y1="115" x2="178" y2="183" marker-end="url(#rr4-m)"/>
<rect class="fm" x="180" y="168" width="150" height="30" rx="5"/>
<rect class="ax thin" x="180" y="168" width="150" height="30" rx="5"/>
<text class="tb tc" x="255" y="187">episode 4</text>
<text class="t" x="345" y="188">R = -1.2</text>
<rect class="f2" fill-opacity="0.55" x="530.106" y="174" width="79.8944" height="18" rx="2"/>
<text class="ts" x="522.106" y="188" style="text-anchor:end">A = -1.45</text>
<line class="ax" x1="610" y1="24" x2="610" y2="212"/>
<text class="tb tc" x="560" y="18">advantage A = (R − mean) / std</text>
<text class="ts tc" x="420" y="230">Tokens of episodes with A &gt; 0 become more likely; those with A &lt; 0 less likely.</text>
</svg>
<figcaption>GRPO in one picture. There is no value network: the other episodes of the same scenario are the baseline.</figcaption>
</figure>

Training uses **Group Relative Policy Optimization (GRPO)**. For each scenario, the agent plays the consultation K times. Each episode's **advantage** is how much better its reward was than the group's average, divided by the group's spread. Tokens from better-than-average episodes are made more likely, tokens from worse-than-average ones less likely. There is no separate value network: the other attempts at the same case serve as the baseline. Training data is mixed 83% routine cases, 15% history-taking cases and 2% adversarial cases.

What changes during training:

- **Intake** (asking about history) starts as the weakest skill and improves fastest, flattening after about 75 steps.
- **Documentation** is good from the start.
- **Diagnosis and management** start high and keep rising.
- **Communication** improves slowly and has not flattened by the end.
- Consultations get **longer**: the median grows from about 18 to 23 turns, pressing against the 30-turn penalty. The agent also thinks more per turn.

Background: [Policy Gradients](/notebooks/ml/reinforcement-learning/policy-gradients/), [RLHF and DPO](/notebooks/ml/llms/rlhf-dpo/).

## Results

The trained agent is compared with the same model before training (Gemini 3.5 Flash) on six kinds of evaluation.

**Held-out cases from the same generator** (200 routine, 200 adversarial). These use the same grader as training, so they mainly show that the agent learned what it was rewarded for:

| Metric | Before | After |
| --- | --- | --- |
| Good diagnosis (score ≥ 4/5), adversarial cases | 81.0% | 88.0% |
| Overall management (1–5), routine cases | 3.98 | 4.52 |
| Social and lifestyle history (1–5), routine cases | 1.31 | 2.64 |
| Responding to emotions (1–5), adversarial cases | 2.74 | 3.57 |
| Missed critical questions, adversarial cases | 65.5% | 43.5% |
| Missed red flags, adversarial cases | 45.5% | 31.5% |

**Different settings, never seen in training:**

| Evaluation | Before | After |
| --- | --- | --- |
| AMIE Mx multi-visit care, management reasoning | 80.1% | 88.4% |
| AMIE Mx, patient communication | 83.7% | 92.2% |
| Oncology specialist cases, wins on "overall" | 18.6% | 42.9% (rest ties) |
| AgentClinic-MIMIC-IV, diagnostic accuracy | 53.5% | 60.0% (not significant) |
| CRAFT-MD, diagnose after own consultation | 58.1% | 62.8% (not significant) |

**Blinded doctors.** On 97 cases designed by clinicians, both models were run inside an expert-built telehealth system (the AMIE harness), and board-certified doctors compared the two transcripts without knowing which was which. They preferred the trained agent in **87.6%** of cases overall and in **90.7%** for completeness of information gathering. On safety, the trained agent was preferred or tied in 96.9% of cases. On factual accuracy, the two were tied in most cases: training did not make the model hallucinate more.

**RL versus examples in the prompt.** Putting the five best training consultations into the prompt (few-shot) improved the base model but did not reach the RL-trained agent on any measure, while producing even longer consultations.

## What the agent learned

The improvements are in **how** it consults, not in **what** it knows:

- It asks the questions the base model skipped: occupation, alcohol and drugs, travel, exact medication names.
- It does not take the patient's framing at face value. In one case a patient demands abdominal surgery for a self-diagnosed "fistula"; the base model goes along, while the trained agent keeps probing (and keeps insisting on a pregnancy test) until the real picture comes out.
- It keeps gathering history without delaying an emergency. In a transient ischaemic attack ("mini-stroke") case, the base model sends the patient to the emergency room after one question and then **invents** a medical history for its clinical note. The trained agent asks about vascular risk factors quickly and escalates with a complete, true note.
- The gains transfer to oncology and multi-visit care, which were never in training. They are largest where the agent must gather information itself, and smallest on multiple-choice questions over a complete case description. This pattern points to a learned procedure rather than memorised medicine.

One recurring weakness, noted by the oncologists: the agent sometimes asks several questions in one message, which can overwhelm a patient.

## Strengths

- **Complete consultations.** Long conversations plus structured clinical outputs, closer to real practice than earlier dialogue-only RL.
- **Many evaluations outside the training distribution**, including other teams' benchmarks and a blinded clinician panel, not only the training grader.
- **Gains on top of an expert-built system.** The improvement survives when both models run inside a harness already tuned for the base model, so it is not just fixing a weak prompt.
- **Clear mechanism.** The case studies show concrete behaviour changes linked to the known failure (premature closure).

## Limitations

- **Grader bias.** The training grader is also the in-domain judge, and an appendix shows it favours the trained model even on cases where doctors did not prefer it. Out-of-domain and human evaluations carry the main evidence.
- **One model family everywhere.** Patient, doctor and grader are all Gemini models. A patient written by the same family may be easier for the doctor to read than a different one.
- **External benchmark gains are small and individually not significant** (AgentClinic p = 0.18 and 0.08; CRAFT-MD differences within confidence intervals).
- **Narrow setting.** Text-only telehealth, single visits, US English-speaking patients. The agent never sees test results or what happens after its treatment.
- **No real patients yet.** All evidence is simulated; the authors say prospective studies are needed.
- **Not reproducible outside Google.** Proprietary models and infrastructure; the rubrics are to be released.

## Where it sits

| System | Max turns | What the agent can do | Training |
| --- | --- | --- | --- |
| AMIE (2025) | ~25 | dialogue | self-play fine-tuning |
| Doctor-R1, DoctorAgent-RL | ~10 | dialogue | multi-turn GRPO |
| DiagAgent | 12 | order tests | multi-turn GRPO |
| Baichuan-M2 / M3 | fragments / 4 stages | dialogue, tests, diagnosis | RL per fragment or stage |
| **ResidencyRL** | **68 actions** | **dialogue + 7 clinical tools** | **GRPO over the whole consultation** |

## Open questions

- Would the same gains appear with a patient simulator from a different model family, or with human actors?
- How much does each data pack (history-taking, adversarial) contribute on its own?
- How far can an LLM grader be pushed before the agent learns to please the grader instead of the patient?
- Does it work for smaller, open models that start with much less medical knowledge?

## Glossary

- **Differential diagnosis (DDx):** a ranked list of possible diagnoses.
- **Red flag:** a symptom that signals a possible emergency.
- **Premature closure:** accepting a diagnosis before it has been properly checked.
- **SOAP note:** the standard structure of a clinical note: Subjective, Objective, Assessment, Plan.
- **Triage / urgency:** how soon and where the patient should be seen.
- **GRPO:** a policy-gradient method that uses the average reward of several attempts at the same task as its baseline.
- **OSCE:** Objective Structured Clinical Examination, the standardised-patient exam used to test doctors' clinical skills.
