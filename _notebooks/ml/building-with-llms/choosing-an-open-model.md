---
title: Choosing an Open Model
updated: 2027-01-02
order: 1
tags: [llms]
aliases: [Open Weights, Model Names, GGUF]
---

> **Why it matters.** Hundreds of thousands of trained language models can be downloaded for free. What you download is the model's **weights**, the numbers it learned in training. The models have names like `Qwen3-30B-A3B-Instruct-2507`, which we use as the example. The name already helps you judge whether the model will fit on your machine, how fast it will write and whether you can talk to it. This note shows how to read it, how to do the short calculation before a 60 GB download, and what "open" does and does not allow.

**Builds on:** [[Language Models]] · [[Quantization]] · [[KV Cache]] · [[Mixture of Experts]]<br>**Leads to:** [[Retrieval-Augmented Generation]] · [[LLM Agents and Tool Use]] · [[Fine-Tuning and LoRA]] · [[LLM Security]]
{: .nb-path}

## Reading a model's name

<figure class="nb-fig">
<svg viewBox="0 0 640 128" width="640" role="img" aria-label="The name Qwen3-30B-A3B-Instruct-2507 with a note on each part: family and generation, 30.5 billion weights in total, about 3 billion used per token, trained to follow instructions, released in July 2025.">
<text x="78.32" y="40" text-anchor="middle" textLength="112.64" lengthAdjust="spacingAndGlyphs" style="fill:var(--f1);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">Qwen3</text>
<text x="146.36" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M22,50 H134.64 M78.32,50 L60,84" style="fill:none;stroke:var(--f1);stroke-width:1.6"/>
<text class="t tc" x="60" y="101">family and</text>
<text class="t tc" x="60" y="118">generation</text>
<text x="190.1" y="40" text-anchor="middle" textLength="64.04" lengthAdjust="spacingAndGlyphs" style="fill:var(--f2);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">30B</text>
<text x="233.84" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M158.08,50 H222.12 M190.1,50 L190,84" style="fill:none;stroke:var(--f2);stroke-width:1.6"/>
<text class="t tc" x="190" y="101">30.5 billion</text>
<text class="t tc" x="190" y="118">weights in total</text>
<text x="277.58" y="40" text-anchor="middle" textLength="64.04" lengthAdjust="spacingAndGlyphs" style="fill:var(--f2);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">A3B</text>
<text x="321.32" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M245.56,50 H309.6 M277.58,50 L318,84" style="fill:none;stroke:var(--f2);stroke-width:1.6"/>
<text class="t tc" x="318" y="101">about 3 billion</text>
<text class="t tc" x="318" y="118">used per token</text>
<text x="420.14" y="40" text-anchor="middle" textLength="174.2" lengthAdjust="spacingAndGlyphs" style="fill:var(--f3);font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">Instruct</text>
<text x="518.96" y="40" text-anchor="middle" style="fill:currentColor;fill-opacity:0.5;font-size:24px;font-family:ui-monospace,Menlo,Consolas,monospace">-</text>
<path d="M333.04,50 H507.24 M420.14,50 L446,84" style="fill:none;stroke:var(--f3);stroke-width:1.6"/>
<text class="t tc" x="446" y="101">trained to follow</text>
<text class="t tc" x="446" y="118">instructions</text>
<text x="574.04" y="40" text-anchor="middle" textLength="86.72" lengthAdjust="spacingAndGlyphs" style="fill:currentColor;font-size:26px;font-weight:600;font-family:ui-monospace,Menlo,Consolas,monospace">2507</text>
<path d="M530.68,50 H617.4 M574.04,50 L576,84" style="fill:none;stroke:currentColor;stroke-width:1.6"/>
<text class="t tc" x="576" y="101">released</text>
<text class="t tc" x="576" y="118">July 2025</text>
</svg>
<figcaption>Figure 1. A model name with its parts marked. Other makers use another order, but the same kinds of parts.</figcaption>
</figure>

| Part of a name | What it tells you |
|---|---|
| **8B, 30B** | the number of weights, in billions. It decides how much memory you need. |
| **A3B** | only about 3 billion weights are used for each token, because the model is a [[Mixture of Experts]]: its layers are split into parts, the experts, and each token passes through only a few of them. This number decides how fast the model writes. |
| **Base** | trained only to continue text (see [[Language Models]]). Ask it a question and it may answer with more questions. |
| **Instruct**, **Chat**, **it** | trained further to follow instructions ([[Fine-Tuning and LoRA]], [[RLHF and DPO]]). This is the one to talk to. |
| *no suffix* | depends on the maker: a plain Llama name is a base model, a plain Qwen3 or gpt-oss name is a chat model. Check the model's page. |
| **Thinking**, **Reasoning** | writes intermediate steps before it answers ([[Reasoning and Chain-of-Thought]]). |
| **Distill** | a smaller model trained on the outputs of a larger one ([[Knowledge Distillation]]). |
| **GGUF, AWQ, GPTQ, Q4, FP8** | a compressed copy, which stores each weight with fewer bits ([[Quantization]]). AWQ and GPTQ are two methods for this, Q4 means about 4 bits per weight, and FP8 means 8-bit floating-point numbers. GGUF is a file format, not a method: it is the format of the program llama.cpp, popular on laptops. |

There is no official standard. Two things on the model's page matter as much as the name:

- **The model card**, the description. It should state the license, how long a text the model can read, the languages, and how it was tested. An empty card is a reason to look elsewhere.
- **Who uploaded it.** `Qwen/...` comes from the makers. The same name under another account is a copy, perhaps compressed, perhaps changed.

## Will it fit?

To write at full speed, the graphics card needs the weights in its own memory. (Some programs can leave part of them in the computer's ordinary memory, which is slower.) A weight is stored with a certain number of bits, and 8 bits are one byte, so the weights take

$$
\text{memory in bytes} \approx \text{number of weights} \times \frac{\text{bits per weight}}{8} .
$$

**By hand.** Our example, Qwen3-30B-A3B, has 30.5 billion weights, which the name rounds to 30. At 16 bits, which is 2 bytes each, they take $$30.5 \times 2 = 61$$ GB (1 GB is a billion bytes). Strong cards for desktop computers have 24 to 32 GB; we take 24, so this does not fit. But the same model is offered in compressed copies ([[Quantization]]), with names like `Q4_K_M`. That one uses about 4.9 bits per weight on average, more than 4 because some weights are kept at higher precision: $$30.5 \times 4.9 / 8 \approx 18.7$$ GB, which fits.

<figure class="nb-fig">
<svg viewBox="0 0 640 152" width="640" role="img" aria-label="File sizes: 16 bit 61.1 GB, Q8 32.5 GB, Q4 18.6 GB, Q2 11.3 GB. A line marks a 24 GB card; only Q4 and Q2 lie below it.">
<text class="t" x="82" y="44" text-anchor="end">16 bit</text>
<rect x="92" y="30" width="464.36" height="18" style="fill:currentColor;fill-opacity:0.3"/>
<text class="tb" x="564.36" y="44">61.1 GB</text>
<text class="t" x="82" y="74" text-anchor="end">Q8_0</text>
<rect x="92" y="60" width="246.848" height="18" style="fill:currentColor;fill-opacity:0.3"/>
<text class="tb" x="346.848" y="74">32.5 GB</text>
<text class="t" x="82" y="104" text-anchor="end">Q4_K_M</text>
<rect x="92" y="90" width="141.056" height="18" class="f1"/>
<text class="tb" x="225.056" y="104" style="text-anchor:end;fill:#fff">18.6 GB</text>
<text class="t" x="82" y="134" text-anchor="end">Q2_K</text>
<rect x="92" y="120" width="85.576" height="18" class="f1"/>
<text class="tb" x="169.576" y="134" style="text-anchor:end;fill:#fff">11.3 GB</text>
<line class="c2 thick" x1="274.4" y1="22" x2="274.4" y2="146"/>
<text class="tb tc" x="274.4" y="16" style="fill:var(--f2)">24 GB card</text>
</svg>
<figcaption>Figure 2. Real file sizes of Qwen3-30B-A3B at four precisions. The number after Q is roughly the bits per weight. Below 4 bits the answers usually get noticeably worse, so Q4 is the common choice. The Q4 file has 18.6 GB; the 18.7 GB in the text come from the rounded 4.9 bits.</figcaption>
</figure>

The weights are not all. The model also stores, for every token it has read or written, the key and value vectors that its attention layers will need again. This is the [[KV Cache]], and it grows with each token. In this model a token has 2 vectors (a key and a value) in each of 48 layers for each of 4 key–value heads, and every vector has 128 numbers of 2 bytes. That is $$2 \cdot 48 \cdot 4 \cdot 128 \cdot 2 = 98{,}304$$ bytes, about 98 kB per token. A text of 32,768 tokens, usually called 32K, adds about 3.2 GB: $$18.7 + 3.2 = 21.9$$ GB. It still fits into 24 GB, with about 2 GB to spare.

<figure class="nb-fig">
<div class="nb-widget" data-widget="model-fit" data-config='{"model": 1, "bits": 3}'></div>
<figcaption>Try it: at 16 bits the model is far too large for a 24 GB card. Which settings make it fit? Then make the text longer, and compare with Qwen3-32B, which has nearly the same size but stores more than twice as much per token.</figcaption>
</figure>

## Will it be fast enough?

Here the "A3B" matters. To write one token, the computer must read from memory every weight that takes part in the calculation. These are the *active* weights. It cannot write a token faster than it can read them, so memory speed sets a limit (the sign $$\lesssim$$ means "at most about"):

$$
\text{tokens per second} \lesssim \frac{\text{memory speed}}{\text{size of the active weights}} .
$$

**By hand.** Take a laptop whose memory delivers 100 GB per second, and two models at 4.9 bits per weight. Qwen3-32B is an ordinary model: it uses all its 32.8 billion weights for every token, and they take $$32.8 \times 4.9 / 8 = 20.1$$ GB. Qwen3-30B-A3B uses 3.3 billion of its weights per token (the name rounds this to 3), which take $$3.3 \times 4.9 / 8 = 2.0$$ GB. The last column is 100 divided by the column before it.

| Model | Must be stored | Read per token | At most |
|---|---|---|---|
| Qwen3-32B | 20.1 GB | 20.1 GB | 5 tokens per second |
| Qwen3-30B-A3B | 18.7 GB | 2.0 GB | 50 tokens per second |

Both need almost the same memory. But Qwen3-32B writes at most 5 tokens per second, slower than many people read, and Qwen3-30B-A3B up to 50. This is the advantage of a [[Mixture of Experts]]: all experts must be stored, but only a few work on each token. Real speeds are lower than this limit, because the calculation itself also takes time. With a long prompt you also wait before the first word, because the model must read the whole prompt first.

## Open weights are not the same as open source

"Open" is used for quite different things. What matters is what you receive and what you may do with it.

| | You receive | Example |
|---|---|---|
| **Closed** | answers, through a website or an API (a way for your program to send requests to the maker's computers) | most of the largest commercial models |
| **Open weights** | the trained numbers, to run and adapt yourself | Qwen3, gpt-oss, Llama |
| **Open source** in the strict sense | also the code and enough information about the training data to build a similar model | OLMo 2 |

The strict sense is the [definition of the Open Source Initiative](https://opensource.org/ai/open-source-ai-definition). Most models that are called open source in the news are open-weight models: you can use them, but you cannot see what they learned from.

The **license** says what you may do. Apache 2.0, a standard license also used for much open-source software and chosen for Qwen3 and gpt-oss, allows nearly everything, including commercial use. The [Llama 3.1 license](https://www.llama.com/llama3_1/license/) has extra conditions: products must show "Built with Llama", and very large companies need a separate permission. Read it before you build on a model, not after.

Open weights let you keep your data on your own machine, look inside the model, and repeat an experiment years later with exactly the same model. In return you run and secure it yourself. And a release is final: weights that have been downloaded cannot be recalled, which matters for [[LLM Security#Open weights change the picture|security]].

## Is the file safe?

A model file should contain numbers and nothing else. Older formats are based on *pickle*, Python's way of saving any object to a file, and can also contain instructions that run **when the file is opened**. The format **safetensors** holds only the numbers and a description of their shapes, so nothing can run, and it is the normal choice today. Be careful with models that ask you to allow their own code (`trust_remote_code`): that is a program from a stranger. And safe to open does not mean harmless in use, since a model can be [[LLM Security#Poison in the training data|poisoned]]: trained on purpose to behave badly in certain situations.

## Then try it on your own task

Usually three or four models remain that fit, are fast enough and may be used. Public test scores help little with the final choice, because they were measured on tasks that may differ from yours, and some test questions may have been in the training data ([[Benchmarks]]). Take 50 to 200 examples of your real task and compare. Three traps are common:

- **Wrong chat format.** Each family marks "user" and "assistant" in its own way. With the wrong marks, a good model looks bad. Use the template that comes with the model.
- **Testing one version, using another.** If you will run the Q4 copy, test the Q4 copy.
- **Judging by one language.** If your users write Vietnamese, test in Vietnamese. It also needs [[Tokenization|more tokens]] for the same text in many models, so it writes more slowly and fills the context, the amount of text the model can take in at once, sooner.

Start with the smallest model that might do. If it fails, you have learned what is hard about your task, and the larger ones are still there.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">You have a graphics card with 24 GB. Which of these can you chat with: an 8B Instruct model at 16 bits, a 30B Instruct model at 16 bits, or a 30B Base model at 4.9 bits?</summary>

Only the first. The 8B model takes $$8 \times 2 = 16$$ GB, which fits with room for the KV cache. The 30B model at 16 bits needs about 60 GB. The third one fits, at $$30 \times 4.9 / 8 \approx 18$$ GB, but a Base model only continues text and was not trained to answer.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two models have 30 billion weights in total. One is called 30B, the other 30B-A3B. Which needs less memory, and which writes faster?</summary>

The weights need the same memory, since all experts have to be stored. The A3B writes up to about ten times faster, because only about 3 billion weights are read for each token (see [Will it be fast enough?](#will-it-be-fast-enough)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A news article calls a model "open source". The weights can be downloaded, and nothing is said about the training data. What is the more exact term, and what can you not do?</summary>

It is an *open-weight* model. You can run and adapt it as far as the license allows, but you cannot check what it learned from, and you cannot build it again (see [Open weights are not the same as open source](#open-weights-are-not-the-same-as-open-source)).

</details>

## Learn more

- Hugging Face on [model cards](https://huggingface.co/docs/hub/model-cards) and [GGUF files](https://huggingface.co/docs/hub/gguf): what the pages and file names contain.
- [The card of Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507): a good one to practise on.
- Hugging Face on [the risk of pickle files](https://huggingface.co/docs/hub/security-pickle), and [safetensors](https://huggingface.co/docs/safetensors).
- [The Open Source AI Definition](https://opensource.org/ai/open-source-ai-definition): two pages, and clearer than most debates about it.
