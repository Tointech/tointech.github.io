---
title: Tokenization
author: Claude (AI)
status: seed
updated: 2026-12-26
order: 2
tags: [llms, nlp]
aliases: [BPE, Byte-Pair Encoding, Tokenizer]
---
> **Why it matters.** A [[Language Model]] does not read letters or words; it reads integer token ids from a fixed vocabulary. The tokenizer decides how text becomes those ids, and with it the vocabulary size $$V$$ (the width of the final [[Softmax]] and of the [[Embeddings]] table), how many tokens a document costs, and a surprising number of odd model behaviours, from bad arithmetic to failing to count the letters in a word.

**Builds on:** [[Language Models]] · [[Embeddings]] · [[Softmax]] · [[Attention]]<br>**Leads to:** [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Reasoning and Chain-of-Thought]] · [[Vision Transformer]]
{: .nb-path}

## Characters, words or subwords?
There are two bad extremes. **Characters** give a tiny vocabulary and never meet an unknown symbol, but sequences become very long, and [[Attention]] cost grows with the square of the length. **Whole words** give short sequences, but the vocabulary explodes (every name, typo, number and inflection), and any word not in it becomes a useless "unknown" token.

**Subword** tokenization sits in between: frequent words get a single token ("the", " language"), rare words are spelled out from frequent pieces ("token" + "ization"). Byte-pair encoding (BPE) finds those pieces with a greedy rule: start from single symbols and keep gluing together the pair that occurs most often.

Figure 1 shows the difference on translation. Every system handles frequent words equally well; they part ways on rare words, where a word-level model runs out of vocabulary and a subword model does not.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-rare-word-f1.png" alt="Line plot of unigram F1, 0 to 1, against training-set frequency rank of the word on a log axis from 1 to about 2 million, for five English to German translation systems. All curves coincide, falling from 0.83 to about 0.45, up to rank 50,000 (first grey line). Past rank 500,000 (second grey line) the word-level system with an unknown token (WUnk, dotted black) drops to 0, the word-level system with a back-off dictionary (WDict, solid black) falls to about 0.17, and the BPE (orange) and character-bigram (red, blue dashed) systems stay near 0.3." width="460" loading="lazy">
<figcaption>Figure 1. Translation quality per word (unigram F1, English→German) against how frequent the word was in the training data, from the most common (rank 1) to words seen once or never. Up to rank 50,000 all systems are the same. Beyond the 500,000-word vocabulary of the word-level systems, the one that emits an unknown token (WUnk) gets nothing right, a back-off dictionary (WDict) recovers some words, and the subword systems (BPE in orange, character bigrams in red and blue) do best.
<span class="nb-credit">Source: Sennrich, Haddow &amp; Birch (2016), <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

The same idea reaches beyond text: a [[Vision Transformer]] tokenizes an image into fixed-size patches, which play the role of subwords.

## Byte-pair encoding: learning the merges
**Training BPE** (Sennrich et al., 2016):

1. Split the training text into words (pre-tokenization) and each word into base symbols. Count word frequencies.
2. Count every adjacent pair of symbols, weighted by word frequency.
3. Merge the most frequent pair into one new symbol everywhere, and record the merge rule.
4. Repeat until the vocabulary has the desired size: $$V = (\text{number of base symbols}) + (\text{number of merges})$$.

**Encoding** new text replays the learned merges *in the order they were learned*. Any string can be encoded, because in the worst case it falls back to base symbols.

## BPE on a toy corpus, by hand
The classic toy corpus from the BPE paper: "low" ×5, "lower" ×2, "newest" ×6, "widest" ×3. The base symbols are the 10 letters l, o, w, e, r, n, s, t, i, d, and the corpus is 79 symbols long.

| merge | most frequent pair | count | corpus after the merge | tokens |
|---|---|---|---|---|
| 0 | — | — | l o w · l o w e r · n e w e s t · w i d e s t | 79 |
| 1 | e + s | 9 | n e w **es** t · w i d **es** t | 70 |
| 2 | es + t | 9 | n e w **est** · w i d **est** | 61 |
| 3 | l + o | 7 | **lo** w · **lo** w e r | 54 |
| 4 | lo + w | 7 | **low** · **low** e r | 47 |
| 5 | n + e | 6 | **ne** w est | 41 |
| 6 | ne + w | 6 | **new** est | 35 |

Where does the count 9 come from? The pair (e, s) appears once in "newest" (×6) and once in "widest" (×3): $$6 + 3 = 9$$. At merge 1, (s, t) also has 9; ties are broken by a fixed rule (here: first seen). After 6 merges the vocabulary has 16 symbols and the corpus shrank from 79 to 35 tokens.

Now encode words **not in the training data** by replaying the merges in order:

- "lowest": l o w e s t → (merge 1) l o w es t → (2) l o w est → (3) lo w est → (4) **low est**: 2 tokens (Figure 2).
- "newer": n e w e r → (5) ne w e r → (6) **new e r**: 3 tokens.

On this corpus the merges happen to find a stem, "low", and a suffix, "est". But BPE knows nothing about morphology; it only follows frequency. Trained on real English text, one BPE tokenizer cut "tricycles" into "t", "ric", "y", "cles" (Bostrom and Durrett, 2020). The appeal of subwords is simpler: frequent pieces are shared between words, so even a word never seen before gets a short encoding.

<figure class="nb-fig">
<svg viewBox="0 0 480 220" width="480" role="img" aria-label="Merge tree for the unseen word lowest: e+s, then es+t, then l+o, then lo+w, giving the two tokens low and est">
<line class="ax" x1="280" y1="174" x2="310.0" y2="158"/>
<line class="ax" x1="340" y1="174" x2="310.0" y2="158"/>
<line class="ax" x1="310.0" y1="134" x2="355.0" y2="118"/>
<line class="ax" x1="400" y1="174" x2="355.0" y2="118"/>
<line class="ax" x1="60" y1="174" x2="90.0" y2="158"/>
<line class="ax" x1="120" y1="174" x2="90.0" y2="158"/>
<line class="ax" x1="90.0" y1="134" x2="135.0" y2="118"/>
<line class="ax" x1="180" y1="174" x2="135.0" y2="118"/>
<rect class="fb" x="38.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="38.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="60" y="190">l</text>
<rect class="fb" x="98.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="98.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="120" y="190">o</text>
<rect class="fb" x="158.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="158.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="180" y="190">w</text>
<rect class="fb" x="258.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="258.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="280" y="190">e</text>
<rect class="fb" x="318.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="318.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="340" y="190">s</text>
<rect class="fb" x="378.0" y="174" width="44" height="24" rx="4"/><rect class="cm" x="378.0" y="174" width="44" height="24" rx="4"/><text class="t tc" x="400" y="190">t</text>
<rect class="fb" x="286.0" y="134" width="48" height="24" rx="4"/><rect class="c1" x="286.0" y="134" width="48" height="24" rx="4"/><text class="t tc" x="310.0" y="150">es</text>
<text class="ts" x="280.0" y="148" text-anchor="end">merge 1</text>
<rect class="fb" x="331.0" y="94" width="48" height="24" rx="4"/><rect class="c3" x="331.0" y="94" width="48" height="24" rx="4"/><text class="t tc" x="355.0" y="110">est</text>
<text class="ts" x="325.0" y="108" text-anchor="end">merge 2</text>
<rect class="fb" x="66.0" y="134" width="48" height="24" rx="4"/><rect class="c1" x="66.0" y="134" width="48" height="24" rx="4"/><text class="t tc" x="90.0" y="150">lo</text>
<text class="ts" x="60.0" y="148" text-anchor="end">merge 3</text>
<rect class="fb" x="111.0" y="94" width="48" height="24" rx="4"/><rect class="c3" x="111.0" y="94" width="48" height="24" rx="4"/><text class="t tc" x="135.0" y="110">low</text>
<text class="ts" x="105.0" y="108" text-anchor="end">merge 4</text>
<text class="ts" x="20" y="214">characters (base vocabulary)</text>
<text class="tb" x="20" y="30">"lowest" → [low] [est]</text>
<text class="ts" x="20" y="48">never seen in training, still encoded in 2 tokens</text>
</svg><figcaption>Figure 2. Encoding the unseen word "lowest" by replaying the learned merges in order. Rare words decompose into frequent pieces; no word is ever "unknown".</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="tokenizer" data-config='{"text":"low lower lowest newer wider low lower lowest newest widest low low newest newest","merges":8}'></div>
<figcaption>Try it: BPE trained on the text in the box. Slide the number of merges up and watch frequent pieces such as "low" and "est" become single tokens while the token count drops. Edit the text to train on your own.</figcaption>
</figure>

### Two relatives: WordPiece and Unigram
BPE is the most common subword method, but not the only one.

**WordPiece** (BERT) also merges pairs, but scores a pair by its count divided by the counts of its two parts. On the toy corpus, (e, s) scores $$9 / (17 \cdot 9) \approx 0.06$$, because e is common everywhere, while (i, d) scores $$3 / (3 \cdot 3) \approx 0.33$$: rarer, but its parts never appear apart. WordPiece asks "do these belong together?" where BPE asks "is this frequent?". To encode a word it takes the longest vocabulary piece that fits, then continues from there.

**Unigram** (T5, through the SentencePiece library) works in the opposite direction. It starts with far too many candidate pieces, gives each a probability, and repeatedly deletes the ones whose loss hurts the likelihood of the corpus least. To encode, it picks the most probable way to split the word, so it weighs whole splits instead of replaying greedy merges. In one comparison that trained otherwise identical models, Unigram matched or beat BPE and its pieces followed word structure more closely (Bostrom and Durrett, 2020).

## Bytes, not characters
Unicode has more than 170,000 characters, too many for a base vocabulary. Byte-level BPE (GPT-2 onwards) runs BPE on the UTF-8 bytes of the text, so the base vocabulary is exactly 256 symbols and nothing is ever out of vocabulary. ASCII letters are one byte each; "é" is 2 bytes, "ệ" and "猫" are 3, an emoji such as 🙂 is 4. GPT-2's vocabulary is $$256 + 50{,}000 \text{ merges} + 1$$ special end-of-text token $$= 50{,}257$$. Other tokenizers (SentencePiece, used by Llama 2) work on characters and fall back to bytes only for rare ones.

## Pre-tokenization rules
GPT-style tokenizers first split text with a regular expression (letters, digits, punctuation, spaces) so merges never cross those boundaries, and they keep the leading space as part of the word: " cat" and "cat" are different tokens. Some tokenizers split numbers into single digits (Llama 2) or into chunks of at most three digits (GPT-4's tokenizer).

Pre-tokenization is one stage of a longer pipeline (Figure 3): normalization (for example lower-casing or Unicode clean-up), pre-tokenization into words, the subword model itself, and a post-processor that adds special tokens.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-pipeline.svg" alt="Flow diagram. Left column: 'Hello how are U tday?' becomes 'hello how are u tday?' after normalization, then the list [hello, how, are, u, tday, ?] after pre-tokenization, then [hello, how, are, u, td, ##ay, ?] after the model, then [CLS, hello, how, are, u, td, ##ay, ?, SEP] after the postprocessor. Right column labels the four stages: Normalization, Pre-tokenization, Model, Postprocessor." width="440" loading="lazy">
<figcaption>Figure 3. The stages a tokenizer applies to raw text, shown for a BERT-style WordPiece tokenizer. Normalization lower-cases the text; pre-tokenization splits it into words and punctuation, so no merge can cross those boundaries; the subword model breaks the unknown word "tday" into "td" and "##ay" (## marks a word continuation in WordPiece; byte-level BPE marks word starts with the leading space instead); the post-processor adds the special tokens the model expects.
<span class="nb-credit">Source: Hugging Face, <a href="https://huggingface.co/learn/llm-course/chapter6/4">LLM Course, chapter 6: Normalization and pre-tokenization</a>. Apache-2.0.</span></figcaption>
</figure>

Because ids are defined by all of these choices, the tokenizer used at inference must match the training one exactly, including special tokens and normalization; otherwise every id means something else.

## Choosing the vocabulary size
The number of merges sets $$V$$, and $$V$$ is a genuine trade-off between sequence length and table size.

**A bigger vocabulary gives shorter sequences.** Every merge turns a frequent pair into one token, so more merges mean fewer tokens for the same text (the toy corpus above went from 79 to 35 tokens in 6 merges). Shorter sequences make [[Attention]] cheaper (its cost grows with the square of the length), fit more text into a context window, need fewer generation steps per answer, and let a training run of $$D$$ tokens cover more text. The returns diminish, though: each later merge glues a rarer pair, so it saves fewer tokens than the one before.

**A bigger vocabulary costs parameters and compute.** $$V$$ sets the width of the [[Embeddings]] table and of the output layer before the [[Softmax]]: $$V d$$ parameters each, and about $$2 V d$$ FLOPs per token for the output logits. Llama 3 8B, with $$V = 128{,}256$$ and $$d = 4096$$, spends $$2 \times 128{,}256 \times 4096 \approx 1.05$$ billion of its roughly 8 billion parameters (about 13%) on its separate input and output tables. The extra tokens are also rarer strings, so their rows receive few gradient updates; glitch tokens (below) are the extreme case.

**A smaller vocabulary** has the opposite profile: small tables, but long sequences and more steps per word.

In practice the choice has drifted upward: GPT-2 used 50,257 tokens, Llama 2 32,000, GPT-4's tokenizer about 100,000, Llama 3 128,256, and several later open models more than 200,000. Two reasons: the table cost $$V d$$ shrinks relative to the rest of a large model (about $$12 L d^2$$ for $$L$$ layers, see [[Transformer]]), and a larger vocabulary encodes code and non-English text in fewer tokens.

## What a token costs
For English text with a modern ~100k-token vocabulary, a common rule of thumb is about 4 characters or ¾ of a word per token, i.e. roughly 1.3 tokens per word. Code, rare words and many non-English languages need more tokens per word, so the same content costs more and fits less into a context window.

So never assume one token is one word when you estimate cost or context length; measure with the actual tokenizer. Everything downstream is counted in tokens: [[Pretraining and Scaling Laws]] measure data in tokens, so "20 tokens per parameter" depends on the tokenizer, and [[Decoding and Sampling]] picks one token at a time, so a sampled "word" may take several steps. For the same reason, per-token losses and perplexities of models with different tokenizers cannot be compared directly; compare bits per byte instead (see [[Language Models]]).

## Why tokenization explains odd LLM behaviour
- **Spelling and counting letters.** The model sees " strawberry" as one or a few opaque ids, not ten letters. Counting the r's requires knowing the spelling of each token, which the model only learns indirectly.
- **Arithmetic.** If "1234" is one token and "1235" is split as "12" + "35", digits do not line up by place value, and carrying is hard to learn. Splitting numbers into single digits (or fixed chunks) helps. The effect is large: GPT-3.5 cuts a long number into three-digit chunks from the left, so 8302080 becomes 830|208|0. Writing it as 8,302,080 forces the cuts to line up from the right, and accuracy on adding 7–9 digit numbers rose from 75.6% to 97.8% (Singh and Strouse, 2024).
- **Whitespace and case.** " Hello", "Hello" and "HELLO" can be unrelated ids; a trailing space in a prompt changes which tokens are likely next.
- **Unequal cost across languages.** A language that needs more tokens per word pays more per request, gets less text into the context, and sees fewer words per training token. For the same text, the tokenizer of ChatGPT and GPT-4 (2023) needed about 1.6 times as many tokens in Italian as in English, 3 times in Arabic, and 15 times in Shan, a language of Myanmar (Petrov et al., 2023).
- **Glitch tokens.** A string that was frequent in the tokenizer's training data but rare in the model's training data gets its own id whose embedding is barely trained, and the model behaves erratically on it. The famous example is " SolidGoldMagikarp". A scan of many open models found such under-trained tokens in every one, typically 0.1–1% of the vocabulary (Land and Bartolo, 2024).

Several tricks work around these effects: splitting numbers into single digits, and writing out intermediate digits in [[Reasoning and Chain-of-Thought|chain-of-thought]] reasoning, which sidesteps awkward number tokens.

**Can we drop the tokenizer?** Feeding raw bytes removes most of these effects, but English text then becomes about four times as long, and [[Attention]] pays for the length. Byte-level models therefore group bytes inside the network. The Byte Latent Transformer runs its large Transformer over patches of bytes and starts a new patch where the next byte is hard to predict; in tests with up to 8 billion parameters it matched token-based models (Pagnoni et al., 2024). H-Net goes one step further and learns where to cut together with the rest of the network; at equal compute and data it beat a Transformer on BPE tokens (Hwang et al., 2025). Subword tokenizers remain the default.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Train BPE on the corpus "hug" ×5, "pug" ×2, "hugs" ×3. What are the first two merges, and how many tokens is the corpus after them?</summary>

The pair (u, g) occurs in every word, $$5 + 2 + 3 = 10$$ times, so merge 1 is u + g. Then (h, ug) occurs $$5 + 3 = 8$$ times, against 3 for (ug, s) and 2 for (p, ug), so merge 2 is h + ug. The corpus goes from $$15 + 6 + 12 = 33$$ tokens to $$33 - 10 - 8 = 15$$: "hug" ×5, "p ug" ×2, "hug s" ×3.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a byte-level BPE tokenizer encode any string, even one with characters it never saw in training?</summary>

Its base vocabulary is the 256 possible byte values, and every string is a sequence of UTF-8 bytes. Merges only glue symbols together, so in the worst case a string is encoded as its raw bytes, and nothing is ever out of vocabulary (see [Bytes, not characters](#bytes-not-characters)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">To budget an API bill, a colleague assumes that a 10,000-word document is 10,000 tokens. What is wrong with that?</summary>

A token is not a word. For English with a modern vocabulary the rule of thumb is about 1.3 tokens per word, so around 13,000 tokens, and code, rare words and many non-English languages need more. Measure with the model's actual tokenizer (see [What a token costs](#what-a-token-costs)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A strong LLM miscounts the letter r in "strawberry". Why is this hard for it, even though it writes the word correctly?</summary>

The model never sees the letters: " strawberry" reaches it as one or a few token ids. To count letters it must know the spelling of each token, which it only learns indirectly. Asking it to spell the word out first, one letter per step, puts the letters into the context where it can count them.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model with $$d = 4096$$ and separate input and output tables grows its vocabulary from 50,000 to 100,000 tokens. How many parameters does that add, and what does it buy?</summary>

Each table grows by $$50{,}000 \times 4096 \approx 205$$ million parameters, so about 410 million in all. In return the same text takes fewer tokens: cheaper attention, more text per context window and fewer generation steps, with diminishing returns because the extra merges glue rarer pairs (see [Choosing the vocabulary size](#choosing-the-vocabulary-size)).

</details>

## Learn more
- [Andrej Karpathy, Let's build the GPT Tokenizer](https://karpathy.ai/zero-to-hero.html) (in Neural Networks: Zero to Hero): byte-level BPE from scratch, the GPT-2/GPT-4 regex, and a long list of tokenization-caused failures.
- [Sennrich, Haddow, Birch, Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909): the BPE paper; the toy corpus above comes from it.
- [Hugging Face LLM Course, chapter 6](https://huggingface.co/learn/llm-course/chapter6/1): BPE, WordPiece and Unigram, with code.
- [Pagnoni et al., Byte Latent Transformer: Patches Scale Better Than Tokens](https://arxiv.org/abs/2412.09871): a language model that reads raw bytes, compared with token-based ones at equal compute.
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): assignment 1 has you implement and train a byte-level BPE tokenizer.
