---
title: Tokenization
status: leaf
updated: 2026-12-05
order: 2
tags: [llms, nlp]
aliases: [BPE, Byte-Pair Encoding, Tokenizer]
---
> **Why it matters.** A [[Language Model]] does not read letters or words; it reads integer token ids from a fixed vocabulary. The tokenizer decides how text becomes those ids, and with it the vocabulary size $$V$$ (the width of the final [[Softmax]] and of the [[Embeddings]] table), how many tokens a document costs, and a surprising number of odd model behaviours, from bad arithmetic to failing to count the letters in a word.

**Builds on:** [[Language Models]] · [[Embeddings]] · [[Softmax]] · [[Attention]]<br>**Leads to:** [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Reasoning and Chain-of-Thought]] · [[Vision Transformer]]
{: .nb-path}

## Intuition
There are two bad extremes. **Characters** give a tiny vocabulary and never meet an unknown symbol, but sequences become very long, and [[Attention]] cost grows with the square of the length. **Whole words** give short sequences, but the vocabulary explodes (every name, typo, number and inflection), and any word not in it becomes a useless "unknown" token.

**Subword** tokenization sits in between: frequent words get a single token ("the", " language"), rare words are spelled out from frequent pieces ("token" + "ization"). Byte-pair encoding (BPE) finds those pieces with a greedy rule: start from single symbols and keep gluing together the pair that occurs most often.

## The idea
**Training BPE** (Sennrich et al., 2016):

1. Split the training text into words (pre-tokenization) and each word into base symbols. Count word frequencies.
2. Count every adjacent pair of symbols, weighted by word frequency.
3. Merge the most frequent pair into one new symbol everywhere, and record the merge rule.
4. Repeat until the vocabulary has the desired size: $$V = (\text{number of base symbols}) + (\text{number of merges})$$.

**Encoding** new text replays the learned merges *in the order they were learned*. Any string can be encoded, because in the worst case it falls back to base symbols.

**Bytes, not characters.** Unicode has about 150,000 characters, too many for a base vocabulary. Byte-level BPE (GPT-2 onwards) runs BPE on the UTF-8 bytes of the text, so the base vocabulary is exactly 256 symbols and nothing is ever out of vocabulary. ASCII letters are one byte each; "é" is 2 bytes, "ệ" and "猫" are 3, an emoji such as 🙂 is 4. GPT-2's vocabulary is $$256 + 50{,}000 \text{ merges} + 1$$ special end-of-text token $$= 50{,}257$$. Other tokenizers (SentencePiece, used by Llama 2) work on characters and fall back to bytes only for rare ones.

**Pre-tokenization rules matter.** GPT-style tokenizers first split text with a regular expression (letters, digits, punctuation, spaces) so merges never cross those boundaries, and they keep the leading space as part of the word: " cat" and "cat" are different tokens. Some tokenizers split numbers into single digits (Llama 2) or into chunks of at most three digits (GPT-4's tokenizer).

**Tokens per word.** For English text with a modern ~100k-token vocabulary, a common rule of thumb is about 4 characters or ¾ of a word per token, i.e. roughly 1.3 tokens per word. Code, rare words and many non-English languages need more tokens per word, so the same content costs more and fits less into a context window.

## Worked example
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

- "lowest": l o w e s t → (merge 1) l o w es t → (2) l o w est → (3) lo w est → (4) **low est**: 2 tokens (Figure 1).
- "newer": n e w e r → (5) ne w e r → (6) **new e r**: 3 tokens.

The merges discovered morphology on their own: a stem "low", a suffix "est". That is the whole appeal of subwords.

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
</svg><figcaption>Figure 1. Encoding the unseen word "lowest" by replaying the learned merges in order. Rare words decompose into frequent pieces; no word is ever "unknown".</figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="tokenizer" data-config='{"text":"low lower lowest newer wider low lower lowest newest widest low low newest newest","merges":8}'></div>
<figcaption>Try it: BPE trained on the text in the box. Slide the number of merges up and watch frequent pieces such as "low" and "est" become single tokens while the token count drops. Edit the text to train on your own.</figcaption>
</figure>

## Why tokenization explains odd LLM behaviour
- **Spelling and counting letters.** The model sees " strawberry" as one or a few opaque ids, not ten letters. Counting the r's requires knowing the spelling of each token, which the model only learns indirectly.
- **Arithmetic.** If "1234" is one token and "1235" is split as "12" + "35", digits do not line up by place value, and carrying is hard to learn. Splitting numbers into single digits (or fixed chunks) helps.
- **Whitespace and case.** " Hello", "Hello" and "HELLO" can be unrelated ids; a trailing space in a prompt changes which tokens are likely next.
- **Unequal cost across languages.** A language that needs more tokens per word pays more per request, gets less text into the context, and sees fewer words per training token.
- **Glitch tokens.** A string that was frequent in the tokenizer's training data but rare in the model's training data gets its own id whose embedding is barely trained, and the model behaves erratically on it.

## Where it shows up
- [[Language Models]]: $$V$$ sets the size of the output softmax and the embedding table; loss per token depends on what a token is.
- [[Pretraining and Scaling Laws]] count data in tokens, so "20 tokens per parameter" depends on the tokenizer.
- [[Decoding and Sampling]] operates over tokens, so a sampled "word" may be several sampling steps.
- [[Vision Transformer]]s tokenize images too: fixed-size patches play the role of subwords.
- [[Reasoning and Chain-of-Thought]]: writing out intermediate digits works partly because it sidesteps awkward number tokens.

## Pitfalls
- **Training and inference tokenizers must match exactly,** including special tokens and normalization; otherwise every id means something else.
- **Comparing per-token losses or perplexities across tokenizers** is meaningless; compare bits per byte or per character.
- **Assuming one token = one word** when estimating cost or context length; measure with the actual tokenizer.

## Learn more
- [Andrej Karpathy, Let's build the GPT Tokenizer](https://karpathy.ai/zero-to-hero.html) (in Neural Networks: Zero to Hero): byte-level BPE from scratch, the GPT-2/GPT-4 regex, and a long list of tokenization-caused failures.
- [Sennrich, Haddow, Birch, Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909): the BPE paper; the toy corpus above comes from it.
- [Hugging Face NLP course](https://huggingface.co/learn/nlp-course): the tokenizers chapter (BPE, WordPiece and Unigram, with code).
- [CS336 Language Modeling from Scratch](https://stanford-cs336.github.io/): assignment 1 has you implement and train a byte-level BPE tokenizer.
