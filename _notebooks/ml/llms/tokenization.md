---
title: Tokenization
updated: 2027-01-02
order: 2
tags: [llms, nlp]
aliases: [BPE, Byte-Pair Encoding, Tokenizer]
---
> **Why it matters.** A [[Language Model]] does not read letters or words; it reads tokens, which are pieces of text, each replaced by its number (its **id**) in a fixed list called the vocabulary. The tokenizer is the program that cuts text into tokens. It decides the vocabulary size $$V$$, and so how many rows the [[Embeddings]] table has and how many probabilities the final [[Softmax]] must compute. It decides how many tokens a document becomes. It also explains several odd mistakes of language models, such as wrong sums and wrong letter counts.

**Builds on:** [[Language Models]] · [[Embeddings]] · [[Softmax]] · [[Attention]]<br>**Leads to:** [[Pretraining and Scaling Laws]] · [[Decoding and Sampling]] · [[Reasoning and Chain-of-Thought]] · [[Vision Transformer]]
{: .nb-path}

## Characters, words or subwords?
There are two bad extremes. **Characters** give a tiny vocabulary and never meet an unknown symbol, but sequences become very long: "language" is 8 tokens instead of 1. The cost of [[Attention]] grows with the square of the length, so 8 times as many tokens cost 64 times as much. **Whole words** give short sequences, but the vocabulary would need an entry for every name, typo, number and word form ("walk", "walks", "walked"). Any word that is not in it is replaced by one special "unknown" token, and the model can no longer tell which word it was.

**Subword** tokenization sits in between: frequent words get a single token ("the", " language"), rare words are spelled out from frequent pieces ("token" + "ization"). Byte-pair encoding (BPE) finds those pieces with one simple rule: start from single characters, and again and again glue together the two neighbouring pieces that occur next to each other most often. The rule is called **greedy**, because it takes the best pair at each step and never looks ahead.

Figure 1 shows the difference on translation from English to German. The height of a curve is the **unigram F1**, a score from 0 to 1 that says how well single words are translated: it is high when the words of the system's translation also appear in a human translation, and the other way round. The words are sorted by how frequent they were in the training data. All systems handle frequent words equally well. They differ on rare words, because a word-level model has no entry for them, while a subword model can still build them from pieces.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-rare-word-f1.png" alt="Line plot of unigram F1, 0 to 1, against training-set frequency rank of the word on a log axis from 1 to about 2 million, for five English to German translation systems. All curves coincide, falling from 0.83 to about 0.45, up to rank 50,000 (first grey line). Past rank 500,000 (second grey line) the word-level system with an unknown token (WUnk, dotted black) drops to 0, the word-level system with a back-off dictionary (WDict, solid black) falls to about 0.17, and the BPE (orange) and character-bigram (red, blue dashed) systems stay near 0.3." width="460" loading="lazy">
<figcaption>Figure 1. Translation quality per word (unigram F1, English→German) against how frequent the word was in the training data, from the most common (rank 1) to words seen once or never. Up to rank 50,000 all systems are the same. Beyond the 500,000-word vocabulary of the word-level systems, the one that writes an unknown token (WUnk) scores 0. The one that looks such words up in a bilingual dictionary (WDict) scores about 0.17. The subword systems score about 0.3: BPE in orange, and systems that cut rare words into pairs of characters (character bigrams) in red and blue.
<span class="nb-credit">Source: Sennrich, Haddow &amp; Birch (2016), <a href="https://arxiv.org/abs/1508.07909">Neural Machine Translation of Rare Words with Subword Units</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

The same idea reaches beyond text: a [[Vision Transformer]] tokenizes an image into fixed-size patches, which play the role of subwords.

## Byte-pair encoding
**Training BPE** (Sennrich et al., 2016):

1. Split the training text into words (this step is called pre-tokenization) and count how often each word occurs. Then split each word into its base symbols, for example its letters.
2. Count every pair of neighbouring symbols. A pair inside a word that occurs 6 times counts 6 times.
3. Merge the most frequent pair into one new symbol everywhere, and record the merge rule.
4. Repeat until the vocabulary has the desired size: $$V = (\text{number of base symbols}) + (\text{number of merges})$$.

**Encoding** means cutting new text into tokens. Split it into base symbols, then apply the learned merges *in the order they were learned*, wherever they fit. If no merge fits, the text simply stays in base symbols, so any text made of known base symbols can be encoded.

## BPE on a toy corpus, by hand
The classic toy corpus from the BPE paper: "low" ×5, "lower" ×2, "newest" ×6, "widest" ×3. A corpus is a collection of texts, and ×5 means that the word occurs 5 times. The base symbols are the 10 letters l, o, w, e, r, n, s, t, i, d. Counting letters, the corpus is $$5 \cdot 3 + 2 \cdot 5 + 6 \cdot 6 + 3 \cdot 6 = 79$$ symbols long. In the table, a dot separates the words, and only the words that a merge changes are shown.

| merge | most frequent pair | count | corpus after the merge | tokens |
|---|---|---|---|---|
| 0 | — | — | l o w · l o w e r · n e w e s t · w i d e s t | 79 |
| 1 | e + s | 9 | n e w **es** t · w i d **es** t | 70 |
| 2 | es + t | 9 | n e w **est** · w i d **est** | 61 |
| 3 | l + o | 7 | **lo** w · **lo** w e r | 54 |
| 4 | lo + w | 7 | **low** · **low** e r | 47 |
| 5 | n + e | 6 | **ne** w est | 41 |
| 6 | ne + w | 6 | **new** est | 35 |

Where does the count 9 come from? The pair (e, s) appears once in "newest" (×6) and once in "widest" (×3): $$6 + 3 = 9$$. Each of these 9 places has one token less after the merge, so $$79 - 9 = 70$$ tokens remain. At merge 1, (s, t) also has 9; when two pairs are equally frequent, a fixed rule decides (here: the pair seen first). After 6 merges the vocabulary has $$10 + 6 = 16$$ symbols and the corpus has shrunk from 79 to 35 tokens.

Now encode words **not in the training data** by replaying the merges in order:

- "lowest": l o w e s t → (merge 1) l o w es t → (2) l o w est → (3) lo w est → (4) **low est**: 2 tokens.
- "newer": n e w e r → (5) ne w e r → (6) **new e r**: 3 tokens.

On this corpus the merges happen to find a stem, "low", and a suffix, "est". But BPE knows nothing about how words are built (their morphology); it only counts. Trained on real English text, one BPE tokenizer cut "tricycles" into "t", "ric", "y", "cles" (Bostrom and Durrett, 2020). Subwords are useful for a simpler reason: words share frequent pieces. That is why "lowest", which was not in the corpus, needs only 2 tokens instead of 6 letters.

<figure class="nb-fig">
<div class="nb-widget" data-widget="tokenizer" data-config='{"text":"low lower lowest newer wider low lower lowest newest widest low low newest newest","merges":8}'></div>
<figcaption>Try it: BPE trained on the text in the box. Slide the number of merges up and watch frequent pieces such as "low" and "est" become single tokens while the token count drops. Edit the text to train on your own.</figcaption>
</figure>

### WordPiece and Unigram
BPE is the most common subword method, but not the only one.

**WordPiece**, the method of Google's language model BERT, also merges pairs, but it does not simply take the most frequent one. A pair can be frequent only because its parts are common everywhere. So WordPiece divides the count of the pair by the counts of its two parts. On the toy corpus, e occurs once in each "lower" (×2), twice in each "newest" (×6) and once in each "widest" (×3), together $$2 + 12 + 3 = 17$$ times:

| pair | count of the pair | counts of the two parts | score |
|---|---|---|---|
| e + s | 9 | e: 17, s: 9 | $$9 / (17 \cdot 9) \approx 0.06$$ |
| i + d | 3 | i: 3, d: 3 | $$3 / (3 \cdot 3) \approx 0.33$$ |

BPE merges e + s first, because it occurs more often. WordPiece prefers i + d: this pair is rarer, but here i and d never appear apart, while e also appears in many other places. To encode a word, WordPiece takes the longest vocabulary piece that matches the beginning of the word, cuts it off, and does the same with the rest.

**Unigram**, used for example by Google's model T5 through the SentencePiece library, works in the opposite direction. It starts with many more candidate pieces than it needs and gives each one a probability. The probability of a split is the product of the probabilities of its pieces. Then it repeatedly deletes the pieces that can be removed with the smallest drop in the probability of the whole corpus, until the vocabulary has the desired size. To encode a word, it compares the possible splits and takes the most probable one, instead of replaying merges step by step. In one comparison that trained otherwise identical models, Unigram matched or beat BPE and its pieces followed word structure more closely (Bostrom and Durrett, 2020).

## Working with bytes
Unicode, the standard list of the characters of all writing systems, has more than 170,000 characters, too many for a base vocabulary. Computers store each character as one or more bytes, usually in the format UTF-8. A byte is 8 bits, so it has only $$2^8 = 256$$ possible values. Byte-level BPE (used by OpenAI's GPT-2 and later GPT models) runs BPE on these bytes instead of on characters. Its base vocabulary has exactly 256 symbols, and every text can be written with them. An English letter is one byte; "é" is 2 bytes, "ệ" and "猫" are 3, an emoji such as 🙂 is 4. GPT-2's vocabulary is $$256 + 50{,}000 \text{ merges} + 1$$ special end-of-text token $$= 50{,}257$$. Other tokenizers (SentencePiece, used by Meta's open model Llama 2) work on characters and use bytes only for characters that are not in their vocabulary.

## Pre-tokenization rules
GPT-style tokenizers first split text with a regular expression, a text pattern that here separates letters, digits, punctuation and spaces, so merges never cross those boundaries, and they keep the leading space as part of the word: " cat" and "cat" are different tokens. Some tokenizers split numbers into single digits (Llama 2) or into chunks of at most three digits (GPT-4's tokenizer).

Pre-tokenization is one stage of a longer pipeline (Figure 2): normalization (for example lower-casing or Unicode clean-up), pre-tokenization into words, the subword model itself, and a post-processor that adds special tokens.

<figure class="nb-fig">
<img src="/assets/img/notebook/tokenization-pipeline.svg" alt="Flow diagram. Left column: 'Hello how are U tday?' becomes 'hello how are u tday?' after normalization, then the list [hello, how, are, u, tday, ?] after pre-tokenization, then [hello, how, are, u, td, ##ay, ?] after the model, then [CLS, hello, how, are, u, td, ##ay, ?, SEP] after the postprocessor. Right column labels the four stages: Normalization, Pre-tokenization, Model, Postprocessor." width="440" loading="lazy">
<figcaption>Figure 2. The stages a tokenizer applies to raw text, shown for a BERT-style WordPiece tokenizer. Normalization lower-cases the text; pre-tokenization splits it into words and punctuation, so no merge can cross those boundaries; the subword model breaks the unknown word "tday" into "td" and "##ay" (## marks a word continuation in WordPiece; byte-level BPE marks word starts with the leading space instead); the post-processor adds the special tokens the model expects.
<span class="nb-credit">Source: Hugging Face, <a href="https://huggingface.co/learn/llm-course/chapter6/4">LLM Course, chapter 6: Normalization and pre-tokenization</a>. Apache-2.0.</span></figcaption>
</figure>

All of these choices together decide which id stands for which piece of text. So a trained model must always be used with the same tokenizer it was trained with, including the same special tokens and normalization. With another tokenizer, id 500 could stand for a different piece of text than the one the model learned for it.

## Choosing the vocabulary size
The number of merges sets $$V$$, and a larger $$V$$ makes sequences shorter but the model's tables bigger.

**A bigger vocabulary gives shorter sequences.** Every merge turns a frequent pair into one token, so more merges mean fewer tokens for the same text (the toy corpus above went from 79 to 35 tokens in 6 merges). Shorter sequences make [[Attention]] cheaper (its cost grows with the square of the length), fit more text into the context window (the largest number of tokens the model can read at once), need fewer generation steps per answer, and let a training run with a fixed number of tokens cover more text. The gain gets smaller with every merge, because each later merge glues a pair that is no more frequent than the one before. In the toy corpus, merge 1 saved 9 tokens and merge 6 only 6.

**A bigger vocabulary costs parameters and compute.** The [[Embeddings]] table and the output layer before the [[Softmax]] each have one row of $$d$$ numbers per vocabulary entry, where $$d$$ is the length of the model's vectors. That is $$V d$$ parameters each. Computing one output score takes $$d$$ multiplications and about $$d$$ additions, so all $$V$$ scores take about $$2 V d$$ arithmetic operations (FLOPs) per token. Meta's Llama 3 8B, a model with about 8 billion parameters, has $$V = 128{,}256$$ and $$d = 4096$$. It spends $$2 \times 128{,}256 \times 4096 \approx 1.05$$ billion of these parameters (about 13%) on its separate input and output tables. The extra tokens of a bigger vocabulary are also rarer pieces of text. The model meets them less often in training, so it has fewer chances to learn good vectors for them; glitch tokens (below) are the extreme case.

Recent models mostly use larger vocabularies than earlier ones: GPT-2 (2019) used 50,257 tokens, Llama 2 (2023) 32,000, GPT-4's tokenizer (2023) about 100,000, Llama 3 (2024) 128,256, and several later open models more than 200,000. There are two reasons. First, the rest of a Transformer with $$L$$ layers has about $$12 L d^2$$ parameters (see [[Transformer]]). This grows with $$d^2$$ and the tables only with $$d$$, so in a larger model the tables are a smaller share. Second, a larger vocabulary has room for pieces of program code and of other languages than English, so such text needs fewer tokens.

## What a token costs
For English text with a modern ~100k-token vocabulary, a common rule of thumb is about 4 characters or ¾ of a word per token, so a word takes about $$1 / 0.75 \approx 1.3$$ tokens. Code, rare words and many non-English languages need more tokens per word. Since the computation grows with the number of tokens, and paid services charge per token, the same content then costs more. It also takes up more of the context window.

So never assume one token is one word when you estimate cost or context length; measure with the actual tokenizer. Later notes also count in tokens. [[Pretraining and Scaling Laws]] gives a rule of about 20 training tokens per model parameter, and how much text that is depends on the tokenizer. [[Decoding and Sampling]] picks one token at a time, so writing one word may take several steps. For the same reason, per-token losses and perplexities of models with different tokenizers cannot be compared directly; compare bits per byte instead (see [[Language Models]]).

## Why tokenization explains odd LLM behaviour
- **Spelling and counting letters.** The model sees " strawberry" as one or a few ids, not as ten letters, and an id says nothing about the letters inside. To count the r's, the model must know how each token is spelled. It can learn this only from texts that happen to spell words out.
- **Arithmetic.** If "1234" is one token and "1235" is split as "12" + "35", digits do not line up by place value, and carrying is hard to learn. Splitting numbers into single digits, or into chunks counted from the right, keeps the places aligned. The size of the effect was measured on OpenAI's GPT-3.5. It cuts a long number into three-digit chunks from the left, so 8302080 becomes 830|208|0, and the last chunk holds one, two or three digits depending on the length of the number. Writing it as 8,302,080 forces the cuts to start from the right, so the last chunk always holds the ones, tens and hundreds. With this change, accuracy on adding 7–9 digit numbers rose from 75.6% to 97.8% (Singh and Strouse, 2024).
- **Whitespace and case.** " Hello", "Hello" and "HELLO" can be three ids that have nothing in common, and the model must learn from data that they mean the same. A space at the end of a prompt also matters. The usual next token, such as " cat", already begins with a space, so after a typed space it no longer fits.
- **Unequal cost across languages.** A language that needs more tokens per word pays more per request, gets less text into the context, and sees fewer words per training token. For the same text, the tokenizer of ChatGPT and GPT-4 (2023) needed about 1.6 times as many tokens in Italian as in English, 3 times in Arabic, and 15 times in Shan, a language of Myanmar (Petrov et al., 2023).
- **Glitch tokens.** A string that was frequent in the tokenizer's training data but rare in the model's training data gets its own id, but the model hardly ever meets that id, so its embedding stays close to its random starting values. When such a token appears in a prompt, the output is unpredictable. The famous example is " SolidGoldMagikarp". A scan of many open models found such under-trained tokens in every one, typically 0.1–1% of the vocabulary (Land and Bartolo, 2024).

**Can we drop the tokenizer?** Feeding raw bytes removes most of these effects, but English text then becomes about four times as long (one token covers about 4 letters, and each letter is a byte), and [[Attention]] over 4 times the length costs about 16 times as much. Byte-level models therefore group bytes inside the network. The Byte Latent Transformer runs its large Transformer over patches of bytes and starts a new patch where the next byte is hard to predict; in tests with up to 8 billion parameters it matched token-based models (Pagnoni et al., 2024). H-Net goes one step further and learns where to cut together with the rest of the network; at equal compute and data it beat a Transformer on BPE tokens (Hwang et al., 2025). Subword tokenizers remain the default.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Train BPE on the corpus "hug" ×5, "pug" ×2, "hugs" ×3. What are the first two merges, and how many tokens is the corpus after them?</summary>

The pair (u, g) occurs in every word, $$5 + 2 + 3 = 10$$ times, so merge 1 is u + g. Then (h, ug) occurs $$5 + 3 = 8$$ times, against 3 for (ug, s) and 2 for (p, ug), so merge 2 is h + ug. The corpus starts with $$5 \cdot 3 + 2 \cdot 3 + 3 \cdot 4 = 33$$ letters. The two merges remove 10 and 8 tokens, which leaves $$33 - 10 - 8 = 15$$: "hug" ×5, "p ug" ×2, "hug s" ×3.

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
