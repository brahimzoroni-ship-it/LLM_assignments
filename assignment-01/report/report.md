---
title: "Assignment 01 — Text Preprocessing and Tokenization"
subtitle: "Large Language Models: Foundations and Engineering"
author: "[your name(s)]"
date: "2 December 2026 — Repository: github.com/brahimzoroni-ship-it/LLM_assignments (assignment-01)"
---

# 1. Introduction

A language model never sees text, only integers. This report follows the front of that pipeline, **raw text → cleaning → normalization → tokenization → token ids → embeddings**, and answers one question: *how does the choice of tokenizer change the representation of a text and the cost of processing it?* Everything is implemented from scratch in Python (standard library, NumPy, Pandas, Matplotlib): a conservative cleaning pipeline (Part A), character and word tokenizers (Part B), Byte Pair Encoding on a toy corpus and on Tiny Shakespeare (Parts C, D), a written study of WordPiece and Unigram (Part E) and a NumPy embedding layer (Part F). All numbers below come from the executed notebooks (`notebooks/`, `results/`).

# 2. Preprocessing (Part A)

**Pipeline.** `preprocess_text` applies `remove_html` → `normalize_unicode` (NFC) → `normalize_whitespace`; non-string inputs become `""`. The order matters. HTML comes first because entities must be decoded *after* the tags are parsed (otherwise `&lt;p&gt;` would turn into `<p>` and be removed as a tag) and because it creates new whitespace (block tags, `&nbsp;` → U+00A0) and possibly decomposed characters (`&#101;&#769;`). NFC comes next so that every character is canonical. Whitespace comes last, since it must clean up what the previous steps produced. `remove_html` uses `html.parser.HTMLParser` (not a regex): block tags (`p`, `div`, `br`, `li`...) add a space, inline tags (`b`, `i`, `a`) add nothing, so "This is `<b>`very`</b>`." gives "This is very."; `<script>`/`<style>` content is dropped. At corpus level `preprocess_corpus` cleans first, then drops empty documents and exact duplicates (first occurrence kept, order preserved), so that "Hello  world", "Hello world" and `<p>Hello world</p>` are recognised as duplicates.

**Why NFC and not NFKC.** NFKC rewrites characters (the `fi` ligature becomes the letters `f`, `i`; the Arabic lam-alef presentation form is split into two letters; superscripts and `™` change), which is irreversible. NFC only replaces a sequence by a canonically equivalent one (`e` + U+0301 → `é`), so the text a reader sees is unchanged.

**Conservative vs. aggressive.** The classic pipeline (lower-case, remove punctuation, remove stop words) is compared with ours on six sentences:

| original | aggressive | conservative |
|:--|:--|:--|
| The model is NOT performing well! | model performing well | unchanged |
| The model is not performing well. | model performing well | unchanged |
| Let's eat, grandma! | lets eat grandma | unchanged |
| Let's eat grandma! | lets eat grandma | unchanged |
| Apple released a new product. | apple released new product | unchanged |
| I ate an apple yesterday. | ate apple yesterday | unchanged |

The aggressive pipeline produces **2 collisions** (sentences with different meanings mapped to the same string); the conservative pipeline produces **0**. Lower-casing removes the clue that separates *NOT* from *not* and *Apple* from *apple*; punctuation removal destroys the comma that saves grandma (and would turn `3.14` into `314`); stop-word removal deletes negations (*not*, *no* are in the list) and auxiliaries. A bonus check shows an ordering bug: on NFD text the aggressive pipeline strips the combining accents and turns "L'élève à l'école" into "leleve lecole" (the `a` + combining grave becomes the stop word `a` and disappears), which is one more reason to normalize Unicode first.

**Decisions not covered by the tests.** Newlines are collapsed like any whitespace (paragraph structure is lost); zero-width characters such as U+200B are not matched by `\s` and are kept, because ZWJ/ZWNJ are meaningful in several scripts; deduplication is exact and case-sensitive (near-duplicates are not detected); the list of block tags is my own; comments and the content of `script`/`style` are dropped.

# 3. Character and word tokenizers (Part B)

**Conventions.** Both tokenizers reserve `[PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3`. Vocabularies are deterministic: characters are sorted; words are ordered by decreasing count, ties alphabetically. The provided word convention is: a word is a run of letters/digits with optional inner apostrophes (`Let's`, `L'apprentissage`), each punctuation mark is its own token, case is preserved, whitespace is discarded (so decoding cannot be perfectly lossless).

**Data.** Tiny Shakespeare, cleaned with the Part A pipeline (empty lines removed, no deduplication because repeated speaker names are real data): 32,777 lines, split 80/20 with seed 0 into 26,222 training and 6,555 test lines.

| tokenizer | vocabulary | tokens on test | tokens per line |
|:--|--:|--:|--:|
| character | 68 | 215,479 | 32.9 |
| word (`min_freq=1`) | 12,905 | 50,806 | 7.75 |

![Word tokenizer: vocabulary size and OOV rate against `min_freq`.](../results/figures/word_oov_sweep.png){width=92%}

| `min_freq` | 1 | 2 | 3 | 5 | 10 | 20 |
|:--|--:|--:|--:|--:|--:|--:|
| vocabulary size | 12,905 | 6,732 | 4,787 | 3,186 | 1,795 | 1,007 |
| OOV rate, train | 0.0 % | 3.0 % | 5.0 % | 7.6 % | 12.1 % | 17.3 % |
| OOV rate, test | 2.9 % | 4.8 % | 6.4 % | 8.7 % | 12.8 % | 17.6 % |

**Discussion.** The character tokenizer has a tiny vocabulary and no unknown words but sequences 4.2× longer than words, little information per token, and it loses characters never seen in training (`日本` → `[UNK] [UNK]`). The word tokenizer gives short, meaningful sequences but its vocabulary is huge (6,173 of the 12,901 distinct words occur only once, which is why `min_freq=2` almost halves it), unknown words become `[UNK]` and are lost at decoding ("…you are the singer: I will say" decodes without *singer*), and `decode(encode(x)) == x` holds for only 4,937 of the 6,555 test lines (75.3 %): unknown words are dropped and spacing is not preserved ("'Tis" decodes to "' Tis").

# 4. BPE from scratch (Part C)

**Algorithm.** Each distinct word becomes a tuple of its characters followed by an end-of-word marker `</w>`, weighted by its frequency (`initialize_vocabulary`). Training repeats: count adjacent symbol pairs weighted by word frequency (`get_pair_frequencies`); choose the pair with the highest frequency, **ties broken by the lexicographically smallest pair** (`min(pairs, key=lambda p: (-pairs[p], p))`); merge it everywhere, scanning each word left to right without mutating the input (`merge_pair`); stop early if no pair is left. The vocabulary is `[UNK]`, the sorted base symbols (characters and `</w>`), then one token per merge in merge order. To encode a new word, start from its characters plus `</w>` and repeatedly merge the adjacent pair with the **smallest rank** (earliest learned) until none is in the rule table. The `</w>` marker is what distinguishes `er` inside *newer* from `er</w>` at the end of *lower*.

**Toy trace** (`low`×3, `lower`×2, `newer`×2, `newest`×2). Weighted pair counts: (w,e)=6, (l,o)=5, (o,w)=5, (e,r)=4, (r,</w>)=4, (n,e)=4, (e,w)=4, (w,</w>)=3. Merge 1 is (w,e) with frequency 6; merge 2 is (l,o) with 5; after it four pairs tie at 4 — (e,we), (n,e), (r,</w>), (we,r) — and the tie rule picks (e,we) because `'e' < 'n' < 'r' < 'we'`. The first five merges are `w+e`, `l+o`, `e+we`, `n+ewe`, `r+</w>` (frequencies 6, 5, 4, 4, 4); I checked the first two by hand.

| experiment | merges learned | vocabulary (incl. `[UNK]`) | tokens / training word | tokens / unseen word |
|:--|--:|--:|--:|--:|
| BPE-10 | 10 | 20 | 1.67 | 4.0 |
| BPE-30 | 13 | 23 | 1.00 | 4.0 |
| BPE-50 | 13 | 23 | 1.00 | 4.0 |

The unseen words are `lowest, slower, newly, wider, lowers, weer`. **BPE-30 = BPE-50** because the corpus has only four distinct words: after 13 merges each is one token, no pair remains and training stops early. Unseen words are built from known pieces (`lowest → lowe + s + t + </w>`, `slower → s + lower</w>`) and fall back to near-characters when no rule applies (`newly → n e w l y </w>`). An unseen character stays a single symbol and is mapped to `[UNK]` by `tokens_to_ids`, so information is lost in the ids; byte-level BPE avoids this by starting from the 256 UTF-8 bytes. Merge order matters: rules `[(b,c),(a,b)]` give `a + bc` for `abc`, rules `[(a,b),(b,c)]` give `ab + c`. The answers to the theory questions C.5 are in notebook 03.

**Design and complexity.** Words are tuples (hashable) in a dict, pair counts in a `Counter`, ranks in a dict. One training step costs O(S), S being the total number of symbols in the word table, so training is O(M·S) for M merges (about 0.04 s per merge on Shakespeare). `encode_word` uses the rank-based strategy: O(L²) for a word of L symbols, independent of the number of merges, instead of O(M·L) for looping over all rules.

# 5. BPE on real data (Part D)

**Setup.** Same cleaned and split Tiny Shakespeare as in Part B; training on the 26,222 training lines with 100, 500 and 1000 merges; evaluation on the 6,555 held-out lines; pre-tokenization is whitespace only (punctuation stays attached to words).

| merges | vocabulary | tokens / word (test) | chars / token (test) | train time (s) |
|--:|--:|--:|--:|--:|
| 100 | 165 | 3.26 | 1.37 | 4.7 |
| 500 | 565 | 2.28 | 1.96 | 20.5 |
| 1000 | 1,065 | 1.93 | 2.31 | 39.5 |

![Tokens per word and characters per token on the test set against the number of merges.](../results/figures/bpe_real_curves.png){width=92%}

There are clear **diminishing returns**: the first 400 merges (100 → 500) save 0.99 tokens per word, the next 500 only 0.34. The frequency of the chosen pair falls from 23,178 (merge 1) to 8,503 (10), 1,191 (100), 172 (500) and 75 (1,000).

![Length of the 1,064 vocabulary tokens of BPE-1000 (excluding `[UNK]`; `</w>` counted as one character).](../results/figures/token_lengths.png){width=55%}

**What was learned.** The first merges are `e</w>`, `t|h`, `,</w>`, `t</w>`, `s</w>`, `d</w>`, `o|u`, `e|r`, `y</w>`, `i|n`, `:</w>`: word-final letters, punctuation glued to words, and frequent English bigrams; soon after come `the</w>`, `is</w>` and `you`. Merges 500–515 contain whole words (`know`, `time`, `can`) next to corpus artifacts: `the|e,</w>` (*thee,*), `V|INCENTIO:</w>`, `lor|d,</w>`. The longest tokens are speaker names (`BOLINGBROKE:</w>`, `GLOUCESTER:</w>`).

**Unseen words.** 8.2 % of the test word occurrences (3,138 distinct words) never appear in training. BPE segments all of them into known pieces: `ungracious` gives 8 tokens with BPE-100 (`u n g ra c i ou s</w>`) but 3 with BPE-1000 (`un gra cious</w>`); `unmeriting,` gives 8 and 4 tokens. Many "unseen" words are only seen words with different punctuation (`appeal:`, `been.`).

| tokenizer | vocabulary | tokens on test | tokens per line | embedding parameters (d=256) |
|:--|--:|--:|--:|--:|
| character | 68 | 215,479 | 32.9 | 17,408 |
| BPE-1000 | 1,065 | 78,464 | 11.97 | 272,640 |
| word (`min_freq=1`) | 12,905 | 50,806 | 7.75 | 3,303,680 |

BPE-1000 has a 12× smaller vocabulary than the word tokenizer with sequences only 1.54× longer, and sequences 2.75× shorter than characters for a 15.7× larger vocabulary. **Limitations:** whitespace-only pre-tokenization (punctuation fused to words, which also inflates the unseen-word rate), corpus artifacts such as speaker names, a single small corpus (about 1.1 MB), and the units of the word and BPE counts are not strictly comparable because the word tokenizer separates punctuation.

# 6. WordPiece and Unigram (Part E)

**WordPiece** [2, 3, 6]. (1) The vocabulary is built *bottom-up*: start from the characters (inside words, pieces that do not start a word are marked with `##`) and repeatedly add a new piece made by merging two existing ones, until the vocabulary budget is reached. (2) BPE merges the pair with the highest raw frequency; WordPiece picks the merge that most increases the likelihood of the training data under a language model. In the common implementation described in the Hugging Face course [8] this is the score freq(ab) / (freq(a) · freq(b)), which favours pairs whose parts are rare on their own rather than pairs made of very frequent symbols. (3) The prefix `##` marks a piece that *continues* a word (`token`, `##ization`), as opposed to one that starts it. (4) BERT pre-splits text on whitespace and punctuation and encodes each word greedily with the longest matching piece from the left; the prefix lets the model know whether a piece begins a word and lets the text be rebuilt by removing `##` and joining, without an explicit end-of-word symbol. A word that cannot be segmented becomes `[UNK]`.

**Unigram LM** [4, 5]. (1) The initial vocabulary is deliberately *large*: all characters plus the most frequent substrings of the corpus. (2) Each piece has a probability; the model assumes pieces are independent, so the probability of a segmentation is the product of the probabilities of its pieces, and the probabilities are estimated with the EM algorithm to maximize the likelihood of the corpus. (3) Pruning is top-down: for each piece, compute how much the corpus likelihood would drop if it were removed, discard a fraction (for example 10–20 %) of the pieces whose removal hurts least (always keeping single characters), re-estimate the probabilities, and repeat until the target size is reached. (4) BPE is deterministic given its merge list; Unigram *searches* for the most probable segmentation among all possible ones (Viterbi algorithm), and can also sample several segmentations (subword regularization).

| Property | BPE | WordPiece | Unigram |
|:--|:--|:--|:--|
| Main idea | merge the most frequent adjacent pair | merge the pair that most increases corpus likelihood (score freq(ab)/(freq(a)·freq(b))) | start large, prune the pieces whose removal costs the least likelihood |
| Vocabulary learning | bottom-up | bottom-up | top-down |
| Segmentation at inference | apply the merge rules in learned order | greedy longest match from the left (`##` continuation pieces) | Viterbi: most probable segmentation (or sampling) |
| Probabilistic model? | no (frequency counts) | no at inference; likelihood-based criterion in training | yes: unigram language model over pieces |
| Example model | GPT-2 (byte-level BPE) [7] | BERT [6] | T5 (via SentencePiece) [5] |

# 7. Embeddings (Part F)

An embedding matrix E ∈ ℝ<sup>V×d</sup> turns ids into vectors by selecting rows, `E[ids]`, so the output shape is `ids.shape + (d,)`. For V = 10,000 and d = 256, E has shape (10,000, 256) and 2,560,000 trainable parameters; a 12-token sentence has shape (12,) and its embedding (12, 256); a batch (1, 5) gives (1, 5, 256). `EmbeddingMatrix` implements the lookup, `one_hot` and `lookup_via_matmul`, which return identical results (checked by the tests): an embedding layer *is* a linear layer applied to a one-hot vector. The lookup is used in practice because the product for T = 12 needs 12 × 10,000 × 256 = 30,720,000 multiply-adds and a mostly-zero 12 × 10,000 matrix, against 3,072 copied values: V = 10,000 times cheaper, and only the rows used receive a gradient. `E` is trainable because the loss gradient flows back to those rows; the ids carry no meaning on their own.

The vocabulary drives the size of E: for the vocabularies of Part D, 68 × 256 = 17,408 (characters), 1,065 × 256 = 272,640 (BPE-1000) and 12,905 × 256 = 3,303,680 (words) parameters. A large vocabulary gives short sequences (7.75 / 11.97 / 32.9 tokens per line for words / BPE-1000 / characters) and so less attention compute (quadratic in length) but a large matrix with many rarely-seen tokens; a small vocabulary has a tiny matrix but sequences 2.7–4.2× longer. Subword vocabularies are the compromise.

# 8. Limitations and conclusion

Tokenizer choice is a trade-off between vocabulary size (embedding and output cost, rare-token quality), sequence length (compute, context use) and robustness to unseen words. Character-level tokenizers avoid unknown words at the price of long sequences, word-level tokenizers are compact but brittle, and BPE learns a data-driven middle ground whose benefit shows diminishing returns with more merges. This study has limits: one small English corpus with strong artifacts (speaker labels), whitespace-only pre-tokenization, a naive O(M·S) training loop, no multilingual evaluation (that is Assignment 02), and for Part A the messy dataset check `test_messy_dataset` requires the course data files. Part E is based on the literature, not on an implementation.

# References

1. Sennrich, R., Haddow, B., Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units.* ACL.
2. Schuster, M., Nakajima, K. (2012). *Japanese and Korean Voice Search.* ICASSP.
3. Wu, Y. et al. (2016). *Google's Neural Machine Translation System.* arXiv:1609.08144.
4. Kudo, T. (2018). *Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates.* ACL.
5. Kudo, T., Richardson, J. (2018). *SentencePiece: A simple and language independent subword tokenizer and detokenizer.* EMNLP (System Demonstrations).
6. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
7. Radford, A. et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2). OpenAI.
8. Hugging Face LLM Course, chapter 6 (tokenizers): https://huggingface.co/learn/llm-course
9. The Unicode Standard, Annex #15: *Unicode Normalization Forms*. https://unicode.org/reports/tr15/
10. Tiny Shakespeare corpus (A. Karpathy, char-rnn): https://github.com/karpathy/char-rnn
11. AI assistance: an AI assistant (Claude, Anthropic) was used to help implement the code, run the experiments and draft the text of this assignment, as permitted by the course handout; the author must be able to explain every part.

# Appendix — reproducibility

Python 3.10+ with `numpy`, `pandas`, `matplotlib`, `jupyter`, `pytest` (`requirements.txt`); only the standard library and NumPy/Pandas/Matplotlib are used in `src/`. Setup: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`. Data: `python scripts/download_data.py` (Tiny Shakespeare); `data/toy` and `data/raw` are provided with the assignment. Tests: `pytest` (all of `tests/`). To regenerate every table and figure, run notebooks `01` to `05` top to bottom, in order (notebook 04 writes `results/bpe_real_results.csv` and `results/tokenizer_comparison.csv`, which notebook 05 reads; figures go to `results/figures/`). Random seeds: `split_lines(seed=0)` for the 80/20 split, `random.Random(1)` for the sample of unseen words, `default_rng(0)` for the embedding initialization. Training times depend on the machine.
