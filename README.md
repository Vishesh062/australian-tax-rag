# Australian Tax Law RAG

A semantic retrieval system over the federal tax statutes of Australia. Filtered ~1,400 tax-related documents from the [Open Australian Legal Corpus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus), chunked into 38,622 retrieval units, embedded with `BAAI/bge-small-en-v1.5`, served via FAISS.

The interesting part isn't building the pipeline. It's evaluating it properly, iterating on observed failures, and being honest about which improvements worked.

## Headline result

I evaluated three retrieval systems against a held-out set of 30 hand-crafted questions phrased in everyday language. Metric: recall@k by source act (did the correct act appear in the top-k retrieved chunks?) and mean reciprocal rank.

| Metric | Baseline (dense) | + Header prefixes | + Hybrid BM25 |
|---|---:|---:|---:|
| Recall@1 | 0.333 | **0.467** | 0.300 |
| Recall@3 | 0.467 | **0.567** | 0.400 |
| Recall@5 | **0.633** | 0.600 | 0.467 |
| Recall@10 | **0.800** | 0.767 | 0.667 |
| MRR | 0.443 | **0.541** | 0.391 |

![Comparison chart](images/01-retrieval-comparison.png)

**Header prefixes won.** Prefixing each chunk with its document title before embedding gave a 40% relative improvement on recall@1 and a 22% improvement on MRR. The slight regression at recall@5/10 was an acceptable trade-off given the gains at the top of the ranking.

**Hybrid BM25 + dense lost.** Adding sparse retrieval hurt every metric. The diagnosis was straightforward once I looked at the eval set: my questions were deliberately phrased in everyday language that doesn't share keywords with the source documents ("how much extra do I pay when buying things" instead of "what is the GST rate"). BM25 had nothing to match on, and its noisy rankings dragged down the combined output. A reminder that hybrid retrieval is conditional on your queries sharing terminology with your corpus.

## Why this exists

Most RAG demos online show one query that returned the right document and call it a working system. They don't tell you what fraction of queries fail, where they fail, or how the system compares to a simpler alternative.

I wanted to do the part that everyone skips: build an evaluation framework before optimising, then use the framework to validate (or invalidate) each improvement.

## The corpus

The [Open Australian Legal Corpus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus) by Umar Butler is a 1.4-billion-token compilation of Australian legal documents (federal legislation, court decisions, state legislation). I streamed the full 232,560-document corpus and filtered to ~1,400 federal tax-related documents by keyword-matching on document titles.

The filter catches:

- Primary legislation: Income Tax Assessment Acts 1936 and 1997, the Taxation Administration Act 1953, the GST Act 1999, the Fringe Benefits Tax Act 1986, the Superannuation Guarantee Act 1992, plus the full "A New Tax System" family of acts that introduced the GST in 2000.
- Secondary legislation: regulations, determinations, legislative instruments, and amendment acts that elaborate or modify the primary acts.

After filtering and chunking, the corpus is **38,622 chunks**, with **4,851 chunks from ITAA 1997 alone** (the dominant statute, ~1.3 million words on its own).

## Approach

**Chunking.** Section-aware where possible. Legal text has natural boundaries — "Section 8-1", "Division 30", "Subdivision 290-C" — and a regex split preserves those as chunk starts. When a section is longer than ~600 words, I fall back to a sliding window with 50-word overlap.

**Embedding.** [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5). 384-dimensional vectors, small enough for ~40K chunks to fit in 60 MB of memory. Same model the isaacus reference embeddings use, so it's a known-good fit for this corpus.

**Index.** FAISS flat inner product. With normalised embeddings, IP is equivalent to cosine similarity and faster than the explicit cosine implementation. Flat (exhaustive) search rather than approximate (IVF, HNSW) — at 38K vectors, the latency difference is irrelevant.

## Evaluation framework

The differentiator. Everything else in this project is conventional; the eval is what makes the comparison defensible.

**30 questions, hand-crafted.** Mix of difficulty levels (easy/medium/hard), covering the major Australian tax topics — work-related deductions, capital gains, GST registration, fringe benefits, superannuation, tax residency, business activity statements, and edge cases like deceased estates and hobby-vs-business income.

**Adversarial phrasing.** Each question was written to NOT share obvious keywords with its answer document. "How much do I get to keep tax-free each year before I have to pay any income tax at all" rather than "what is the tax-free threshold." This is what makes the eval useful — it tests whether retrieval understands intent, not whether it can match strings.

**Metric: recall@k by source act.** For each question, the correct answer is mapped to the act that should contain it (e.g., questions about CGT discounts → ITAA 1997). Recall@k checks whether at least one chunk from the expected act appears in the top-k retrieved results. Coarser than measuring "did it find the right section," but right for a v1 — and it makes failures interpretable when you look at what *did* get retrieved.

The eval set is in `eval/eval_questions.json` if you want to inspect or extend it.

## What the baseline failures actually showed

The baseline retrieval (33% recall@1, 0.443 MRR) wasn't completely broken — recall@10 was 80%, meaning the right act was usually findable, just not ranked highly enough. Looking at the specific failures revealed a pattern:

> [hard] *"I sold my parents' old house after they passed away. How is that taxed?"*
> Expected: ITAA 1997 (Cth)
> Baseline #1 result: A Tax Laws Amendment act dealing with deceased estate provisions

> [easy] *"How much do I get to keep tax-free each year..."*
> Expected: ITAA 1997 (Cth)
> Baseline #1 result: Taxation Administration (Withholding Schedules) Instrument 2024

In nearly every failure, the retrieved document was a focused amendment, determination, or regulation that mentioned the topic in concentrated form — outranking the primary act that actually defines the rules. The dense embedding model preferred topic density per chunk over document significance.

This suggested an obvious fix: prefix each chunk with its document title and type before embedding. Now the chunk explicitly carries the signal "I belong to ITAA 1997" or "I belong to a 2017 amendment act," and the embedding model can use that signal to disambiguate.

## What header prefixes did, and didn't, fix

Header prefixes moved recall@1 from 33% to 47% — a clean win on the most important metric, since real users look at the first result. MRR jumped 22%.

The slight regression at recall@5 and @10 was real but small (1 question's worth across 30). It happened because the header started dominating the embedding signal for short chunks, displacing some borderline-correct chunks from positions 6-10. For practical use — where users look at the top 1-3 results, not the top 10 — this is a clean trade-off.

## Why hybrid BM25 failed

I expected BM25 to help. Dense retrieval finds semantic neighbours; BM25 catches exact-term matches that dense embeddings miss. Reciprocal rank fusion combines the two rankings without requiring score calibration. It's a standard improvement in the RAG literature.

It didn't work here because the eval set was adversarial by design — questions deliberately phrased in everyday language. BM25 is pure keyword matching. When the question doesn't share words with the answer, BM25 retrieves the wrong documents. RRF then averaged dense's correct rankings with BM25's wrong rankings, dragging the combined output below baseline.

The lesson: **hybrid retrieval helps when your queries share terminology with your corpus**. For a "search the legal database using legal terms" interface, hybrid would likely win. For an "ask plain English questions" interface, dense alone is better.

## Known limitations

A few things I'd raise in an interview before someone else did.

**The metric is coarse.** Recall@k by source act tells me whether retrieval found the right *act*, not the right *section*. ITAA 1997 has hundreds of sections; a chunk from section 25-5 isn't useful if you needed section 8-1. A v2 of this evaluation would measure section-level recall, but it requires the eval set to specify expected sections, not just acts.

**The eval set is synthetic.** Hand-crafted questions are better than nothing, but they're not real user queries. A production deployment would seed the eval set from actual user interactions over time.

**Only one embedding model tested.** `bge-small-en-v1.5` was a reasonable default (and matches the isaacus reference embeddings), but I haven't compared against `bge-large`, `e5`, or domain-specific legal embeddings. The next obvious experiment.

**No LLM generation layer.** This system retrieves chunks; it doesn't synthesise answers. A real Q&A tool would feed retrieved chunks to an LLM (Claude or GPT-4o-mini) with instructions to answer using only the provided material. That's a separate piece of work.

## What I'd do next

In rough order of value:

1. **Section-level retrieval evaluation.** Map each eval question to specific section IDs, measure section-level recall. The current "did it find the right act" metric is the bare minimum.
2. **LLM generation layer with citation tracking.** Pass top-k chunks to an LLM with strict instructions to cite the chunks used. Same pattern as the customer-support classifier's deployment story.
3. **Comparative embedding model evaluation.** `bge-large`, `e5-large`, OpenAI's `text-embedding-3-large`, plus any legal-domain-specific embeddings.
4. **Real user query seeding.** Replace handcrafted questions with anonymised real queries once the system has users.

## Running it

The repo contains the notebook that builds the index from scratch and `query.py` for command-line search.

```bash
git clone https://github.com/Vishesh062/australian-tax-rag.git
cd australian-tax-rag
pip install -r requirements.txt
```

**To build the index** (~70 minutes on a T4 GPU; the corpus filtering is fast but the two embedding passes are the long part):

Open `australian_tax_rag.ipynb` in Google Colab with a T4 GPU runtime, upload `eval/eval_questions.json` to the Colab session, and run all cells. Output artifacts land in `index/` and `results/`.

**To query the system once the index is built:**

```bash
python query.py "what are the rules for claiming home office deductions?"
# Returns top-5 most relevant chunks with citations and URLs to the original act
```

```bash
python query.py --top-k 10 "GST registration threshold for sole traders"
```

```bash
python query.py --full-text "instant asset write-off small business"
```

## Acknowledgements

The [Open Australian Legal Corpus](https://huggingface.co/datasets/isaacus/open-australian-legal-corpus) by Umar Butler made this project possible — the dataset is a real contribution to Australian legal NLP. The companion [Open Australian Legal Embeddings](https://huggingface.co/datasets/isaacus/open-australian-legal-embeddings) dataset is also the source of the header-prefix idea that became this project's main improvement.

## License

MIT. See [LICENSE](LICENSE).
