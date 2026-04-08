# GenAI Principal/Staff Interview — Study Notes
> Based on your Q1 & Q2 interview answers. Focus on these gaps before your next round.

---

## Q1 — Transformer Token Generation: What You Missed

### 1. Attention Mechanism Mechanics (The Core of Q/K/V)

You mentioned Q/K/V but didn't explain what actually happens with them. This is the heart of the transformer.

**How it works:**
- Every token in the input is projected into three vectors: **Query (Q)**, **Key (K)**, and **Value (V)** using learned weight matrices.
- Attention score between token i and token j = `softmax( (Q_i · K_j) / √d_k )`
- The `√d_k` scaling prevents vanishing gradients when dot products grow large in high dimensions.
- The output for each token = weighted sum of all Value vectors, where weights are the attention scores.

**Why it matters:** This is what lets the model "look at" other tokens when building a representation. Without understanding this, you can't reason about context window limitations, attention sinks, or why transformers beat RNNs.

**Interview answer tip:** Say: *"Q, K, V are computed by projecting the input embeddings through learned matrices. The dot product of Q and K gives us a similarity score — how much attention token A should pay to token B. After scaling and softmax, we use those weights to do a weighted sum of the V vectors."*

---

### 2. Multi-Head Attention — Why Multiple Heads?

**What it is:** Instead of running attention once, transformers run it `h` times in parallel with different learned projections. Each head can attend to different aspects of the input.

**Intuition:**
- Head 1 might learn syntactic relationships (subject → verb)
- Head 2 might learn coreference (pronoun → noun)
- Head 3 might learn positional proximity

**Key detail:** Each head operates on a lower-dimensional subspace (`d_model / h`), so total compute stays constant. Outputs from all heads are concatenated and linearly projected.

**Interview answer tip:** Say: *"Multiple heads let the model jointly attend to information from different representation subspaces. It's like having multiple 'lenses' on the same input."*

---

### 3. Residual Connections & Layer Normalization

Almost always missed by candidates but present in every transformer block.

**Residual connection:** Output = `LayerNorm(x + Sublayer(x))`
- The `+ x` part is the residual. It lets gradients flow directly during backprop (solves vanishing gradient in deep networks).
- Without it, training 96-layer models like GPT-3 would be nearly impossible.

**Layer Normalization:** Normalizes activations across the feature dimension (not the batch dimension like BatchNorm). Applied after attention and after the feed-forward sublayer.

**Interview answer tip:** Mention this when asked about training stability or scaling to large models.

---

### 4. The Autoregressive Generation Loop

You implied generation is one forward pass. It isn't.

**How it actually works:**
1. User sends prompt → tokenize → run one forward pass → get logits over vocabulary
2. Sample next token (using temperature, top-p, etc.)
3. **Append that token to the input**
4. Run another forward pass on the extended sequence
5. Repeat until `<EOS>` token or max length

**This loop is critical for understanding:**
- Why generation latency scales with output length
- Why KV cache exists (see below)
- Why speculative decoding is a thing

---

### 5. KV Cache — Critical Inference Optimization

**The problem:** In the autoregressive loop, at step N you've already computed K and V for all previous tokens. Without caching, you'd recompute them every step — O(n²) waste.

**The solution:** Cache the K and V tensors for all previously processed tokens. At each new step, only compute K, V for the new token, then append to the cache.

**Why Principal-level candidates must know this:**
- KV cache size = `2 × num_layers × num_heads × seq_len × d_head × bytes_per_param`
- A 70B model at 16-bit with 4k context uses ~8GB just for KV cache per request
- This is why context window length directly impacts GPU memory requirements and batching strategy

**Interview answer tip:** Proactively mention: *"At inference, we use a KV cache to avoid recomputing attention over the entire context at each generation step — critical for latency at long contexts."*

---

### 6. Decoder-Only vs Encoder-Decoder Architecture

You said "fed to the decoder which will convert the vector to token" — this implies an encoder-decoder architecture (like T5 or the original transformer). But most modern LLMs are **decoder-only**.

| Architecture | Examples | How it works |
|---|---|---|
| Encoder-Decoder | T5, BART, original transformer | Encoder processes input, decoder attends to encoder output via cross-attention |
| Decoder-Only | GPT, LLaMA, Claude, Gemini | Single stack of transformer blocks with causal (masked) self-attention |
| Encoder-Only | BERT, RoBERTa | No generation; used for classification/embeddings |

**For GenAI roles, be precise:** Most production LLMs you'll work with are decoder-only. The "encoder" in RAG refers to an *embedding model*, not the encoder half of a seq2seq transformer.

---

## Q2 — RAG Production Architecture: What You Missed

### 1. Hybrid Search (Dense + Sparse)

You mentioned BM25 only in the context of evaluation/ranking. In production RAG, BM25 is used at **query time** as part of hybrid retrieval.

**The problem with pure vector search:**
- Dense retrieval (vector similarity) excels at semantic matching but misses exact keyword matches
- A query like "error code XA-401" may not semantically match anything meaningful

**Hybrid search pattern:**
1. Run dense vector search → get top-K results with similarity scores
2. Run sparse BM25 search → get top-K results with BM25 scores
3. Fuse scores using **Reciprocal Rank Fusion (RRF)** or a weighted combination
4. Return merged top-K to the reranker

**Tools:** Pinecone supports hybrid natively. Azure AI Search has it built-in. Elasticsearch/OpenSearch with ELSER model is common at enterprise scale.

**Correction:** It's **BM25**, not BM256.

---

### 2. Reranking Layer (Cross-Encoder)

This is one of the highest-ROI improvements in any RAG pipeline.

**The problem:** Vector similarity is a fast *approximate* match. The top-10 retrieved chunks may not be the 10 most relevant — they're just the 10 most similar in embedding space.

**The solution — two-stage retrieval:**
1. **Stage 1 (Recall):** Fast ANN search → retrieve top 50-100 candidates
2. **Stage 2 (Precision):** Cross-encoder reranker scores each (query, chunk) pair jointly → return top 5-10

**Why cross-encoders are better:** They process query and document *together*, so they can model fine-grained relevance. Bi-encoders (used for initial retrieval) encode query and document independently.

**Options:**
- Cohere Rerank API
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (open source, fast)
- Fine-tuned domain-specific reranker

**Latency tradeoff:** Reranking 50 docs adds ~50-100ms. Worth it for accuracy-critical use cases.

---

### 3. Query Rewriting / HyDE

**The problem:** Users ask vague, conversational, or multi-part questions that don't map well to document chunks.

**Query rewriting approaches:**

| Technique | How it works | Best for |
|---|---|---|
| Query expansion | Use LLM to generate 3-5 alternative phrasings, retrieve for each, merge results | Short/ambiguous queries |
| HyDE (Hypothetical Document Embeddings) | Ask LLM to generate a *hypothetical ideal answer*, embed that, use it as the query vector | Technical/knowledge domains |
| Step-back prompting | Rephrase query at a higher abstraction level | Reasoning-heavy queries |
| Conversation context injection | Prepend recent chat history to query before retrieval | Multi-turn chat RAG |

**HyDE example:**
- User asks: *"How do I reduce latency in my RAG pipeline?"*
- HyDE generates: *"To reduce RAG latency, you should use ANN indexes, cache embeddings, implement async retrieval, use a smaller reranker..."*
- Embed that generated text, not the original query
- This hypothetical answer lives in the same embedding space as real documents

---

### 4. Embedding Model Choice & Tradeoffs

You picked a vector store but didn't discuss the embedding model — a critical decision.

**Key dimensions to evaluate:**

| Dimension | Considerations |
|---|---|
| Dimension size | 768 (smaller, faster) vs 1536 (OpenAI) vs 3072 (higher recall, more storage) |
| Max token length | BERT-based: 512 tokens. `text-embedding-3-large`: 8191. Long-doc models: 32k+ |
| Domain fit | General vs legal vs medical vs code |
| Latency | Self-hosted (fast, no API cost) vs API (slower, pay-per-token) |
| Multilingual | `multilingual-e5-large` if your 10M docs are multi-language |

**For 10M documents at enterprise scale:**
- Self-host the embedding model (batch throughput matters during ingestion)
- Consider `text-embedding-3-small` (OpenAI) for cost/speed balance
- `bge-large-en-v1.5` or `e5-mistral-7b-instruct` are strong open-source options

---

### 5. Scale & Latency Budget at 10M Documents

The question explicitly said *low-latency* and *10M documents*. You needed to address the scale constraint.

**Vector index strategies:**

| Index Type | Recall | Speed | Memory | Use when |
|---|---|---|---|---|
| Flat (exact) | 100% | Slow at scale | High | < 1M vectors |
| IVF (Inverted File) | ~95% | Fast | Medium | 1M–50M |
| HNSW | ~98% | Very fast | High | < 10M, latency-critical |
| IVF-PQ (with quantization) | ~90% | Fastest | Low | 10M+, memory-constrained |

**For 10M docs with low latency → HNSW or IVF-HNSW** with product quantization to reduce memory footprint.

**Latency budget breakdown (target < 500ms end-to-end):**
- Query embedding: ~20ms
- ANN retrieval (top-50): ~30ms
- Reranking (top-10 from 50): ~80ms
- LLM generation (first token): ~200ms
- Network/overhead: ~50ms

---

### 6. Metadata Filtering Pre-Retrieval

At 10M documents, brute-force searching the entire corpus every time is wasteful.

**Pattern:** Attach metadata to every chunk at ingestion time, then filter *before* ANN search.

**Example metadata fields:**
- `department`, `document_type`, `date_created`, `access_level`, `language`, `product_version`

**Query-time filter:** *"Only search documents from the Legal department, created after 2023, with access_level ≤ user_role"*

This dramatically reduces the search space and also enforces **access control** — critical for enterprise RAG.

**Implementation:** Most vector stores support pre-filter natively (Pinecone metadata filters, Azure AI Search `$filter`, Weaviate `where` clause).

---

### 7. Hallucination & Grounding Verification

You mentioned LLM-as-judge, which is good. But grounding goes deeper.

**Problem:** Even with retrieved context, the LLM may generate claims not supported by any chunk.

**Defense-in-depth approach:**
1. **Prompt-level:** Explicitly instruct the model: *"Only answer based on the provided context. If the answer is not in the context, say 'I don't know'."*
2. **Citation tracking:** Each chunk should carry a `source_id`. The LLM should be prompted to cite `[source_id]` inline. Verify citations post-generation.
3. **NLI-based verification:** Use a Natural Language Inference model to check if each claim in the response is *entailed* by the retrieved chunks.
4. **Confidence scoring:** If retrieval scores are all below a threshold, return "I don't have enough information" instead of hallucinating.

---

## Quick-Reference Checklist for RAG System Design Interviews

When asked about RAG, make sure to cover:

- [ ] Ingestion pipeline (chunking strategy, overlap, metadata tagging, deduplication)
- [ ] Embedding model choice and tradeoffs
- [ ] Vector index selection based on scale (HNSW / IVF-PQ)
- [ ] Hybrid retrieval (dense + BM25 sparse + RRF fusion)
- [ ] Query rewriting / HyDE
- [ ] Two-stage retrieval with reranking (cross-encoder)
- [ ] Metadata filtering for access control and scope reduction
- [ ] Grounding and citation verification
- [ ] Evaluation (retrieval recall@k, MRR, RAGAS, LLM-as-judge)
- [ ] Latency budget breakdown

---

*Generated from your mock interview — Q1 and Q2 gaps. Continue to Q3 when ready.*
