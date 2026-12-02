# Polished Related Work Draft

Efficient long-context modeling has advanced along several complementary axes: sparse attention patterns, linear/recurrent attention, state-space sequence models, conditional computation, and token reduction. Sparse-attention Transformers such as Longformer and BigBird reduce the quadratic attention pattern with local, global, and random connections while retaining an attention-over-token-cache view of context (Beltagy et al., 2020; Zaheer et al., 2020). Linear attention and fast-weight interpretations replace softmax attention with recurrent key-value state updates, yielding linear-time streaming alternatives (Katharopoulos et al., 2020; Schlag et al., 2021). RetNet further develops recurrent/parallelizable retention mechanisms for large-scale language modeling (Sun et al., 2023). State-space models such as S4 and Mamba use structured recurrent dynamics and selective input-dependent parameters to obtain efficient long-context sequence processing (Gu et al., 2022; Gu and Dao, 2023; Dao and Gu, 2024). These methods reduce asymptotic or hardware costs, but their recurrent state updates are typically evaluated at every token.

Delta-rule and gated-delta memory models are especially close to our setting. Fast-weight programmers and DeltaNet-style updates store associations in a recurrent matrix using a delta correction between predicted and observed values (Schlag et al., 2021). Gated DeltaNet, KDA-like variants, and the recent FG2-GDN line improve these recurrent memories by adding learned retention and write-strength gates, including scalar, channelwise, and factored gating. Our work is orthogonal: rather than changing only the parameterization of each write, we ask when the recurrent memory should be mutated at all. The beta-only ablation in our experiments shows why this distinction matters: thresholding the native write-strength gate alone produces many non-event writes, whereas an explicit contextual event route yields near-event-count writes.

Conditional computation provides a broader precedent for input-dependent compute allocation. Sparsely-gated Mixture-of-Experts layers route tokens to a small subset of feed-forward experts, increasing parameter count and capacity without evaluating all experts (Shazeer et al., 2017; Fedus et al., 2021; Lepikhin et al., 2021). Adaptive computation and early-exit methods similarly vary depth or halting time across examples or tokens (Graves, 2016). Our method differs in the object being routed: MoE sparsifies which parameters process a token, while temporal write sparsification decides whether a token mutates a long-lived recurrent memory state. Tokens may still be embedded and read normally; the expensive memory-update path is skipped for non-events.

Token pruning, pooling, and merging reduce sequence length by dropping or combining tokens, especially in vision Transformers (Rao et al., 2021; Bolya et al., 2023) and efficient NLP encoders. This can accelerate downstream attention but risks losing information needed for future queries. Sparse recurrent writes instead implement selective memory admission: all tokens can remain available to local processing, but only information-bearing events are committed to persistent associative state. This distinction is important for streaming settings, where a model cannot retrospectively revisit discarded tokens and must decide online whether to store an event.

Our framing is also related to memory-augmented long-context Transformers. Transformer-XL caches hidden states across segments (Dai et al., 2019), Compressive Transformer compresses older memories (Rae et al., 2020), Memorizing Transformers retrieve from external memory (Wu et al., 2022), and Infini-attention combines compressive memory with attention for very long contexts (Munkhdalai et al., 2024). These systems expand or compress the context representation, while our experiments target the native update site of recurrent fast memory. We therefore view temporal write sparsification as a complementary mechanism: a recurrent-memory layer can decide which events deserve persistent storage before capacity is spent.

Finally, event-triggered control provides a useful conceptual analogy: controllers update or transmit only when state innovation crosses a threshold, trading bandwidth or computation against error. Our event-calibrated route plays a similar role for recurrent memory. The current evidence is intentionally conservative: the strongest results use calibrated visible event supervision on synthetic/control-language tasks, and exact sparse execution currently assumes identity retention and known event/query positions. The open problem is to learn these routes from weaker supervision or naturalistic objectives and to integrate the mechanism into a faithful FG2-GDN/KDA implementation.

## References to include in BibTeX

- Vaswani et al. 2017, Attention Is All You Need.
- Dai et al. 2019, Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context.
- Beltagy et al. 2020, Longformer: The Long-Document Transformer.
- Zaheer et al. 2020, Big Bird: Transformers for Longer Sequences.
- Katharopoulos et al. 2020, Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.
- Schlag et al. 2021, Linear Transformers Are Secretly Fast Weight Programmers.
- Sun et al. 2023, Retentive Network: A Successor to Transformer for Large Language Models.
- Gu et al. 2022, Efficiently Modeling Long Sequences with Structured State Spaces.
- Gu and Dao 2023, Mamba: Linear-Time Sequence Modeling with Selective State Spaces.
- Dao and Gu 2024, Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality / Mamba-2.
- Shazeer et al. 2017, Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.
- Fedus et al. 2021, Switch Transformers.
- Lepikhin et al. 2021, GShard.
- Graves 2016, Adaptive Computation Time for Recurrent Neural Networks.
- Rao et al. 2021, DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification.
- Bolya et al. 2023, Token Merging: Your ViT But Faster.
- Rae et al. 2020, Compressive Transformers for Long-Range Sequence Modelling.
- Wu et al. 2022, Memorizing Transformers.
- Munkhdalai et al. 2024, Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention.
- FG2-GDN paper under project analysis: cite arXiv:2604.19021 once final bibliographic metadata is verified.
