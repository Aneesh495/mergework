# Architecture decisions

Each decision is active for the preview. The linked modules define the executable contracts.

## 01. Byte fallback

A UTF-8 tokenizer must handle malformed files without losing information. Reserve all 256 single bytes before training and forbid unknown-token substitution. This guarantees a path for every byte sequence and permits tokens that break a scalar. [Vocabulary](../mergework/vocab.py)

## 02. Explicit Unicode policy

Canonical equivalence can change storage length. Normalize only in text mode and map complete grapheme clusters before encoding. Byte mode preserves the original input. A token inside a combining sequence gets a covering span rather than an invented point offset. [Text adapter](../mergework/text.py)

## 03. Special routing

Control IDs and printable marker text can collide. Reserve four IDs and require a routing flag before interpreting literal markers. The ordinary encoder can never emit a control ID. Batch padding and end markers require an explicit adapter. [Text adapter](../mergework/text.py)

## 04. BPE rank order

Parallel updates to a pair can overlap. Score all adjacent pairs, break ties by ordered ID pair and replace left to right. The heap discards stale adjacency entries. This makes the same ranks meaningful in both the slow and fast encoders. [Trainer](../mergework/train.py) · [Encoder](../mergework/encode.py)

## 05. Streaming

Flushing every chunk creates false boundaries. Hold one possible left operand at each rank and flush the stages in order at EOF. This bounds pending state by the rule count. Unigram decoding needs a complete segment for global path optimization. [Stream](../mergework/encode.py)

## 06. Unigram likelihood

Selecting only the best path during fitting ignores probability mass on alternatives. Use log-domain forward and backward sums to estimate counts, retain the byte floor and prune at a fixed iteration. Integer masses introduce rounding, so track likelihood rather than assuming monotonic improvement. [Unigram](../mergework/unigram.py)

## 07. Stable artifact identity

A path or timestamp cannot identify a corpus. Hash ordered length-prefixed records with their weights, independent of shard boundaries. Bind resume state to this stream, the original vocabulary and requested size. Reordering records changes the checkpoint identity. [Corpus](../mergework/corpus.py) · [Resume](../mergework/train.py)

## 08. Segment replay

Preserving ID meaning proves only that a cached path still decodes. Re-encode each original segment under the target and reuse only identical paths under an append-only contract. The extra work buys a precise validity range, even with repeated or empty records. [Cache](../mergework/cache.py)

## 09. Joint publication

A cache and checkpoint can drift apart when saved independently. Commit the migrated pair as one bundle with a receipt and optional signature. This duplicates bytes in the JSON payload and imposes a size limit. The operator chooses a trusted key outside the bundle. [Migration](../mergework/cli.py) · [Audit](../mergework/audit.py)

## 10. Embedding growth

Random new rows discard the relationship between a merge and its constituents. Average the two parent rows in rank order, preserving every older tensor exactly before updates. The extra logits alter the softmax denominator, so measure held-out loss against fresh training. [Model](../mergework/model.py)

## 11. Equal budgets

A shorter token sequence can have higher per-token loss. Use identical record order and optimizer steps, and compare bits per byte including EOS. This controls exposure to data while allowing different amounts of attention work. [Experiment](../tools/acceptance.py)

## 12. Independent evidence

A valid digest only proves that a file matches a particular digest. Recompute paths, offsets, scores and generated IDs from the original evidence. A separate forward pass catches incorrect reporting even when the file was rehashed. The verifier still shares the vocabulary parser and NumPy. [Replay](../tools/replay.py) · [Verifier](../tools/verify.py)
