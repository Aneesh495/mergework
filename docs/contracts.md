# Data contracts

## Vocabulary

The first ten bytes are `MWAB`, a little-endian unsigned 16-bit version (1) and a little-endian unsigned 32-bit payload length. Canonical ASCII JSON follows, then SHA-256 of the header and payload. JSON keys are sorted, compact and unique. The reader enforces the Unicode data version, policy, algorithm and all piece derivations.

IDs 0 through 255 represent the corresponding byte. IDs 256 through 259 reserve PAD, BOS, EOS and MASK. A BPE rule at rank 260 or above joins two earlier non-special IDs. Its output must be unique and at most 64 bytes. A unigram artifact instead stores integer masses with zero reserved for specials. The fingerprint covers the entire wire image.

## Input and alignment

A record is up to 262,144 bytes. The CLI treats LF as a segment delimiter and preserves the preceding CR. Use `--file` for one binary record containing LF. Literal marker text is ordinary input unless the caller opts into routing. Decode rejects special IDs unless literal expansion is requested.

Text input uses strict UTF-8. With NFC, normalized text may change the bytes. A cluster maps a raw byte range to a normalized byte range. Token offsets refer to normalized bytes. A token that touches part of a cluster projects to the full original cluster and marks the projection inexact. The batch adapter adds BOS and EOS, truncates at a complete grapheme when requested and pads on the right.

## Cache

Version 1 stores `profile=bytes`, a vocabulary fingerprint and ordered rows with lowercase hex bytes and integer IDs. Empty rows and duplicates remain distinct. A segment may never borrow bytes from its neighbors. Before migration, decode each row and independently compare the encoded IDs to the stored path.

Append-only requires the same BPE policy and an identical old rank prefix. Reuse requires the exact same IDs after target replay. A repair checks every row, reuses matching paths and writes the target paths for the others. A different tokenizer requires explicit `--mode reencode`. Validity ranges are half-open record indices. The receipt binds both caches, both vocabularies, the mode, the changed paths and optional model hashes.

## Model

`MWT1` stores a little-endian metadata size and tensor byte size, each unsigned 32-bit. Metadata contains the vocabulary fingerprint, step count and architecture ID. The body holds row-major little-endian float64 tensors in the order defined by [the shape table](../mergework/model.py). A SHA-256 trailer covers everything before it. The loader rejects nonfinite values, incompatible shapes and extra bytes.

## Interchange

The [HF adapter](../mergework/interop.py) uses a reversible Latin-1 scalar for each byte. The profile is an ordered BPE vocabulary plus merge pairs. The runtime uses no pretokenizer or normalizer and installs a Fuse decoder. Encode a byte string by calling `raw.decode("latin1")` on it first. Decode the resulting string back to bytes with `.encode("latin1")`. This subset excludes GPT-2 byte mapping, SentencePiece, special injection and arbitrary tokenizer JSON.
