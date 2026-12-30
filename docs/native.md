# Standalone byte runtime

The Linux x86-64 release archive contains `mw-native`, a Rust executable that reads MWAB v1 vocabulary files. It runs without Python. Build from source with Rust 1.88.0 using `make native`. The locked Cargo dependencies include Unicode 16.0.0 normalization and grapheme tables.

Extract the native and evidence archives into an empty directory after checking the release manifest. The evidence archive contains `evidence/old.mw`, `evidence/new.mw` and `evidence/unigram.mw`.

## Byte path and boundaries

```sh
sha256sum -c SHA256SUMS
tar -xzf mw-native-linux-x86_64.tar.gz
tar -xzf evidence.tar.gz
./mw-native info evidence/new.mw
printf 'ab\377' | ./mw-native encode evidence/new.mw | ./mw-native decode evidence/new.mw
printf 'ab\377' | ./mw-native stream evidence/new.mw 1
printf '["61","62","6162","","6162"]' | ./mw-native batch evidence/new.mw
```

The byte commands preserve arbitrary bytes. The stream keeps a possible left operand at each BPE rank. It flushes pending operands at EOF and emits one JSON path after successful completion. The library can return finalized tokens incrementally. Unigram needs the whole segment for a global best path. Each batch item is a separate lowercase hex record, including duplicates and empty records.

A single segment allows 262,144 bytes. A batch accepts up to 8,192 items and 524,288 decoded bytes. A stream chunk size must be in the range 1 to 65,536. Malformed commands and rejected paths exit with status 2 and a JSON error on stderr.

## Trace the split

```sh
printf 'コアラ | 動物 | 顔' | ./mw-native inspect evidence/new.mw
printf 'コアラ | 動物 | 顔' | ./mw-native inspect evidence/unigram.mw
printf 'é<eos>' | ./mw-native text evidence/text.nfc --specials
```

The [ranked encoder](../native/src/bpe.rs) records each merge, its two parents and byte range. The [unigram decoder](../native/src/unigram.rs) walks backward through the winning path and gives the cumulative negative log probability at each endpoint. The [text view](../native/src/text.rs) checks UTF-8, applies the declared policy and projects normalized ranges to covering original graphemes. Only the explicit special option reserves literal marker strings.

## Check cache safety

```sh
./mw-native compat evidence/old.mw evidence/new.mw
printf 'コアラ | 動物 | 顔' | ./mw-native compare evidence/old.mw evidence/new.mw
printf 'コアラ | 動物 | 顔' | ./mw-native encode evidence/old.mw |
  ./mw-native transduce evidence/old.mw evidence/new.mw
```

The [migration check](../native/src/migrate.rs) requires a canonical source path and compares the target encoding at common byte boundaries. The preserved ID prefix measures byte-piece stability. Reuse requires an append-only BPE contract and the exact same IDs for the segment. For an incompatible tokenizer, pass `--reencode` to authorize a byte-level conversion. This preserves the original bytes. Use the Python text-cache workflow when normalization policies differ.

## Verify the results

The [conformance runner](../tools/check_native.py) checks native output against Python and Hugging Face. The [evidence checker](../tools/native_evidence.py) independently recounts rank applications and validates the saved paths, offsets and repairs. Batch timing includes process launch, input parsing and output serialization. It is a single observation for each vocabulary, with no speed comparison implied.
