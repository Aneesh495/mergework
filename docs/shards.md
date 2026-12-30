# Train across shards

The [manifest reader](../mergework/shards.py) freezes each input file and a separate ordered digest over its records. The [disk trainer](../mergework/disktrain.py) uses this manifest to reproduce BPE merges without keeping the corpus in memory.

## Freeze and fit

From the repository root, use a fresh directory. Copy the two inputs into it so the manifest can resolve the files relative to its own path.

```sh
mw=.venv/bin/mergework
d=$(mktemp -d)
cp corpus/en.txt corpus/ja.txt "$d/"
$mw freeze-shards "$d/corpus.json" en:2:en.txt ja:5:ja.txt
$mw check-shards "$d/corpus.json"
$mw train-shards "$d/corpus.json" "$d/old.mw" --size 280
$mw train-shards "$d/corpus.json" "$d/new.mw" --base "$d/old.mw" --size 304 \
  --state "$d/state" --stop 288
$mw train-shards "$d/corpus.json" "$d/new.mw" --base "$d/old.mw" --size 304 \
  --state "$d/state" --resume --workers 2
$mw profile-shards "$d/corpus.json" "$d/old.mw" "$d/new.mw"
```

A shard spec is `LANGUAGE:WEIGHT:PATH`. Paths are relative to the manifest directory. Each LF ends a segment. A final record may omit LF. CR stays in the input. An empty record is valid, but an empty file is rejected. Distinct files may contain identical records. Hard links to the same file and symlinks are rejected.

Use `--policy nfc` when freezing to require strict UTF-8 and normalize each record independently. The manifest records the SHA-256 of original file bytes and a digest over normalized records, lengths and weights. The second digest stays stable when splitting a file between records with identical weights. The manifest itself changes, so restart requires the original file layout.

## Rank selection

The [scratch format](../mergework/spool.py) stores one unsigned little-endian 32-bit count, one weight byte and that many little-endian 16-bit IDs per row. Each rank reads the current generation in blocks. Workers count all adjacent pairs, including overlaps. The coordinator reduces their integer counts in input order. The highest count wins, with lexicographic ID order breaking ties. A replacement only consumes non-overlapping occurrences from left to right.

The scratch spool holds at most two generations. Each is bounded by twice the input byte count plus five bytes per record. The journal records the chosen pair, its count, weighted replacements, changed records and remaining token totals. It is replaced atomically after a completed rank. A paused run writes a journal and withholds the output vocabulary. If no eligible pair remains, the run completes with a smaller vocabulary.

## Recovery and limits

Resume revalidates every rank from the original inputs. A valid checksum alone cannot authorize a different merge. A missing, altered or stale checkpoint fails before publication. A changed worker count is safe. Use a fresh path for a different corpus, base vocabulary or requested size. A process killed without cleanup can leave a private scratch directory. Inspect it only after confirming the writer has stopped. The journal and corpus are sufficient to resume.

The trainer allows 256 shards, 200,000 records, 16 MiB of normalized input, 262,144 bytes per record and 262,144 distinct candidate pairs per rank. It bounds work by the product of bytes plus records and requested new ranks. The default and maximum are 268,435,456 work units. `--work` may lower that limit. The elapsed time budget defaults to 180 seconds and is checked between blocks and ranks. The CLI supports one to four workers. A large single record can exceed a normal block size but still fits the record limit.

## Interpret the profile

The [profile](../mergework/profile.py) reports before and after token totals, UTF-8 or binary bytes per token, single-occurrence token rates, boundary changes and the number of segments that need repair. Weighted totals multiply each path length by its shard weight. Unweighted totals reflect actual cache volume. The first repair is a zero-based index into the original stream. Language-specific repair runs count adjacent changes within that language's ordered subsequence.

The [campaign](../tools/disk_campaign.py) compares the same eight CLDR training shards under single-worker, two-worker, split and resumed execution. It uses nine repetitions of the training inputs to check a larger workload and independently reconstructs every rank and the expected scratch footprint. This repetition tests scaling and deterministic counts. It adds no new examples to the model experiment.
