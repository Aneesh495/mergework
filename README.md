# Mergework

A vocabulary update can preserve every byte and still invalidate a token cache. Mergework trains byte BPE and unigram models, finds the affected segments, expands a saved Transformer and checks the resulting paths against the original data.

## Start here

Use CPython 3.14.2 and uv 0.12.17. The CLI and inspector run locally.

```sh
make bootstrap
make test
make demo
.venv/bin/mergework diff .local/demo/old.mw .local/demo/new.mw 7261696e20696e20537061696e
.venv/bin/mergework serve .local/demo/old.mw .local/demo/new.mw
```

Open [the local inspector](http://127.0.0.1:8787/). Select an orange token to see the original byte range, normalized byte range and covering graphemes. The example, `rain in Spain`, changes from seven IDs to three. The two caches decode to the same 13 bytes. The second run of `make demo` needs a fresh output path.

## Native runtime

Use the [standalone Rust executable](docs/native.md) to stream BPE, inspect byte and text spans, or check a saved path against a new vocabulary. The native Linux archive uses the same MWAB v1 files as the Python tools.

## Train and migrate

Every line is a separate byte segment. Weights are positive integers. The commands below use a small training example, separate from the measured experiment.

```sh
mw=.venv/bin/mergework
d=$(mktemp -d)
$mw train "$d/a" 4:corpus/en.txt 1:corpus/ja.txt --size 280
$mw train "$d/b" 1:corpus/en.txt 5:corpus/ja.txt --size 312 --base "$d/a"
$mw cache "$d/a" corpus/ja.txt "$d/input"
$mw fit "$d/a" "$d/input" "$d/checkpoint" --steps 32
$mw migrate "$d/a" "$d/b" "$d/input" "$d/bundle" --checkpoint "$d/checkpoint"
$mw encode "$d/b" --text 'コアラ | 動物 | 顔'
$mw encode "$d/b" --hex ff0080
$mw train "$d/u" 1:corpus/en.txt --algorithm unigram --size 280
$mw migrate "$d/a" "$d/u" "$d/input" "$d/rebuilt" --mode reencode
```

The bundle contains the target cache, the expanded checkpoint as hex and a receipt. Pass `--key` with a 32-byte Ed25519 private key to sign. Verify with `audit` using the trusted public key and original checkpoint. See the [operator walkthrough](docs/operations.md).

## Train from larger shards

[Freeze, train, resume and measure a weighted corpus](docs/shards.md) with `train-shards`. The trainer checks a bounded disk spool and verifies each rank of a resumed job.

See the [signed vocabulary registry](docs/registry.md) for staged activation, verified export and rollback.

## Inspect the change

```sh
$mw drift "$d/a" "$d/b" corpus/ja.txt
$mw cache "$d/a" corpus/ja.txt "$d/annotated" --text
$mw prune "$d/a" "$d/input" "$d/pruned" --budget 1024
$mw restore "$d/a" "$d/pruned" "$d/restored"
cmp "$d/input" "$d/restored"
```

Use `--policy nfc` for strict UTF-8 training. A text cache retains original bytes and normalized offsets. The byte profile accepts arbitrary bytes even for an NFC vocabulary. See [migration workflows](docs/migrations.md).

## Experiment

The fixed protocol fits on 1,536 CLDR annotation records and evaluates on 512 held-out records across eight languages. The update adds 64 entries to a 320-entry BPE vocabulary and shifts the language mix. A causal Transformer trains for 3,072 steps per arm, including the initial checkpoint. Compare held-out bits per byte, including the cost of the end token. The [release notes](https://github.com/Aneesh495/mergework/releases) give the measured results and the [corpus notice](corpus/README.md) describes the data.

```sh
make acceptance
make verify
```

Acceptance requires Rust 1.88.0 and Chrome on macOS or the browser specified by `MERGEWORK_CHROME`. The verifier checks source and input hashes, replays the training and generations, checks signed migrations and rejects altered evidence. The run needs a fresh `.local/evidence` directory. To check downloaded evidence, extract `evidence.tar.gz` and run `.venv/bin/python -m tools.verify evidence` from the matching checkout.

[Data contracts](docs/contracts.md) · [Operator guide](docs/operations.md) · [Methods and limits](docs/methods.md) · [Decisions](docs/decisions.md) · [Diagrams](docs/diagrams.md)

This preview covers bounded local experiments on short labels and synthetic fixtures. The flagship source threshold remains open. The model has one attention block. The campaign uses three seeds, a same-size vocabulary control and separate locale and code transfer sets. The data license is Unicode-3.0. The code is MIT.
