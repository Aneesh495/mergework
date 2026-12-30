# Migration walkthroughs

## Recover a partially merged byte stream

The [stream command](../mergework/stream.py) checks the source hash and replays the prefix before trusting the pending ranks. Use a fresh directory and an old or new BPE vocabulary from the demo.

```sh
mw=.venv/bin/mergework
d=$(mktemp -d)
$mw demo "$d/demo"
printf 'rain in Spain' > "$d/raw"
$mw stream "$d/demo/new.mw" "$d/raw" "$d/final" --state "$d/state" --pause 3
$mw stream "$d/demo/new.mw" "$d/raw" "$d/final" --state "$d/state" --resume
```

## Check normalized text

The [text cache](../mergework/textcache.py) retains raw UTF-8. If normalization changes the byte domain, the receipt carries both paths and leaves the shared offset comparison empty. Verify with [the independent audit](../mergework/audit.py).

```sh
printf 'e\314\201\n' > "$d/unicode"
$mw train "$d/nfc" 1:"$d/unicode" --policy nfc --size 261
$mw cache "$d/demo/old.mw" "$d/unicode" "$d/input" --text
$mw migrate "$d/demo/old.mw" "$d/nfc" "$d/input" "$d/target" --mode reencode
```

## Check the training corpus

The [lineage verifier](../mergework/lineage.py) refits a vocabulary from its weighted shards. Follow the [key setup](operations.md) first. Supply the parent with `--base` when verifying an extension.

```sh
$mw train "$d/model" 2:corpus/ar.txt --size 300
$mw attest "$d/model" "$d/signed" 2:corpus/ar.txt --size 300 --key "$d/key"
$mw verify-vocab "$d/model" "$d/signed" 2:corpus/ar.txt --public "$d/public"
```

## Bound cache storage

The [pruner](../mergework/prune.py) charges canonical ID-list bytes against the budget. Raw records and the index have separate overhead. It preserves duplicates and order, then checks restoration against the original cache hash.

```sh
$mw prune "$d/demo/old.mw" "$d/demo/old.cache" "$d/short" --budget 16
$mw restore "$d/demo/old.mw" "$d/short" "$d/recovered"
cmp "$d/demo/old.cache" "$d/recovered"
```

## Continue unigram training

Use `--stop` for the completed EM iteration number in the unigram trainer. For BPE it specifies a vocabulary size. [Unigram recovery](../mergework/unigram.py) validates the saved likelihoods and weights by replaying the prefix before continuing.

```sh
$mw train "$d/uni" 1:corpus/ja.txt --algorithm unigram --size 280 --state "$d/em" --stop 3
$mw train "$d/uni" 1:corpus/ja.txt --algorithm unigram --size 280 --state "$d/em" --resume --history
```
