# Operator guide

## Restart

Train in a private scratch directory. A checkpoint includes the source fingerprint, starting vocabulary, requested size and latest completed rank. The checkpoint is replaced atomically. Stop after eight learned ranks, then resume with the same ordered records and weights.

```sh
mw=.venv/bin/mergework
d=$(mktemp -d)
$mw train "$d/model" 2:corpus/en.txt --size 300 --state "$d/state" --stop 268
$mw train "$d/model" 2:corpus/en.txt --size 300 --state "$d/state" --resume
```

If the job dies before the first checkpoint, start again with an unused state path. If a checkpoint or output fails validation, keep it for inspection and start with fresh names. Run a single writer per checkpoint. Completed outputs use exclusive creation. On a failed multi-file demo, use a new directory.

## Signed bundle

```sh
mw=.venv/bin/mergework
d=$(mktemp -d)
$mw demo "$d/demo"
```

From the repository root, use the following commands with `d` set to the directory above. Keep the private key outside the published bundle.

```sh
.venv/bin/python - "$d" <<'PY'
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import sys
root = Path(sys.argv[1])
key = Ed25519PrivateKey.generate()
(root/"key").write_bytes(key.private_bytes_raw())
(root/"public").write_bytes(key.public_key().public_bytes_raw())
PY
$mw migrate "$d/demo/old.mw" "$d/demo/new.mw" "$d/demo/old.cache" "$d/result" --key "$d/key" --checkpoint "$d/demo/old.model"
$mw audit "$d/demo/old.mw" "$d/demo/new.mw" "$d/demo/old.cache" "$d/result" "$d/public" --checkpoint "$d/demo/old.model"
```

A signature verifies the exact canonical receipt. The audit also replays the record paths and checks every preserved tensor and new row. Trust the public key through an independent channel. A key carried by the same untrusted bundle cannot establish who signed it.

## Budget and recovery

Use `plan` with a calibration file disjoint from training. The planner selects the smallest prefix attaining the best token count inside the embedding and repair budgets. Calibration counts are record counts, including duplicates. No feasible prefix returns a budget error.

```sh
$mw plan "$d/demo/old.mw" "$d/planned" corpus/ar.txt 1:corpus/en.txt --size 280 --tokens 50000 --repairs 256 --embedding-bytes 3264
```

Files are capped at 16 MiB. Each corpus supports up to 8,192 records and 512 KiB. BPE bounds the rank-by-byte product. Unigram limits the corpus to 128 KiB. Model calls allow 384 positions and up to 4,096 steps per fit. The inspector listens on IPv4 loopback. Stop it with Ctrl-C. CLI errors exit with status 2. Interrupted commands return 130.

## Release

The workflow builds the wheel and zipapp, checks both in a clean environment and stages a draft only after replay. Download `requirements.lock` and either executable or wheel. From a fresh venv with pinned Python, run `uv pip sync --require-hashes requirements.lock`, then `python mergework.pyz demo example` or install the wheel with `uv pip install --no-deps *.whl`. Compare each downloaded file with `SHA256SUMS` before use.
