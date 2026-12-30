# Vocabulary registry

The [registry](../mergework/registry.py) tracks signed vocabulary versions in one bounded snapshot. Registering a child stages it. Activation changes the active ID. Rollback records a new event pointing to the previous active ID. Historical versions remain available for replay.

## Operators

Use the demo and key setup in the [operator guide](operations.md). Keep the public key and last trusted head separately from the registry. Each command returns JSON. The script below extracts the head for the next mutation. Use trusted checkpoints when switching between machines.

```sh
mw=.venv/bin/mergework
r="$d/registry"
head_of() { python3 -c 'import json,sys; print(json.load(sys.stdin)["head"])'; }
id_of() { python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"; }
old=$(id_of "$d/demo/old.mw")
new=$(id_of "$d/demo/new.mw")
head=$($mw registry init "$r" "$d/demo/old.mw" --key "$d/key" --public "$d/public" | head_of)
head=$($mw registry register "$r" "$d/demo/new.mw" --key "$d/key" --public "$d/public" \
  --parent "$old" --expected "$head" | head_of)
head=$($mw registry activate "$r" "$new" --key "$d/key" --public "$d/public" --expected "$head" | head_of)
$mw registry export "$r" "$d/active.mw" --expected "$head" --public "$d/public"
cmp "$d/demo/new.mw" "$d/active.mw"
$mw registry rollback "$r" --expected "$head" --key "$d/key" --public "$d/public"
```

## Contract

A registry holds up to 128 vocabularies and 512 events within a 16 MiB file. Each event covers its index, predecessor digest, action, parent, target and migration mode. Event signatures and vocabulary fingerprints are checked before publishing each change. Concurrent writers must supply the current head and obtain the directory lock. A stale head is rejected. A reader verifies the signed chain and may require a known head to detect restoration of an older valid snapshot.

The default append mode permits only a BPE rank extension with the same normalization policy. Use `--mode reencode` on both registration and activation to change policies or algorithms. Activation requires a direct child of the active version. Rollback only follows a previous activation. The registry selects a vocabulary. Cache and model migration still require an explicit [migration workflow](migrations.md).
