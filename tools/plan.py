"""Frozen acceptance protocol shared by the runner and independent checker."""
import json
from pathlib import Path
from hashlib import sha256

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "corpus"
LANG = ("en", "es", "de", "fr", "ja", "ar", "zh", "hi")
OLD = (4, 4, 4, 4, 1, 1, 1, 1)
NEW = (1, 1, 1, 1, 6, 6, 6, 6)
SIZES = (320, 384, 320)
STEPS = 1536
SEED = 1729
PROMPTS = ("rain", "星", "مرحبا", "पानी")
ADVERSARIAL = {"unary": b"a"*262144, "alternating": b"ab"*131072,
               "unicode": "👩‍💻".encode()*23831, "whitespace": b" \t\r\n"*65536}
SYNTHETIC = {"code": [f"for i in range({n}): total += i * i".encode() for n in range(64)],
             "formula": [f"∫₀^{n} x² dx = {n}³/3".encode() for n in range(64)],
             "spacing": [b"\t" * n + b"\r\n   " for n in range(64)]}


def sha(data):
    return sha256(data).hexdigest()


def shards():
    freeze = json.loads((DATA/"freeze.json").read_bytes())
    if sha((DATA/"LICENSE").read_bytes()) != freeze["notice"]:
        raise ValueError("license mismatch")
    train, test = {}, {}
    for lang in LANG:
        raw = (DATA / (lang + ".txt")).read_bytes()
        rows = raw.split(b"\n")[:-1]
        if sha(raw) != freeze["shards"][lang]["text"] or len(rows) != 256 or len(set(rows)) != 256:
            raise ValueError("bad corpus shard " + lang)
        train[lang], test[lang] = rows[:192], rows[192:]
    return train, test


def flatten(shards):
    return [raw for lang in LANG for raw in shards[lang]]


def source_hash():
    paths = [p for d in ("mergework", "tools", "tests", "corpus") for p in (ROOT / d).iterdir()
             if p.is_file() and p.suffix not in (".pyc", ".DS_Store")]
    paths.extend(ROOT / f for f in ("requirements.lock", "pyproject.toml", "Makefile", ".python-version"))
    return {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in sorted(paths)}
