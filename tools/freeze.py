"""Refresh the licensed shards from the pinned CLDR revision."""
import hashlib
import json
from pathlib import Path
from subprocess import check_output
from xml.etree import ElementTree

REVISION = "11299982335beb974c1c63c45265184e759c0f41"
URL = f"https://raw.githubusercontent.com/unicode-org/cldr/{REVISION}/"
LANGUAGES = ("en", "es", "fr", "de", "ar", "ja", "hi", "zh")
ROOT = Path("corpus")


def get(path):
    return check_output(["curl", "-fsSL", "--max-time", "25", "--max-filesize", "2000000", URL + path])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    manifest = dict(version=1, source=URL, license="Unicode-3.0", shards={})
    notice = get("LICENSE")
    (ROOT / "LICENSE").write_bytes(notice)
    manifest["notice"] = sha(notice)
    for lang in LANGUAGES:
        path = f"common/annotations/{lang}.xml"
        raw = get(path)
        rows = [e.text for e in ElementTree.fromstring(raw).find("annotations")
                if e.text and e.text != "↑↑↑" and e.get("draft") is None]
        unique = list(dict.fromkeys(rows))
        selected = sorted(unique, key=lambda s: sha(s.encode()))[:256]
        if len(selected) != 256 or any("\n" in s or "\r" in s for s in selected):
            raise ValueError(lang)
        shard = ("\n".join(selected) + "\n").encode()
        (ROOT / (lang + ".txt")).write_bytes(shard)
        manifest["shards"][lang] = dict(xml=sha(raw), text=sha(shard), train=192, heldout=64)
    (ROOT / "freeze.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
