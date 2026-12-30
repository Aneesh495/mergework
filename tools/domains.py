"""Freeze a second domain for each language and separate Python sources."""
from pathlib import Path
import json
import subprocess
from xml.etree import ElementTree

from .freeze import LANGUAGES, URL, get, sha

PYTHON = "https://raw.githubusercontent.com/python/cpython/df793163d5821791d4e7caf88885a2c11a107986/"
PATHS = ("Lib/heapq.py", "Lib/functools.py", "Lib/textwrap.py", "Lib/fractions.py")
ROOT = Path("corpus/domain")


def fetch(path):
    return subprocess.check_output(["curl", "-fsSL", "--max-time", "25", "--max-filesize",
                                    "2000000", PYTHON + path])


def build():
    ROOT.mkdir(exist_ok=True)
    notice = fetch("LICENSE")
    (ROOT/"PSF-LICENSE").write_bytes(notice)
    manifest = dict(version=1, python=PYTHON, cldr=URL, notice=sha(notice), shards={})
    for lang in LANGUAGES:
        path = f"common/main/{lang}.xml"
        blob = get(path)
        tree = ElementTree.fromstring(blob)
        rows = set()
        for section in ("localeDisplayNames", "dates", "numbers", "units"):
            for element in tree.find(section).iter():
                if element.text and element.get("draft") is None:
                    value = element.text.strip()
                    if value and len(value.encode()) < 256 and "\r" not in value and "\n" not in value:
                        if "↑↑↑" not in value and "∅∅∅" not in value:
                            rows.add(value)
        selected = sorted(rows, key=lambda s: sha(s.encode()))[:256]
        if len(selected) != 256:
            raise ValueError(lang)
        data = ("\n".join(selected) + "\n").encode()
        (ROOT / (lang + ".txt")).write_bytes(data)
        manifest["shards"][lang] = dict(source=path, original=sha(blob), extracted=sha(data), records=256)
    for path in PATHS:
        blob = fetch(path)
        rows = [line for line in blob.split(b"\n") if line.strip() and len(line) <= 256][:256]
        if len(rows) != 256:
            raise ValueError(path)
        data = b"\n".join(rows) + b"\n"
        name = Path(path).stem
        (ROOT / (name + ".txt")).write_bytes(data)
        manifest["shards"][name] = dict(source=path, original=sha(blob), extracted=sha(data), records=256)
    (ROOT/"freeze.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    build()
