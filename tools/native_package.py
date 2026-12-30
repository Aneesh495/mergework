"""Assemble a native binary with dependency notices and exercise the packed copy."""
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from mergework.files import parse, require
from . import check_native, plan

ARCHIVE = "mw-native-linux-x86_64.tar.gz"


def notices(archive):
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--manifest-path", "native/Cargo.toml", "--locked", "--format-version", "1"],
        timeout=60))
    items = []
    for item in sorted(metadata["packages"], key=lambda row: row["name"]):
        if not item["source"]:
            continue
        origin = Path(item["manifest_path"]).parent
        name = item["name"] + "-" + item["version"]
        items.append(f"{name}  {item['license']}  {item['repository']}")
        for path in sorted(origin.iterdir()):
            if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYRIGHT", "NOTICE")):
                archive.add(path, arcname=f"licenses/{name}/{path.name}")
    return "\n".join(items) + "\n"


def build(out, data):
    binary = check_native.BIN
    trace = parse((data/"native.json").read_bytes())
    require(plan.sha(binary.read_bytes()) == trace["executable"], "native build mismatch")
    package = out/ARCHIVE
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        with tarfile.open(package, "w:gz") as archive:
            archive.add(binary, arcname="mw-native")
            archive.add("LICENSE", arcname="LICENSE")
            archive.add("corpus/LICENSE", arcname="licenses/Unicode-3.0")
            references = temp/"dependencies.txt"
            references.write_text(notices(archive))
            archive.add(references, arcname="dependencies.txt")
        with tarfile.open(package, "r:gz") as archive:
            archive.extractall(temp, filter="data")
        copied = temp/"mw-native"
        require(plan.sha(copied.read_bytes()) == trace["executable"], "extracted binary mismatch")
        vocab = (data/"new.mw").resolve()
        raw = b"\xff\x00\x80abcd"
        encoded = subprocess.check_output([copied, "stream", vocab, "1"], cwd=temp, input=raw, timeout=20)
        decoded = subprocess.check_output([copied, "decode", vocab], cwd=temp, input=encoded, timeout=20)
        require(decoded == raw, "packaged roundtrip failed")
        invalid = subprocess.run([copied, "decode", vocab], cwd=temp, input=b"[256]",
                                 capture_output=True, timeout=20)
        require(invalid.returncode == 2 and not invalid.stdout, "packaged special handling")
    return package
