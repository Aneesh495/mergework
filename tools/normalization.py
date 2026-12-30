"""Independent signed proofs for UTF-8 caches, including cross-policy repairs."""
from mergework import audit
from mergework.files import canonical, parse, require
from mergework.vocab import Vocab

RECORDS = ["e\u0301", "é", "👩🏽‍💻", "가", "", "e\u0301", "<eos>", "क्‍ष", "a\u0301b"]
FILES = ("text.source", "text.nfc", "text.append", "text.bundle", "text.repair")


def capture(cli, out, scratch):
    data = scratch/"utf8"
    data.write_bytes(("\n".join(RECORDS)+"\n").encode())
    initial, extended = out/"text.nfc", out/"text.append"
    old = out/"old.mw"
    source = out/"text.source"
    cli("train", initial, f"1:{data}", "--size", 262, "--policy", "nfc")
    cli("train", extended, f"2:{data}", "--size", 266, "--base", initial)
    cli("cache", old, data, source, "--text")
    args = ["migrate", old, initial, source, out/"text.bundle", "--key", scratch/"key"]
    denied = cli(*args, reject=True)
    require(denied["error"] == "incompatible", "unsafe normalization migration")
    cli(*args, "--mode", "reencode")
    cli("audit", old, initial, source, out/"text.bundle", out/"public.bin")
    target = scratch/"normalized.cache"
    target.write_bytes(canonical(parse((out/"text.bundle").read_bytes())["cache"]))
    cli("migrate", initial, extended, target, out/"text.repair", "--key", scratch/"key")
    cli("audit", initial, extended, target, out/"text.repair", out/"public.bin")
    return dict(denied=denied, records=len(RECORDS))


def verify(files, old, record):
    a, b = [Vocab.unpack(files[n]) for n in ("text.nfc", "text.append")]
    require(record["denied"]["error"] == "incompatible" and record["records"] == len(RECORDS),
            "normalization evidence")
    source = files["text.source"]
    require([r["bytes"] for r in parse(source)["rows"]] == [s.encode().hex() for s in RECORDS],
            "text source records")
    first = parse(files["text.bundle"])
    second = parse(files["text.repair"])
    audit.check_bundle(old, a, source, first, files["public.bin"])
    audit.check_bundle(a, b, canonical(first["cache"]), second, files["public.bin"])
    require(first["receipt"]["mode"] == "reencode" and second["receipt"]["append_only"] is True,
            "text modes")
    require(any(d["normalization_changed"] for d in first["receipt"]["diffs"]) and
            any(d["reusable"] for d in second["receipt"]["diffs"]) and
            any(not d["reusable"] for d in second["receipt"]["diffs"]), "missing text witness")
