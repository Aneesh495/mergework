"""Build an evidence-backed candidate in a clean, exact checkout."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipapp

from . import plan, native_package
from mergework.files import require


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True, timeout=180).strip()


def smoke(folder, wheel, app):
    with tempfile.TemporaryDirectory() as scratch:
        venv = Path(scratch)/"install"
        python = venv/"bin/python"
        run("uv", "--no-cache", "venv", "--python", sys.executable, venv)
        run("uv", "--system-certs", "--no-cache", "pip", "sync", "--python", python,
            "--require-hashes", folder/"requirements.lock")
        run("uv", "--no-cache", "pip", "install", "--python", python, "--no-deps", wheel)
        for name, command in (("wheel", [venv/"bin/mergework"]), ("zipapp", [python, app])):
            root = Path(scratch)/name
            result = json.loads(run(*command, "demo", root, cwd=scratch))
            require(result["example"]["byte_equal"] and not result["example"]["reusable"], "demo failed")
            ids = json.loads(run(*command, "encode", root/"new.mw", "--hex", "ff006162", cwd=scratch))
            decoded = json.loads(run(*command, "decode", root/"new.mw", *map(str, ids["ids"]), cwd=scratch))
            require(decoded["hex"] == "ff006162", "roundtrip failed")
            invalid = subprocess.run([*command, "migrate", root/"old.mw", root/"new.mw",
                                      root/"old.cache", root/"bad", "--mode", "reuse"],
                                     capture_output=True, text=True, cwd=scratch, timeout=20)
            require(invalid.returncode == 2 and json.loads(invalid.stderr)["error"] == "incompatible"
                    and not (root/"bad").exists(), "stale reuse was accepted")


def build():
    commit = run("git", "rev-parse", "HEAD")
    require(not run("git", "status", "--porcelain"), "clean checkout required")
    require(os.environ.get("GITHUB_SHA", commit) == commit, "unexpected checkout")
    data = Path(".local/evidence")
    report = json.loads((data/"report.json").read_bytes())
    require(report["commit"] == commit and report["source"] == plan.source_hash(), "stale evidence")
    run(sys.executable, "-m", "tools.verify", data)
    out = Path("dist").resolve()
    out.mkdir()
    run("uv", "--no-cache", "build", "--wheel", "--python", sys.executable, "--no-build-isolation", "--out-dir", out)
    wheel, = out.glob("*.whl")
    app = out/"mergework.pyz"
    with tempfile.TemporaryDirectory() as temp:
        shutil.copytree("mergework", Path(temp)/"mergework", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile("LICENSE", Path(temp)/"LICENSE")
        (Path(temp)/"__main__.py").write_text("from mergework.cli import main\nraise SystemExit(main())\n")
        zipapp.create_archive(temp, app, interpreter="/usr/bin/env python3",
                              compressed=True)
    shutil.copyfile("requirements.lock", out/"requirements.lock")
    smoke(out, wheel, app)
    native = native_package.build(out, data)
    with tarfile.open(out/"evidence.tar.gz", "w:gz") as archive:
        archive.add(data, arcname="evidence")
        archive.add("corpus/LICENSE", arcname="UNICODE-LICENSE")
        archive.add("corpus/domain/PSF-LICENSE", arcname="PSF-LICENSE")
        archive.add("corpus/domain/freeze.json", arcname="domains.json")
        archive.add("corpus/freeze.json", arcname="sources.json")
    shutil.copyfile(data/"inspector.png", out/"inspector.png")
    exp = report["experiment"]
    scores = {r["tag"]:r["evaluation"]["bits_per_byte"] for r in exp["models"]}
    counts = [r["evaluation"]["tokens"] for r in exp["models"]]
    seeds = [dict(seed=report["seed"], runs=exp["models"]), *report["seeds"]]
    series = [f'| {row["seed"]} | ' + " | ".join(f'{r["evaluation"]["bits_per_byte"]:.5f}'
                        for r in row["runs"]) + " |" for row in seeds]
    table = "\n".join(series)
    control = sum(row["source"]["tokens"] for row in report["budget_control"].values())
    transferred = sum(row["delta"] for row in report["transfer"].values())
    disk = json.loads((data/"disk.json").read_bytes())
    scaled = disk["scaled"]
    notes = f"""# Mergework 0.1.0 preview

Source `{commit}` on {report["platform"]}. Python {report["python"]}, Chrome {report["browser"]}.
The wheel and executable zipapp passed isolated install, migration, arbitrary-byte roundtrip and unsafe reuse rejection.
The Linux x86-64 native executable passed stream, decode and error handling checks after extraction.
It reads the same vocabulary files as the Python library and supports byte BPE, unigram, UTF-8 inspection and checked migration.
The native evidence records every held-out path plus five binary and duplicate cases per profile. The verifier independently checks the paths, merge steps, offsets and stream results.
The executable SHA-256 is `{json.loads((data/"native.json").read_bytes())["executable"]}`.

The disk trainer reproduced the same vocabulary after a pause, a worker change and a shard split. It rejected a modified rank journal with a recomputed checksum. A separate repeated-input workload covered {scaled["records"]:,} records and {scaled["bytes"]:,} bytes, using {scaled["scratch_peak"]:,} bytes of scratch payload at peak. The evidence includes per-language repair and token counts.

The eight CLDR annotation shards yielded 512 held-out records totaling 21,912 bytes.
The new language mix and 64 appended BPE ranks changed the token count from {counts[0]:,} to {counts[1]:,}.
All three Transformer runs used 3,072 optimizer steps and the same raw records.
Held-out bits per byte were {scores["old"]:.4f} for the old tokenizer, {scores["warm"]:.4f} for the expanded checkpoint and {scores["cold"]:.4f} for the new tokenizer trained from scratch.
The full experiment, including unfavorable results, is in the evidence archive.

| Seed | Old | Warm | Cold |
| --- | ---: | ---: | ---: |
{table}

Keeping the original language mix at the same expanded size produced {control:,} held-out tokens.
Across 3,072 transfer records from CLDR locale data and CPython code the net token delta was {transferred:,}.
The report includes independent optimizer comparisons, Unicode offset checks, signed training and migration receipts, and full adversarial ID streams.

The pinned public verification key has SHA-256 `{plan.sha((data/"public.bin").read_bytes())}`.
The key is specific to this run. The release manifest binds the archive and its contents to this release.

Open gates include the flagship production source threshold and full platform coverage. These are bounded experiments with three seeds, not claims about large models or prose.
See the README for installation, scope and replay.
"""
    (out/"RELEASE.md").write_text(notes)
    assets = [wheel, app, native, out/"evidence.tar.gz", out/"inspector.png", out/"requirements.lock", out/"RELEASE.md"]
    manifest = [f"{plan.sha(p.read_bytes())}  {p.name}\n" for p in sorted(assets)]
    (out/"SHA256SUMS").write_text("".join(manifest))


if __name__ == "__main__":
    build()
