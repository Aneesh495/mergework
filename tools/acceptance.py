"""Run the fixed protocol through the installed operator commands."""
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from mergework.files import canonical, require
from mergework.vocab import Vocab
from . import browser, plan, probes, normalization, study, native_evidence, disk_campaign, registry_campaign


def cli(*args, reject=False):
    result = subprocess.run([sys.executable, "-m", "mergework", *map(str, args)],
                            text=True, capture_output=True, timeout=180)
    if reject:
        require(result.returncode == 2, "expected rejection")
        return json.loads(result.stderr)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed: {result.stderr}")
    return json.loads(result.stdout)


def training(out, scratch, train):
    shards = []
    for lang in plan.LANG:
        file = scratch / lang
        file.write_bytes(b"\n".join(train[lang])+b"\n")
        shards.append(file)
    before = [f"{w}:{p}" for w, p in zip(plan.OLD, shards)]
    after = [f"{w}:{p}" for w, p in zip(plan.NEW, shards)]
    old, new, uni = [out / (name+".mw") for name in ("old", "new", "unigram")]
    a, b, c = plan.SIZES
    baseline = cli("train", old, *before, "--size", a)
    state = scratch / "state"
    config = ["--size", b, "--base", old, "--state", state]
    pause = cli("train", new, *after, *config, "--stop", a+8)
    require(pause["status"] == "paused", "checkpoint missing")
    wrong = cli("train", new, *before, *config, "--resume", reject=True)
    require(wrong["error"] == "resume", "wrong corpus accepted")
    resumed = cli("train", new, *after, *config, "--resume")
    full = cli("train", scratch/"full", *after, "--size", b, "--base", old)
    require(new.read_bytes() == (scratch/"full").read_bytes() and resumed == full, "restart changed bytes")
    split = []
    for w, path in zip(plan.NEW, shards):
        rows = [row+b"\n" for row in path.read_bytes().split(b"\n")[:-1]]
        for i, part in enumerate((rows[:96], rows[96:])):
            half = scratch / (path.name + str(i))
            half.write_bytes(b"".join(part))
            split.append(f"{w}:{half}")
    same = cli("train", scratch/"split", *split, "--size", b, "--base", old)
    require(same == full and new.read_bytes() == (scratch/"split").read_bytes(), "shard layout changed bytes")
    uni_args = ["--algorithm", "unigram", "--size", c, "--history"]
    uni_state = scratch/"uni.state"
    halted = cli("train", uni, *after, *uni_args, "--state", uni_state, "--stop", 3)
    require(halted["status"] == "paused", "unigram pause")
    unigram = cli("train", uni, *after, *uni_args, "--state", uni_state, "--resume")
    uninterrupted = cli("train", scratch/"uninterrupted", *after, *uni_args)
    require(unigram == uninterrupted and (scratch/"uninterrupted").read_bytes() == uni.read_bytes(),
            "unigram restart mismatch")
    return dict(old=baseline, new=resumed, unigram=unigram, pause=pause, wrong=wrong,
                full=full, split=same, uni_pause=halted, uni_full=uninterrupted)


def experiment(out, scratch, train, test):
    old, new = out/"old.mw", out/"new.mw"
    key = Ed25519PrivateKey.generate()
    private = scratch/"key"
    private.write_bytes(key.private_bytes_raw())
    (out/"public.bin").write_bytes(key.public_key().public_bytes_raw())
    for tag, mix, size in zip(("old", "new", "unigram"), (plan.OLD, plan.NEW, plan.NEW), plan.SIZES):
        shards = [f"{w}:{scratch/lang}" for w, lang in zip(mix, plan.LANG)]
        args = [out/(tag+".mw"), out/(tag+".signed"), *shards]
        parent = ["--base", old] if tag == "new" else []
        cli("attest", *args, *parent, "--key", private, "--size", size)
        cli("verify-vocab", *args, *parent, "--public", out/"public.bin")
    old_train = out/"old.train"
    old_test = out/"old.test"
    for name, rows in (("train", train), ("test", test)):
        path = scratch/name
        path.write_bytes(b"\n".join(plan.flatten(rows))+b"\n")
        cli("cache", old, path, out/("old."+name))
    cli("prune", old, old_train, out/"pruned.json", "--budget", 4096)
    cli("restore", old, out/"pruned.json", scratch/"restored")
    require((scratch/"restored").read_bytes() == old_train.read_bytes(), "prune replay mismatch")
    flags = ["--steps", plan.STEPS, "--seed", plan.SEED]
    logs = {}
    first = out/"initial.model"
    logs["initial"] = cli("fit", old, old_train, first, *flags)
    migrate = ["migrate", old, new, old_train, out/"bundle.json"]
    denied = cli(*migrate, "--mode", "reuse", reject=True)
    require(denied["error"] == "incompatible", "stale cache accepted")
    cli(*migrate, "--checkpoint", first, "--key", private)
    bundle = json.loads((out/"bundle.json").read_bytes())
    (out/"new.train").write_bytes(canonical(bundle["cache"]))
    (out/"expanded.model").write_bytes(bytes.fromhex(bundle["model"]))
    cli("migrate", old, new, old_test, out/"test.json", "--key", private)
    incompatible = ["migrate", old, out/"unigram.mw", old_test, out/"incompatible.json"]
    refused = cli(*incompatible, reject=True)
    require(refused["error"] == "incompatible", "unsafe remap accepted")
    cli(*incompatible, "--mode", "reencode", "--key", private)
    cli("audit", old, out/"unigram.mw", old_test, out/"incompatible.json", out/"public.bin")
    (out/"new.test").write_bytes(canonical(json.loads((out/"test.json").read_bytes())["cache"]))
    for name, source, options in (("bundle", old_train, ["--checkpoint", first]), ("test", old_test, [])):
        cli("audit", old, new, source, out/(name+".json"), out/"public.bin", *options)
    compatible = []
    for tag, vocab, init in (("old", old, first), ("warm", new, out/"expanded.model"),
                             ("cold", new, None)):
        prefix = "old" if tag == "old" else "new"
        checkpoint = out/(tag+".model")
        flags2 = ["--checkpoint", init] if init else []
        fit_flags = ["--steps", 2*plan.STEPS, "--seed", plan.SEED] if tag == "cold" else flags
        logs[tag] = cli("fit", vocab, out/(prefix+".train"), checkpoint, *fit_flags, *flags2)
        evaluation = cli("evaluate", vocab, out/(prefix+".test"), checkpoint)
        generated = [cli("generate", vocab, checkpoint, prompt.encode().hex()) for prompt in plan.PROMPTS]
        compatible.append(dict(tag=tag, evaluation=evaluation, generated=generated))
    rows = json.loads(old_train.read_bytes())["rows"]
    witness = next(row["bytes"] for row, diff in zip(rows, bundle["receipt"]["diffs"])
                   if diff["paths"] and len(row["bytes"]) < 120)
    diff = cli("diff", old, new, witness)
    text = bytes.fromhex(witness).decode()
    spans = [cli("encode", vocab, "--text", text) for vocab in (old, new)]
    return dict(logs=logs, models=compatible, denied=denied, witness=witness, diff=diff, spans=spans, refused=refused)


def run(out):
    from mergework.limits import Guard
    guard = Guard(plan.ROOT)
    guard.check(256*1024*1024)
    out = Path(out).resolve()
    out.parent.mkdir(exist_ok=True)
    require(not out.exists(), "new output directory required")
    train, test = plan.shards()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        scratch = Path(tmp)
        staging = scratch/"evidence"
        staging.mkdir()
        report = dict(version=1, source=plan.source_hash(), commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(), platform=platform.platform(),
            python=platform.python_version(), runtime={name: importlib.metadata.version(name)
                for name in ("numpy", "regex", "cryptography", "tokenizers", "playwright")},
            seed=plan.SEED, steps=plan.STEPS, old_mix=plan.OLD, new_mix=plan.NEW)
        report["training"] = training(staging, scratch, train)
        disk_campaign.capture(cli, staging, scratch, train)
        vocabs = {name: Vocab.unpack((staging/(name+".mw")).read_bytes())
                  for name in ("old", "new", "unigram")}
        report["fuzz"] = probes.fuzz(*vocabs.values())
        profile = staging/"hf.json"
        cli("export", staging/"new.mw", profile)
        cli("import", profile, scratch/"imported")
        require((scratch/"imported").read_bytes() == (staging/"new.mw").read_bytes(),
                "interchange artifact changed")
        report["oracles"] = probes.optimizer_oracles()
        report["metrics"] = {name: {lang: probes.metrics(v, rows) for lang, rows in
                                      (test | plan.SYNTHETIC).items()} for name, v in vocabs.items()}
        from mergework.drift import measure
        domains = plan.domain_rows()
        report["transfer"] = {name: measure(vocabs["old"], vocabs["new"], rows)
                              for name, rows in domains.items()}
        report["limits"] = probes.limits(vocabs["new"], staging)
        guard.check(128*1024*1024)
        report["experiment"] = experiment(staging, scratch, train, test)
        native_evidence.capture(staging, test, report["experiment"]["witness"])
        report["text"] = normalization.capture(cli, staging, scratch)
        report["registry"] = registry_campaign.capture(cli, staging, scratch)
        report["seeds"] = [study.fit(cli, staging, seed) for seed in study.SEEDS]
        report["budget_control"] = study.matched_budget(cli, staging, scratch, test)
        restart = cli("encode", staging/"new.mw", "--hex", report["experiment"]["witness"])
        report["restart"] = dict(path=restart["ids"], decoded=cli("decode", staging/"new.mw", *restart["ids"]))
        require(report["restart"]["decoded"]["hex"] == report["experiment"]["witness"], "restart decode")
        raw = bytes.fromhex(report["experiment"]["witness"])
        input_file, output_file, state = scratch/"byte-input", staging/"stream.json", scratch/"stream.state"
        input_file.write_bytes(raw)
        args = ["stream", staging/"new.mw", input_file, output_file, "--state", state, "--chunk", 3]
        partial = cli(*args, "--pause", 10)
        require(partial["status"] == "paused" and not output_file.exists(), "stream did not pause")
        report["restart"]["stream"] = dict(partial=partial, final=cli(*args, "--resume"))
        text = raw.decode()
        report["browser"] = browser.check(vocabs["old"], vocabs["new"], text, staging/"inspector.png")
        report["resources"] = guard.check()
        report["artifacts"] = {p.name: plan.sha(p.read_bytes()) for p in staging.iterdir()}
        payload = canonical(report)
        (staging/"report.json").write_bytes(payload)
        (staging/"report.sha256").write_text(plan.sha(payload)+"\n")
        staging.rename(out)
    print(json.dumps({x["tag"]: x["evaluation"]["bits_per_byte"] for x in report["experiment"]["models"]}))


if __name__ == "__main__":
    run(sys.argv[1])
