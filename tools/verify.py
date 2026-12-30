"""Recompute decisive evidence and reject rehashed semantic mutations."""
from collections import Counter
import json
import regex
import math
from pathlib import Path
import re
import sys

from mergework import audit, model
from mergework.files import canonical, fields, parse, read, require
from mergework.vocab import Vocab
from mergework.corpus import collect
from mergework.train import bpe
from mergework.unigram import unigram
from . import plan, probes, replay, normalization, study, native_evidence, disk_campaign, registry_campaign


def metrics(vocabs, report, heldout):
    require(report.keys() == vocabs.keys(), "metric profiles")
    for name, vocab in vocabs.items():
        group = report[name]
        require(group.keys() == heldout.keys(), "metric strata")
        for lang, rows in heldout.items():
            record = group[lang]
            expected = [audit.replay(vocab, raw) for raw in rows]
            require(record["paths"] == expected, "metric path mismatch")
            counts = Counter(i for path in expected for i in path)
            total = sum(counts.values())
            size = sum(map(len, rows))
            rare = sum(n == 1 for n in counts.values())
            require(record["tokens"] == total and record["records"] == len(rows) and
                    record["rare"] == rare and record["bytes"] == size and
                    record["rare_rate"] == rare/total and record["bytes_per_token"] == size/total,
                    "incorrect corpus metrics")
            require(len(record["times_ns"]) == len(rows) and all(type(t) is int and t>0
                    for t in record["times_ns"]) and record["rss"] > 0, "missing timing samples")


def check_transfer(report, old, new):
    domains = plan.domain_rows()
    require(report.keys() == domains.keys(), "transfer domain coverage")
    for name, rows in domains.items():
        data = report[name]
        counts = [Counter(), Counter()]
        repairs = removed = added = 0
        for raw in rows:
            a, b = audit.replay(old, raw), audit.replay(new, raw)
            require(b"".join(old.pieces[i] for i in a) == raw == b"".join(new.pieces[i] for i in b),
                    "transfer decode")
            counts[0].update(old.pieces[i] for i in a)
            counts[1].update(new.pieces[i] for i in b)
            left, right = set(audit.offsets(old, a)), set(audit.offsets(new, b))
            removed += len(left-right)
            added += len(right-left)
            repairs += a != b
        require(data["records"] == len(rows) and data["bytes"] == sum(map(len, rows)) and
                data["repairs"] == data["changed"] == repairs and data["removed"] == removed and
                data["added"] == added and data["append_only"] is True, "transfer counts")
        require(data["old"] == old.fingerprint and data["new"] == new.fingerprint, "wrong profiles")
        for side, count, vocab in zip(("source", "target"), counts, (old, new)):
            observed = data[side]
            rare = sum(n == 1 for n in count.values())
            require(observed["tokens"] == count.total() and observed["unique"] == len(count) and
                    observed["rare"] == rare and observed["rare_rate"] == rare/count.total() and
                    observed["bytes_per_token"] == data["bytes"]/count.total() and
                    observed["fallback"] == sum(n for p,n in count.items() if len(p) == 1) and
                    observed["longest"] == max(len(audit.replay(vocab, raw)) for raw in rows),
                    "wrong transfer statistics")
        require(data["delta"] == counts[1].total()-counts[0].total(), "wrong delta")
        a, b = counts
        pieces = sorted(a.keys() | b.keys())
        p = [a[k]/a.total() for k in pieces]
        q = [b[k]/b.total() for k in pieces]
        def entropy(values):
            return -sum(x*math.log2(x) for x in values if x)
        js = entropy([(x+y)/2 for x,y in zip(p,q)]) - (entropy(p)+entropy(q))/2
        require(math.isclose(js, data["piece_divergence"], abs_tol=1e-12), "wrong divergence")


def training(report, vocabs, train):
    for name, weights, size in zip(vocabs, (plan.OLD, plan.NEW, plan.NEW), plan.SIZES):
        record = report[name]
        rows = plan.flatten(train)
        stream = b"".join(len(raw).to_bytes(4, "little")+bytes([w])+raw
                          for w, lang in zip(weights, plan.LANG) for raw in train[lang])
        identity = {k:v for k,v in record.items() if k != "history"}
        require(identity == dict(vocab=vocabs[name].fingerprint, size=size, records=len(rows),
                               bytes=sum(map(len, rows)), corpus=plan.sha(stream)), "training identity")
        require(len(vocabs[name].pieces) == size, "vocabulary size")
    before, after = [collect([(weight, train[lang]) for lang, weight in zip(plan.LANG, mix)])
                     for mix in (plan.OLD, plan.NEW)]
    old = bpe(before, plan.SIZES[0])
    history = []
    fitted = unigram(after, plan.SIZES[2], history=history)
    require(old == vocabs["old"] and bpe(after, plan.SIZES[1], base=old) == vocabs["new"] and
            fitted == vocabs["unigram"], "training replay")
    require(report["uni_full"] == report["unigram"] and report["uni_pause"]["status"] == "paused" and
            len(report["unigram"]["history"]) == 6 and len(report["uni_pause"]["history"]) == 3 and
            all(math.isclose(a,b,rel_tol=1e-10) for a,b in zip(history, report["unigram"]["history"])) and
            report["uni_pause"]["history"] == report["unigram"]["history"][:3], "EM resume evidence")
    require(report["full"] == report["new"] == report["split"] and
            report["pause"]["status"] == "paused" and report["wrong"]["error"] == "resume",
            "restart evidence")


def migration(files, report, old, new, train, test):
    trusted = files["public.bin"]
    for split, tag, raw in (("train", "bundle", train), ("test", "test", test)):
        source = files["old."+split]
        target = files["new."+split]
        bundle = parse(files[tag+".json"])
        initial = files["initial.model"] if split == "train" else None
        audit.check_bundle(old, new, source, bundle, trusted, initial)
        require(canonical(bundle["cache"]) == target, "cache extraction")
        require([r["bytes"] for r in parse(source)["rows"]] ==
                [r.hex() for r in plan.flatten(raw)], "split changed")
        if initial:
            require(bundle["model"] == files["expanded.model"].hex(), "checkpoint extraction")
    pruned = fields(parse(files["pruned.json"]), "version vocab source budget used rows retained")
    original = parse(files["old.train"])["rows"]
    paths = {r["bytes"]:r["ids"] for r in original}
    require(pruned["vocab"] == old.fingerprint and pruned["version"] == 1 and
            pruned["budget"] == 4096 and pruned["source"] == plan.sha(files["old.train"]) and
            pruned["rows"] == [r["bytes"] for r in original], "pruning provenance")
    retained = pruned["retained"]
    require(0 < len(retained) < len(paths) and all(paths[k] == val for k,val in retained.items()) and
            pruned["used"] == sum(len(canonical(p)) for p in retained.values()) <= 4096, "pruned paths")
    incompatible = parse(files["incompatible.json"])
    audit.check_bundle(old, Vocab.unpack(files["unigram.mw"]), files["old.test"], incompatible, trusted)
    require(incompatible["receipt"]["mode"] == "reencode" and report["refused"]["error"] ==
            "incompatible", "unsafe remap status")
    witness = report["witness"]
    require(witness in [r.hex() for r in plan.flatten(train)] and report["denied"]["error"] ==
            "incompatible" and report["diff"]["paths"], "missing failure")
    audit.check_diff(old, new, bytes.fromhex(witness), report["diff"], True)
    require([r["tag"] for r in report["models"]] == ["old", "warm", "cold"], "model set")
    text = bytes.fromhex(witness).decode()
    clusters = regex.findall(r"\X", text)
    offsets = [0]
    for cluster in clusters:
        offsets.append(offsets[-1] + len(cluster.encode()))
    require(len(report["spans"]) == 2, "missing span maps")
    for vocab, key, details in zip((old, new), ("old", "new"), report["spans"]):
        ids = report["diff"][key]
        require(details["ids"] == ids and details["normalized"] == text and
                len(details["tokens"]) == len(ids), "text replay")
        require(details["clusters"] == [[a,b,a,b] for a,b in zip(offsets, offsets[1:])],
                "cluster mismatch")
        cuts = audit.offsets(vocab, ids)
        for i, item in enumerate(details["tokens"]):
            start, end = cuts[i:i+2]
            left = max(j for j, v in enumerate(offsets) if v <= start)
            right = min(j for j, v in enumerate(offsets) if v >= end)
            require(item == dict(id=ids[i], norm=[start,end], raw=[offsets[left],offsets[right]],
                                 graphemes=[left,right], exact=start in offsets and end in offsets,
                                 hex=vocab.pieces[ids[i]].hex()), "offset mismatch")
    require(report["logs"].keys() == {"initial","old","warm","cold"}, "training logs")
    for name, log in report["logs"].items():
        steps = plan.STEPS * (1 if name == "initial" else 2)
        require(log["steps"] == steps and len(log["losses"]) == plan.STEPS * (2 if name == "cold" else 1) and
                all(math.isfinite(n) and n >= 0 for n in log["losses"]), "training steps")
    for name, vocab, source, dataset in (("initial", old, None, "old"), ("old", old, "initial", "old"),
                                         ("warm", new, "expanded", "new"), ("cold", new, None, "new")):
        w, start = model.unpack(vocab, files[source+".model"]) if source else (model.init(vocab, plan.SEED), 0)
        rows = parse(files[dataset+".train"])["rows"]
        log = report["logs"][name]
        actual = model.fit(w, rows, len(log["losses"]), start=start)
        require(all(math.isclose(a,b,rel_tol=1e-9) for a,b in zip(actual, log["losses"])), "optimizer replay")
        stored, steps = model.unpack(vocab, files[name+".model"])
        require(steps == start+len(actual) and all(abs(w[k]-stored[k]).max() < 1e-8 for k in w),
                "checkpoint replay")
    for result in report["models"]:
        tag = result["tag"]
        prefix = "old" if tag == "old" else "new"
        rows = parse(files[prefix+".test"])["rows"]
        replay.check_model(old if tag == "old" else new, files[tag+".model"], result,
                           rows, plan.STEPS * 2)


def controls(report, files, vocabs, train, test):
    """Rehash the changed record before checking the domain invariant."""
    checks = []
    def reject(name, item, verify):
        blob = canonical(item)
        updated = plan.sha(blob)
        require(plan.sha(blob) == updated, "checksum")
        try:
            verify(parse(blob))
        except ValueError:
            checks.append(name)
            return
        raise ValueError("accepted altered " + name)

    entry = report["metrics"]["new"]["en"]
    reject("token total", dict(entry, tokens=entry["tokens"]+1),
           lambda value: metrics({"new": vocabs["new"]}, {"new": {"en": value}}, {"en": test["en"]}))
    exp = report["experiment"]
    diff = exp["diff"]
    reject("boundary", dict(diff, removed=diff["removed"]+[0]), lambda d: audit.check_diff(
        vocabs["old"], vocabs["new"], bytes.fromhex(exp["witness"]), d, True))
    result = exp["models"][1]
    rows = parse(files["new.test"])["rows"]
    for key in ("bits_per_byte", "tokens"):
        evaluation = dict(result["evaluation"])
        evaluation[key] += 1
        reject(key, dict(result, evaluation=evaluation), lambda r: replay.check_model(
            vocabs["new"], files["warm.model"], r, rows, plan.STEPS*2))
    generated = list(result["generated"])
    generated[0] = dict(generated[0], bytes=generated[0]["bytes"]+"00")
    reject("generation", dict(result, generated=generated), lambda r: replay.check_model(
        vocabs["new"], files["warm.model"], r, rows, plan.STEPS*2))
    changed = parse(files["pruned.json"])
    changed["source"] = "0" * 64
    from mergework.prune import materialize
    reject("prune provenance", changed, lambda x: materialize(vocabs["old"], canonical(x)))
    sample = parse(files["stream.json"])
    sample["ids"][0] += 1
    def check_stream(row):
        raw = bytes.fromhex(row["bytes"])
        require(audit.replay(vocabs["new"], raw) == row["ids"], "wrong streamed IDs")
    reject("stream path", sample, check_stream)
    native = parse(files["native.json"])
    native["profiles"]["new"]["paths"][0][0] += 1
    reject("native token", native, lambda value: native_evidence.verify(
        dict(files, **{"native.json":canonical(value)}), vocabs, test, exp["witness"]))
    disk = parse(files["disk.json"])
    disk["resumed"]["history"][0]["replacements"] += 1
    reject("disk rank", disk, lambda value: disk_campaign.verify(
        dict(files, **{"disk.json":canonical(value)}), train, vocabs["old"], vocabs["new"]))
    registry = parse(files["registry.json"])
    registry["events"].pop(2)
    reject("missing activation", registry, lambda value: registry_campaign.verify(
        dict(files, **{"registry.json":canonical(value)}), report["registry"], vocabs))
    return checks


def verify(path):
    root = Path(path)
    report = parse(read(root/"report.json"))
    fields(report, "version source commit platform python runtime seed steps old_mix new_mix "
           "training fuzz metrics limits experiment browser artifacts restart transfer oracles resources text seeds budget_control registry")
    import subprocess
    head = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    require(report["commit"] == head, "evidence revision does not match checkout")
    require(report["version"] == 1 and report["source"] == plan.source_hash() and
            re.fullmatch("[0-9a-f]{40}", report["commit"]) and report["python"] == "3.14.2",
            "source mismatch")
    resources = fields(report["resources"], "project volume reserve elapsed_s")
    require(0 < resources["project"] <= 5000000000 and 0 < resources["volume"] <= 400000000000 and
            resources["reserve"] == 0 and 0 < resources["elapsed_s"] < 900, "resource budget")
    import importlib.metadata
    versions = {name:importlib.metadata.version(name) for name in
                ("numpy", "regex", "cryptography", "tokenizers", "playwright")}
    require(report["runtime"] == versions, "runtime versions differ")
    require(report["seed"] == plan.SEED and report["steps"] == plan.STEPS and
            report["old_mix"] == list(plan.OLD) and report["new_mix"] == list(plan.NEW), "protocol")
    names = set("old.mw new.mw unigram.mw old.signed new.signed unigram.signed public.bin old.train old.test new.train new.test "
                "bundle.json test.json incompatible.json initial.model expanded.model old.model warm.model "
                "cold.model inspector.png stream.json pruned.json hf.json native.json disk.json large.mw registry.json".split())
    names.update(normalization.FILES)
    names.update(study.FILES)
    names.update(name+".ids" for name in plan.ADVERSARIAL)
    require(report["artifacts"].keys() == names, "unexpected artifact list")
    files = {n: read(root/n) for n in names}
    require({n: plan.sha(blob) for n, blob in files.items()} == report["artifacts"], "artifact digest")
    require((root/"report.sha256").read_text().strip() == plan.sha(read(root/"report.json")),
            "report checksum")
    require(files["inspector.png"].startswith(b"\x89PNG") and report["browser"], "missing capture")
    train, test = plan.shards()
    vocabs = {name: Vocab.unpack(files[name+".mw"]) for name in ("old", "new", "unigram")}
    from mergework.interop import runtime
    hf = runtime(parse(files["hf.json"]))
    for raw in plan.flatten(test):
        actual = hf.encode(raw.decode("latin1")).ids
        require(actual == audit.replay(vocabs["new"], raw) and hf.decode(actual).encode("latin1") == raw,
                "HF held-out path mismatch")
    training(report["training"], vocabs, train)
    disk_campaign.verify(files, train, vocabs["old"], vocabs["new"])
    registry_campaign.verify(files, report["registry"], vocabs)
    from mergework import lineage
    for tag, mix in zip(vocabs, (plan.OLD, plan.NEW, plan.NEW)):
        corpus = collect([(weight, train[lang]) for lang, weight in zip(plan.LANG, mix)])
        parent = vocabs["old"] if tag == "new" else None
        lineage.audit(vocabs[tag], corpus, files[tag+".signed"], files["public.bin"], parent)
    normalization.verify(files, vocabs["old"], report["text"])
    study.verify_models(files, vocabs["old"], vocabs["new"], report["seeds"])
    study.verify_budget(files, train, test, vocabs["old"], vocabs["new"], report["budget_control"])
    check_transfer(report["transfer"], vocabs["old"], vocabs["new"])
    metrics(vocabs, report["metrics"], test | plan.SYNTHETIC)
    migration(files, report["experiment"], vocabs["old"], vocabs["new"], train, test)
    witness = report["experiment"]["witness"]
    native_evidence.verify(files, vocabs, test, witness)
    expected = report["experiment"]["diff"]["new"]
    restart = report["restart"]
    require(restart["path"] == expected and restart["decoded"] == dict(hex=witness), "restart")
    stream = parse(files["stream.json"])
    require(stream == dict(version=1, vocab=vocabs["new"].fingerprint, bytes=witness, ids=expected),
            "stream restart")
    require(restart["stream"]["partial"]["status"] == "paused" and
            restart["stream"]["partial"]["cursor"] == 10 and
            restart["stream"]["final"] == dict(tokens=len(expected), bytes=len(witness)//2,
                                              digest=plan.sha(files["stream.json"])), "stream counts")
    require(report["oracles"] == probes.optimizer_oracles(), "optimizer corpus mismatch")
    require(report["fuzz"] == probes.fuzz(*vocabs.values()), "fuzz counters")
    limits = report["limits"]
    require(limits["errors"] == {"short":"invalid", "trailing":"invalid", "checksum":"invalid",
           "oversized":"budget", "surrogate":"unicode", "special":"special",
           "text_overflow":"budget", "expansion":"budget"}, "error coverage")
    import unicodedata
    raw = "a" + "\u0301"*131071 + "b"
    norm = unicodedata.normalize("NFC", raw).encode()
    text = limits["text"]
    require(text["raw"] == len(raw.encode()) == 262144 and text["normalized"] == len(norm) and
            text["clusters"] == 2 and text["digest"] == plan.sha(norm) and text["elapsed_ns"] > 0,
            "adversarial text coverage")
    require(limits["results"].keys() == plan.ADVERSARIAL.keys(), "stress coverage")
    for name, data in plan.ADVERSARIAL.items():
        record = limits["results"][name]
        ids = audit.replay(vocabs["new"], data)
        wire = files[name+".ids"]
        require(len(wire) == 2 * len(ids) and all(int.from_bytes(wire[2*i:2*i+2], "little") == token
                for i, token in enumerate(ids)), "stress ID sequence")
        require(record["tokens"] == len(ids) and record["bytes"] == len(data) and
                record["ids"] == plan.sha(canonical(ids)) and record["elapsed_ns"] > 0 and
                record["rss"] > 0, "stress record")
    negatives = controls(report, files, vocabs, train, test)
    require(len(negatives) == 10, "negative coverage")
    print(json.dumps(dict(commit=report["commit"], verified=True, controls=negatives,
                          public_key_sha256=plan.sha(files["public.bin"]))))


if __name__ == "__main__":
    verify(sys.argv[1])
