"""Record native output on the very same frozen inputs as the model experiment."""
import json
import math
from time import perf_counter_ns

from mergework import audit, interop
from mergework.files import canonical, fields, parse, require
from . import check_native, plan

PROFILES = ("old", "new", "unigram")
CHUNKS = (1, 7, 4096)


def corpus(test):
    held = plan.flatten(test)
    return held + [b"", bytes(range(256)), b"\x80\xff", b"aaaaaaa", held[0]]


def capture(out, test, witness):
    records = corpus(test)
    request = canonical([row.hex() for row in records])
    raw = bytes.fromhex(witness)
    result = dict(version=1, executable=plan.sha(check_native.BIN.read_bytes()), profiles={})
    for name in PROFILES:
        vocab = out/(name+".mw")
        start = perf_counter_ns()
        paths = json.loads(check_native.invoke("batch", vocab, request))
        elapsed = perf_counter_ns() - start
        detail = json.loads(check_native.invoke("inspect", vocab, raw))
        result["profiles"][name] = dict(vocab=plan.sha(vocab.read_bytes()), paths=paths,
                                         elapsed_ns=elapsed, trace=detail)
    source, target = out/"old.mw", out/"new.mw"
    result["repair"] = json.loads(check_native.invoke("compare", source, raw, extra=(target,)))
    result["streams"] = {str(n): json.loads(check_native.invoke("stream", target, raw, extra=(str(n),)))
                         for n in CHUNKS}
    result["text"] = json.loads(check_native.invoke("text", target, raw))
    (out/"native.json").write_bytes(canonical(result))


def verify_trace(vocab, raw, detail):
    fields(detail, "ids offsets steps")
    ids = audit.replay(vocab, raw)
    require(ids == detail["ids"] and audit.offsets(vocab, ids) == detail["offsets"], "native trace")
    steps = detail["steps"]
    if vocab.algorithm == "bpe":
        nodes = [(i, i+1, byte) for i, byte in enumerate(raw)]
        cursor = 0
        for rank, pair in enumerate(vocab.merges, 260):
            out = []
            for node in nodes:
                if out and (out[-1][2], node[2]) == pair:
                    left = out.pop()
                    merged = (left[0], node[1], rank)
                    expected = dict(kind="merge", rank=rank, start=merged[0], end=merged[1],
                                    parents=list(pair))
                    require(cursor < len(steps) and steps[cursor] == expected, "native merge trace")
                    cursor += 1
                    out.append(merged)
                else:
                    out.append(node)
            nodes = out
        require([node[2] for node in nodes] == ids and cursor == len(steps), "native rank sequence")
    else:
        cuts = detail["offsets"]
        require(len(steps) == len(ids), "native Viterbi length")
        score = 0.
        total = sum(vocab.weights)
        for i, (token, step) in enumerate(zip(ids, reversed(steps))):
            score += math.log(total / vocab.weights[token])
            require(step["kind"] == "path" and step["token"] == token and
                    step["start"] == cuts[i] and step["end"] == cuts[i+1] and
                    math.isclose(step["cost"], score, rel_tol=1e-12), "native Viterbi predecessor")


def verify(files, vocabs, test, witness):
    data = fields(parse(files["native.json"]), "version executable profiles repair streams text")
    require(data["version"] == 1 and len(data["executable"]) == 64, "native evidence version")
    require(data["profiles"].keys() == set(PROFILES), "native vocabulary coverage")
    records = corpus(test)
    raw = bytes.fromhex(witness)
    hf = interop.runtime(parse(files["hf.json"]))
    for name in PROFILES:
        vocab = vocabs[name]
        result = fields(data["profiles"][name], "vocab paths elapsed_ns trace")
        require(result["vocab"] == vocab.fingerprint and result["elapsed_ns"] > 0 and
                len(result["paths"]) == len(records), "native counts")
        for record, ids in zip(records, result["paths"]):
            require(ids == audit.replay(vocab, record) and
                    b"".join(vocab.pieces[i] for i in ids) == record, "native batch path")
            if name == "new":
                require(hf.encode(record.decode("latin1")).ids == ids, "native HF mismatch")
        verify_trace(vocab, raw, result["trace"])
    old, new = vocabs["old"], vocabs["new"]
    migration = fields(data["repair"], "compatibility diff needs_repair source_offsets target_offsets")
    a, b = audit.check_diff(old, new, raw, migration["diff"], True)
    require(migration["needs_repair"] is True and migration["compatibility"]["append_only"] is True and
            migration["source_offsets"] == audit.offsets(old, a) and
            migration["target_offsets"] == audit.offsets(new, b), "native migration")
    require(data["streams"] == {str(i): b for i in CHUNKS}, "native stream result")
    view = data["text"]
    expected = audit.text_replay(new, raw)
    require(view["ids"] == b and view["clusters"] == expected["clusters"] and
            view["normalized"].encode().hex() == expected["normalized"] and
            [t["norm"] for t in view["tokens"]] == expected["offsets"], "native text replay")
