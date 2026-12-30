"""Receipt verification without the production encoder or migration routines."""
from itertools import accumulate
from math import log

from .files import canonical, digest, fields, parse, require, unhex
from .receipt import verify
from .vocab import BASE


def replay_unigram(vocab, raw):
    """Store one predecessor per byte. Copying path prefixes costs quadratic space."""
    total = sum(vocab.weights)
    candidates = [[] for _ in range(256)]
    for i, piece in enumerate(vocab.pieces):
        if piece:
            candidates[piece[0]].append((i, piece, log(total / vocab.weights[i])))
    best = [0.] + [float("inf")] * len(raw)
    previous = [None] * (len(raw) + 1)
    for start, byte in enumerate(raw):
        for i, piece, cost in candidates[byte]:
            if raw.startswith(piece, start):
                end = start + len(piece)
                score = best[start] + cost
                if score < best[end]:
                    best[end] = score
                    previous[end] = (start, i)
    end = len(raw)
    ids = []
    while end:
        end, token = previous[end]
        ids.append(token)
    return ids[::-1]


def replay(vocab, raw):
    if vocab.algorithm == "unigram":
        return replay_unigram(vocab, raw)
    ids = list(raw)
    for i, (left, right) in enumerate(vocab.merges, BASE):
        if left not in ids:
            continue
        output = []
        for token in ids:
            if token == right and output and output[-1] == left:
                output[-1] = i
            else:
                output.append(token)
        ids = output
    return ids


def offsets(vocab, path):
    return list(accumulate((len(vocab.pieces[i]) for i in path), initial=0))


def check_diff(old, new, raw, claimed, compatible):
    a, b = replay(old, raw), replay(new, raw)
    require(b"".join(old.pieces[i] for i in a) == raw == b"".join(new.pieces[i] for i in b),
            "byte mismatch")
    left = offsets(old, a)
    right = offsets(new, b)
    x, y = set(left), set(right)
    paths = []
    prev = i = j = 0
    # Advance each cursor once. A heavily split path can have hundreds of
    # thousands of common boundaries, most with identical assignments.
    for end_i, boundary in enumerate(left[1:], 1):
        if boundary not in y:
            continue
        end_j = right.index(boundary, j + 1)
        if a[i:end_i] != b[j:end_j]:
            paths.append(dict(before=a[i:end_i], after=b[j:end_j], span=[prev, boundary]))
        i, j, prev = end_i, end_j, boundary
    expected = dict(old=a, new=b, removed=sorted(x-y), added=sorted(y-x),
                    paths=paths, reusable=compatible and a == b, byte_equal=True)
    require(canonical(expected) == canonical(claimed), "incorrect segmentation proof")
    return a, b


def text_replay(vocab, raw):
    from unicodedata import normalize
    import regex
    from .files import MAX_INPUT, bounded
    text = raw.decode()
    normalized = normalize("NFC", text) if vocab.policy == "nfc" else text
    data = normalized.encode()
    bounded(len(data), 0, MAX_INPUT)
    raw_cuts = [0]
    norm_cuts = [0]
    for match in regex.finditer(r"\X", text):
        cluster = match.group()
        form = normalize("NFC", cluster) if vocab.policy == "nfc" else cluster
        raw_cuts.append(raw_cuts[-1] + len(cluster.encode()))
        norm_cuts.append(norm_cuts[-1] + len(form.encode()))
    require(norm_cuts[-1] == len(data), "cluster projection failed")
    clusters = [[a, b, c, d] for a, b, c, d in
                zip(raw_cuts, raw_cuts[1:], norm_cuts, norm_cuts[1:])]
    ids = replay(vocab, data)
    cuts = offsets(vocab, ids)
    require(b"".join(vocab.pieces[i] for i in ids) == data, "text decode failed")
    return dict(bytes=raw.hex(), normalized=data.hex(), ids=ids, clusters=clusters,
                offsets=[list(pair) for pair in zip(cuts, cuts[1:])])


def check_text(old, new, raw, before, after, diff, compatible):
    a, b = text_replay(old, raw), text_replay(new, raw)
    require(canonical(before) == canonical(a) and canonical(after) == canonical(b),
            "incorrect normalized witness")
    changed = a["normalized"] != b["normalized"]
    require(diff.get("raw_equal") is True and diff.get("normalization_changed") is changed,
            "incorrect normalization claim")
    if changed:
        expected = dict(old=a["ids"], new=b["ids"], byte_equal=False, reusable=False,
                        removed=None, added=None, paths=None, raw_equal=True, normalization_changed=True)
        require(canonical(expected) == canonical(diff), "false normalized comparison")
    else:
        core = {k: v for k, v in diff.items() if k not in ("raw_equal", "normalization_changed")}
        check_diff(old, new, unhex(a["normalized"]), core, compatible)
    return a["ids"], b["ids"]


def check_bundle(old, new, source, bundle, trusted, checkpoint=None):
    names = "version cache signed receipt" + (" model" if checkpoint is not None else "")
    fields(bundle, names)
    require(type(bundle["version"]) is int and bundle["version"] == 1, "bad bundle version")
    proof = verify(canonical(bundle["signed"]), trusted)
    require(canonical(proof) == canonical(bundle["receipt"]), "signed content differs")
    is_text = type(proof) is dict and proof.get("profile") == "text"
    fields(proof, "version old new source target mode append_only ranges diffs" +
           (" profile" if is_text else "") +
           (" model" if checkpoint is not None else ""))
    target = canonical(bundle["cache"])
    require(type(proof["version"]) is int and proof["version"] == (2 if is_text else 1) and proof["old"] == old.fingerprint and
            proof["new"] == new.fingerprint and proof["source"] == digest(source) and
            proof["target"] == digest(target), "wrong receipt identities")
    n = len(old.pieces)
    compatible = (old.algorithm == new.algorithm == "bpe" and old.policy == new.policy and
                  old.pieces == new.pieces[:n] and old.merges == new.merges[:n-BASE])
    mode = proof["mode"]
    require(proof["append_only"] is compatible and mode in ("reuse", "repair", "reencode") and
            (compatible or mode == "reencode"), "incompatible claim")
    first, second = parse(source), bundle["cache"]
    for data, vocab in ((first, old), (second, new)):
        fields(data, "version profile vocab rows")
        require(type(data["version"]) is int and data["version"] == 1 and data["profile"] == ("text" if is_text else "bytes") and
                data["vocab"] == vocab.fingerprint and type(data["rows"]) is list, "bad cache header")
    rows = first["rows"]
    require(type(proof["diffs"]) is list and type(proof["ranges"]) is list, "invalid receipt lists")
    require(len(rows) == len(second["rows"]) == len(proof["diffs"]) <= 8192, "record count")
    actions = []
    size = 0
    for row, after, diff in zip(rows, second["rows"], proof["diffs"]):
        raw = unhex(fields(row, "ids bytes normalized clusters offsets" if is_text else "ids bytes")["bytes"])
        size += len(raw)
        require(len(raw) <= 262144 and size <= 524288, "overlong segment")
        if is_text:
            require(type(diff) is dict, "invalid text proof")
            a, b = check_text(old, new, raw, row, after, diff, compatible)
        else:
            a, b = check_diff(old, new, raw, diff, compatible)
            require(canonical(row["ids"]) == canonical(a) and
                    canonical(after) == canonical(dict(ids=b, bytes=raw.hex())), "invalid cache")
        action = "reuse" if compatible and a == b and mode != "reencode" else "reencode"
        require(mode != "reuse" or action == "reuse", "false reuse")
        actions.append(action)
    position = 0
    for span in proof["ranges"]:
        fields(span, "start end action")
        end = span["end"]
        require(type(end) is int and type(span["start"]) is int and span["start"] == position < end <= len(rows) and
                actions[position:end] == [span["action"]] * (end-position), "invalid validity range")
        position = end
    require(position == len(rows), "uncovered records")
    if checkpoint is not None:
        from .model import unpack
        expanded = unhex(bundle["model"])
        require(compatible and proof["model"] == dict(old=digest(checkpoint), new=digest(expanded)),
                "wrong checkpoint identity")
        before, steps = unpack(old, checkpoint)
        after, next_steps = unpack(new, expanded)
        require(steps == next_steps, "optimizer reset")
        for key, tensor in before.items():
            require(tensor.tobytes() == after[key][:len(tensor)].tobytes(), "old weights changed")
        for rank, (a, b) in enumerate(new.merges[n-BASE:], n):
            table = after["embedding"]
            require((table[rank] == (table[a]+table[b])*0.5).all(), "wrong expansion")
    return len(rows)
