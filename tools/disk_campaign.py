"""Reproduce the same learned ranks from files, split files and a resumed job."""
from collections import Counter
from itertools import pairwise
import hashlib
import math
from time import perf_counter_ns

from mergework import audit
from mergework.files import canonical, digest, fields, parse, require
from mergework.vocab import MAX_PIECE
from . import plan

REPEATS = 9
PREFIX = 8


def layout(train, variant):
    for lang, weight in zip(plan.LANG, plan.NEW):
        rows = train[lang]
        if variant == "split":
            yield lang, weight, lang+"0", rows[:96]
            yield lang, weight, lang+"1", rows[96:]
        elif variant == "large":
            yield lang, weight, lang+"-large", rows * REPEATS
        else:
            yield lang, weight, lang, rows


def freeze(cli, scratch, train, variant):
    manifest = scratch/(variant+".manifest")
    specs = []
    for lang, weight, name, rows in layout(train, variant):
        (scratch/name).write_bytes(b"\n".join(rows)+b"\n")
        specs.append(f"{lang}:{weight}:{name}")
    result = cli("freeze-shards", manifest, *specs)
    checked = cli("check-shards", manifest)
    require(checked["corpus"] == result["corpus"], "shard identity changed")
    return manifest


def capture(cli, out, scratch, train):
    base = out/"old.mw"
    size = plan.SIZES[1]
    first = plan.SIZES[0] + PREFIX
    normal, split, large = [freeze(cli, scratch, train, kind) for kind in ("normal", "split", "large")]
    state = scratch/"disk.state"
    args = [normal, scratch/"recovered", "--state", state, "--size", size, "--base", base]
    paused = cli("train-shards", *args, "--stop", first)
    require(paused["status"] == "paused" and not (scratch/"recovered").exists(), "pause semantics")
    saved = state.read_bytes()
    forged = parse(saved)
    forged["payload"]["history"][0]["count"] += 1
    forged["checksum"] = digest(canonical(forged["payload"]))
    state.write_bytes(canonical(forged))
    rejected = cli("train-shards", *args, "--resume", reject=True)
    require(rejected["error"] == "resume" and not (scratch/"recovered").exists(), "forged journal")
    state.write_bytes(saved)
    resumed = cli("train-shards", *args, "--workers", 2, "--resume")
    fresh = cli("train-shards", normal, scratch/"fresh", "--size", size, "--base", base)
    resharded = cli("train-shards", split, scratch/"resharded", "--workers", 2,
                    "--size", size, "--base", base)
    for name in ("fresh", "recovered", "resharded"):
        require((scratch/name).read_bytes() == (out/"new.mw").read_bytes(), "disk rank mismatch")
    start = perf_counter_ns()
    scaled = cli("train-shards", large, out/"large.mw", "--size", first, "--workers", 2, "--base", base)
    elapsed = perf_counter_ns()-start
    require(scaled["bytes"] > 524288 and scaled["records"] > 8192, "small corpus")
    require(scaled["vocab"] == paused["vocab"], "repeat changed winner")
    profile = cli("profile-shards", normal, base, out/"new.mw")
    (out/"disk.json").write_bytes(canonical(dict(version=1, profile=profile, paused=paused, resumed=resumed,
        fresh=fresh, resharded=resharded, scaled=scaled, rejected=rejected, elapsed_ns=elapsed)))


def rebuild_manifest(train, variant):
    domains = {}
    entries = []
    stream = bytearray()
    for lang, weight, name, rows in layout(train, variant):
        data = b"\n".join(rows)+b"\n"
        size = sum(map(len, rows))
        for raw in rows:
            stream.extend(len(raw).to_bytes(4, "little") + bytes([weight]) + raw)
        entries.append(dict(path=name, language=lang, weight=weight, sha256=plan.sha(data),
                            file_bytes=len(data), records=len(rows), bytes=size))
        group = domains.setdefault(lang, dict(records=0, bytes=0, weighted_bytes=0))
        group["records"] += len(rows)
        group["bytes"] += size
        group["weighted_bytes"] += size * weight
    return dict(version=1, policy="identity", corpus=plan.sha(stream), shards=entries,
                domains=domains, records=sum(x["records"] for x in entries),
                bytes=sum(x["bytes"] for x in entries))


def reference(train, base, size):
    """Replay rank decisions from the original byte rows without the spool or pair index."""
    rows = [(weight, audit.replay(base, raw)) for lang, weight in zip(plan.LANG, plan.NEW)
            for raw in train[lang]]
    vocabulary = base
    history = []
    initial = sum(len(ids) for _, ids in rows)
    while len(vocabulary.pieces) < size:
        frequencies = Counter()
        for weight, ids in rows:
            for edge in pairwise(ids):
                frequencies[edge] += weight
        candidates = []
        for edge, count in frequencies.items():
            a, b = edge
            word = vocabulary.pieces[a]+vocabulary.pieces[b]
            if len(word) <= MAX_PIECE and word not in vocabulary.pieces:
                candidates.append((-count, edge))
        require(candidates, "incomplete rank set")
        _, edge = min(candidates)
        rank = len(vocabulary.pieces)
        vocabulary = vocabulary.append(*edge)
        changed = removed = 0
        for i, (weight, ids) in enumerate(rows):
            result = []
            for token in ids:
                if result and (result[-1], token) == edge:
                    result[-1] = rank
                else:
                    result.append(token)
            changed += result != ids
            removed += (len(ids)-len(result))*weight
            rows[i] = (weight, result)
        history.append(dict(rank=rank, left=edge[0], right=edge[1], count=frequencies[edge],
                            replacements=removed, records=changed, tokens=sum(len(ids) for _, ids in rows),
                            weighted_tokens=sum(weight*len(ids) for weight, ids in rows)))
    return vocabulary, history, initial


def check_profile(report, train, old, new):
    manifest = rebuild_manifest(train, "normal")
    require(report["manifest"] == digest(canonical(manifest)) and report["corpus"] == manifest["corpus"]
            and report["append_only"] is True and report["old"] == old.fingerprint
            and report["new"] == new.fingerprint and report["version"] == 1, "profile identity")
    require(report["languages"].keys() == train.keys(), "language coverage")
    paths = hashlib.sha256()
    groups = {name: [] for name in plan.LANG}
    all_rows = []
    for lang, weight in zip(plan.LANG, plan.NEW):
        for raw in train[lang]:
            a, b = audit.replay(old, raw), audit.replay(new, raw)
            ordinal = len(all_rows)
            paths.update(canonical([ordinal, a, b]))
            row = (ordinal, weight, raw, a, b)
            groups[lang].append(row)
            all_rows.append(row)
    require(paths.hexdigest() == report["paths"], "profile paths")
    for data, rows in [(report["overall"], all_rows)] + [
            (report["languages"][lang], group) for lang, group in groups.items()]:
        before = sum(len(a) for _, _, _, a, _ in rows)
        after = sum(len(b) for _, _, _, _, b in rows)
        weighted_before = sum(w*len(a) for _, w, _, a, _ in rows)
        weighted_after = sum(w*len(b) for _, w, _, _, b in rows)
        repairs = [i for i, _, _, a, b in rows if a != b]
        runs = sum(i == 0 or ordinal != repairs[i-1]+1 for i, ordinal in enumerate(repairs))
        size = sum(len(raw) for _, _, raw, _, _ in rows)
        require(data["records"] == len(rows) and data["bytes"] == size and
                data["source"]["tokens"] == before and data["target"]["tokens"] == after and
                data["delta"] == after-before and data["weighted_delta"] == weighted_after-weighted_before and
                data["weighted_source"] == weighted_before and data["weighted_target"] == weighted_after and
                data["repairs"] == data["changed"] == len(repairs) and data["repair_runs"] == runs and
                data["first_repair"] == (repairs[0] if repairs else None), "language impact")
        removed = added = 0
        counts = [Counter(), Counter()]
        for _, _, raw, a, b in rows:
            x, y = set(audit.offsets(old, a)), set(audit.offsets(new, b))
            removed += len(x-y)
            added += len(y-x)
            counts[0].update(old.pieces[i] for i in a)
            counts[1].update(new.pieces[i] for i in b)
        require(data["removed"] == removed and data["added"] == added, "language boundaries")
        distributions = []
        keys = sorted(counts[0].keys() | counts[1].keys())
        for name, counter, pos in zip(("source", "target"), counts, (3, 4)):
            total = counter.total()
            rare = sum(n == 1 for n in counter.values())
            expected = dict(tokens=total, unique=len(counter), rare=rare, rare_rate=rare/total,
                            fallback=sum(n for k,n in counter.items() if len(k) == 1),
                            longest=max(len(r[pos]) for r in rows), bytes_per_token=size/total)
            require(data[name] == expected, "language token metrics")
            distributions.append([counter[k]/total for k in keys])
        def entropy(values):
            return -sum(x*math.log2(x) for x in values if x)
        p, q = distributions
        js = entropy([(x+y)/2 for x,y in zip(p,q)]) - (entropy(p)+entropy(q))/2
        require(math.isclose(data["divergence"], js, abs_tol=1e-12), "profile divergence")


def verify(files, train, old, new):
    result = fields(parse(files["disk.json"]), "version profile paused resumed fresh resharded scaled rejected elapsed_ns")
    require(result["version"] == 1 and result["rejected"]["error"] == "resume" and
            type(result["elapsed_ns"]) is int and result["elapsed_ns"] > 0, "disk campaign status")
    check_profile(result["profile"], train, old, new)
    fitted, history, initial = reference(train, old, plan.SIZES[1])
    require(fitted == new, "rank replay differs")
    partial = old
    for entry in history[:PREFIX]:
        partial = partial.append(entry["left"], entry["right"])
    require(files["large.mw"] == partial.pack(), "scaled vocabulary differs")
    for tag, variant, workers in (("paused", "normal", 1), ("resumed", "normal", 2),
                                  ("fresh", "normal", 1), ("resharded", "split", 2),
                                  ("scaled", "large", 2)):
        captured = fields(result[tag], "version status config records bytes size initial_tokens tokens "
                          "weighted_tokens scratch_peak workers history vocab")
        manifest = rebuild_manifest(train, variant)
        target = partial if tag in ("paused", "scaled") else new
        steps = history[:PREFIX] if target is partial else history
        scale = REPEATS if variant == "large" else 1
        expected = [{k: v if k in ("rank", "left", "right") else v*scale for k, v in row.items()}
                    for row in steps]
        config = dict(version=1, algorithm="disk-bpe", manifest=digest(canonical(manifest)),
                      corpus=manifest["corpus"], base=old.fingerprint,
                      size=len(partial.pieces) if tag == "scaled" else len(new.pieces))
        require(captured["config"] == config and captured["vocab"] == target.fingerprint and
                captured["size"] == len(target.pieces) and captured["history"] == expected,
                "disk rank journal mismatch")
        require(captured["status"] == ("paused" if tag == "paused" else "complete") and
                captured["version"] == 1 and captured["workers"] == workers and
                captured["records"] == manifest["records"] and captured["bytes"] == manifest["bytes"] and
                captured["initial_tokens"] == initial * scale and captured["tokens"] == expected[-1]["tokens"]
                and captured["weighted_tokens"] == expected[-1]["weighted_tokens"], "disk counters")
        peak = 2 * (5 * manifest["records"] + initial * scale + expected[0]["tokens"])
        require(captured["scratch_peak"] == peak, "scratch accounting")
