"""Operator entry points. Stdout carries results, stderr carries errors."""
import argparse
import json
import sys
from pathlib import Path

from . import cache, interop, receipt
from .corpus import collect, lines, normalized
from .diff import compare
from .encode import decode, encode, sample
from .files import MAX_INPUT, canonical, digest, parse, read, require, single_writer, unhex, write
from .text import batch, inspect
from .train import bpe
from .unigram import unigram
from .vocab import Vocab


def load(path):
    return Vocab.unpack(read(path))


def training(args):
    base = load(args.base) if args.base else None
    policy = getattr(args, "policy", None) or (base.policy if base else "identity")
    require(base is None or base.policy == policy, "base policy differs")
    shards = []
    for spec in args.shards:
        weight, sep, path = spec.partition(":")
        require(sep and weight.isdecimal(), "expected WEIGHT:PATH")
        records = lines(path)
        if policy == "nfc":
            records = normalized(records, policy)
        shards.append((int(weight), records))
    corpus = collect(shards)
    if args.action in ("attest", "verify-vocab"):
        from . import lineage
        vocab = load(args.vocab)
        if args.action == "attest":
            signed = lineage.attest(vocab, corpus, args.size, read(args.key, 32), base)
            write(args.receipt, signed)
            return dict(receipt=digest(signed))
        return lineage.audit(vocab, corpus, read(args.receipt), read(args.public, 32), base)
    if args.action == "plan":
        from .budget import Budget, schedule
        records = lines(args.calibration)
        cal = collect([(1, normalized(records, policy) if policy == "nfc" else records)])
        vocab, report = schedule(base, corpus, cal,
                                 Budget(args.size, args.tokens, args.repairs, args.embedding_bytes))
        write(args.output, vocab.pack())
        return dict(report, vocab=vocab.fingerprint)
    if args.state:
        require(Path(args.state).resolve() != Path(args.output).resolve(), "state and output overlap")
        require(not Path(args.output).exists(), "output already exists")
    history = [] if args.history else None
    if args.algorithm == "unigram":
        require(not args.base, "unigram fits from scratch")
        vocab = unigram(corpus, args.size, history=history, state=args.state, policy=policy,
                        restart=args.resume, stop=args.stop)
    else:
        base = base or Vocab("bpe", policy=policy)
        vocab = bpe(corpus, args.size, base=base, state=args.state,
                    restart=args.resume, stop=args.stop, history=history)
    result = dict(vocab=vocab.fingerprint, size=len(vocab.pieces), records=corpus.records,
                  corpus=corpus.fingerprint, bytes=corpus.size)
    if history is not None:
        result["history"] = history
    paused = args.stop and (args.stop < 6 if args.algorithm == "unigram" else
                            args.stop < args.size and len(vocab.pieces) == args.stop)
    if paused:
        return dict(result, status="paused")
    write(args.output, vocab.pack())
    return result


def migrate(args):
    old, new = load(args.old), load(args.new)
    raw = read(args.cache)
    target, proof = cache.migrate(old, new, raw, mode=args.mode)
    bundle = dict(version=1, cache=parse(target), receipt=proof)
    if args.checkpoint:
        from .model import expand
        source = read(args.checkpoint)
        weights = expand(old, new, source)
        proof["model"] = dict(old=digest(source), new=digest(weights))
        bundle["model"] = weights.hex()
    if args.key:
        bundle["signed"] = parse(receipt.sign(proof, read(args.key, 32)))
    write(args.output, canonical(bundle))
    return dict(source=proof["source"], target=proof["target"], ranges=proof["ranges"])


def run(args):
    action = args.action
    if action == "registry":
        from . import registry
        public = read(args.public, 32)
        if args.operation in ("status", "export"):
            state = registry.verify(read(args.path), public, args.expected)
            if args.operation == "export":
                target = args.target or state.active
                require(target in state.versions, "unknown vocabulary")
                write(args.output, state.versions[target].pack())
                return dict(vocab=target, head=state.head)
            return state.describe()
        target = (load(args.vocab) if args.operation in ("init", "register")
                  else getattr(args, "target", None))
        return registry.commit(args.path, read(args.key, 32), public, args.operation, target,
                               expected=getattr(args, "expected", None),
                               parent=getattr(args, "parent", None), mode=getattr(args, "mode", None))
    if action == "profile-shards":
        from .profile import profile
        return profile(args.manifest, load(args.old), load(args.new))
    if action == "train-shards":
        from .disktrain import Options, train
        options = Options(args.size, args.workers, args.seconds, args.work)
        return train(args.manifest, args.output, options, base=load(args.base) if args.base else None,
                     state=args.state, stop=args.stop, resume=args.resume)
    if action in ("freeze-shards", "check-shards"):
        from . import shards
        if action == "check-shards":
            return shards.verify(args.manifest)
        return shards.freeze(args.manifest, [shards.spec(v) for v in args.shards], args.policy)
    if action == "train" and args.state:
        with single_writer(args.state):
            return training(args)
    if action in ("train", "plan", "attest", "verify-vocab"):
        return training(args)
    if action == "migrate":
        return migrate(args)
    if action == "audit":
        from .audit import check_bundle
        rows = check_bundle(load(args.old), load(args.new), read(args.cache), parse(read(args.bundle)),
                            read(args.public, 32), read(args.checkpoint) if args.checkpoint else None)
        return dict(verified=True, rows=rows)
    if action == "demo":
        from .demo import demo
        return demo(args.directory)
    if action == "serve":
        from .server import serve
        return serve(load(args.old), load(args.new), args.port)
    if action == "drift":
        from .drift import measure
        return measure(load(args.old), load(args.new), lines(args.input))
    if action == "transduce":
        from .transduce import transduce
        return transduce(load(args.old), load(args.new), args.ids, reencode=args.reencode)
    if action == "diff":
        return compare(load(args.old), load(args.new), unhex(args.hex))
    if action == "import":
        v = interop.import_bpe(parse(read(args.profile)))
        write(args.output, v.pack())
        return dict(vocab=v.fingerprint)
    vocab = load(args.vocab)
    if action in ("prune", "restore"):
        from .prune import materialize, prune
        data = read(args.input)
        result = prune(vocab, data, args.budget) if action == "prune" else materialize(vocab, data)
        write(args.output, result)
        return dict(bytes=len(result), sha256=digest(result))
    if action == "stream":
        from .stream import encode_file
        with single_writer(args.state or args.output):
            return encode_file(vocab, args.input, args.output, chunk=args.chunk, state=args.state,
                               restart=args.resume, pause=args.pause)
    if action == "export":
        write(args.output, canonical(interop.export_bpe(vocab)))
        return dict(vocab=vocab.fingerprint)
    if action == "encode":
        if args.text is not None:
            require(args.seed is None, "sampling is byte-only")
            return inspect(vocab, args.text, route=args.specials)
        require(not args.specials, "special routing requires text")
        raw = unhex(args.hex) if args.hex is not None else read(args.file, MAX_INPUT)
        trace = []
        ids = sample(vocab, raw, args.seed) if args.seed is not None else encode(vocab, raw, trace=trace)
        return dict(ids=ids, trace=trace)
    if action == "decode":
        return dict(hex=decode(vocab, args.ids, specials=args.specials).hex())
    if action == "batch":
        return batch(vocab, args.texts, args.width, truncate=args.truncate)
    if action == "cache":
        from . import textcache
        data = (textcache if args.text else cache).pack(vocab, lines(args.input))
        write(args.output, data)
        return dict(cache=digest(data))
    from . import model
    if action == "fit":
        rows = cache.unpack(vocab, read(args.cache))
        weights, steps = model.unpack(vocab, read(args.checkpoint)) if args.checkpoint else (
            model.init(vocab, args.seed), 0)
        losses = model.fit(weights, rows, args.steps, start=steps)
        write(args.output, model.pack(vocab, weights, steps + args.steps))
        return dict(steps=steps + args.steps, losses=losses)
    weights, steps = model.unpack(vocab, read(args.checkpoint))
    if action == "evaluate":
        return model.evaluate(weights, cache.unpack(vocab, read(args.cache)))
    return model.generate(vocab, weights, unhex(args.hex), args.limit)


def parser():
    cli = argparse.ArgumentParser(prog="mergework", allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("registry")
    operations = p.add_subparsers(dest="operation", required=True)
    for name in ("init", "register", "activate", "rollback", "status", "export"):
        command = operations.add_parser(name)
        command.add_argument("path")
        command.add_argument("--public", required=True)
        if name in ("init", "register", "activate", "rollback"):
            command.add_argument("--key", required=True)
        if name in ("init", "register"):
            command.add_argument("vocab")
        if name in ("register", "activate"):
            command.add_argument("--mode", choices=("append", "reencode"), default="append")
        if name == "register":
            command.add_argument("--parent", required=True)
        if name != "init":
            command.add_argument("--expected", required=name not in ("status", "export"))
        if name == "activate":
            command.add_argument("target")
        if name == "export":
            command.add_argument("output")
            command.add_argument("--target")
    p = sub.add_parser("profile-shards")
    p.add_argument("manifest")
    p.add_argument("old")
    p.add_argument("new")
    p = sub.add_parser("train-shards")
    p.add_argument("manifest")
    p.add_argument("output")
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seconds", type=int, default=180)
    p.add_argument("--work", type=int, default=256 * 1024 * 1024)
    p.add_argument("--base")
    p.add_argument("--state")
    p.add_argument("--stop", type=int)
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("freeze-shards")
    p.add_argument("manifest")
    p.add_argument("shards", nargs="+", metavar="LANGUAGE:WEIGHT:PATH")
    p.add_argument("--policy", choices=("identity", "nfc"), default="identity")
    sub.add_parser("check-shards").add_argument("manifest")
    p = sub.add_parser("train")
    p.add_argument("output")
    p.add_argument("shards", nargs="+", metavar="WEIGHT:PATH")
    p.add_argument("--algorithm", choices=("bpe", "unigram"), default="bpe")
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--base")
    p.add_argument("--state")
    p.add_argument("--stop", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--history", action="store_true")
    p.add_argument("--policy", choices=("identity", "nfc"))
    for name in ("attest", "verify-vocab"):
        p = sub.add_parser(name)
        p.add_argument("vocab")
        p.add_argument("receipt")
        p.add_argument("shards", nargs="+", metavar="WEIGHT:PATH")
        p.add_argument("--base")
        p.add_argument("--policy", choices=("identity", "nfc"))
        if name == "attest":
            p.add_argument("--size", type=int, required=True)
            p.add_argument("--key", required=True)
        else:
            p.add_argument("--public", required=True)
    p = sub.add_parser("plan")
    p.add_argument("base")
    p.add_argument("output")
    p.add_argument("calibration")
    p.add_argument("shards", nargs="+", metavar="WEIGHT:PATH")
    for name in ("size", "tokens", "repairs", "embedding-bytes"):
        p.add_argument("--" + name, type=int, required=True)
    for action in ("diff", "migrate", "serve", "audit", "transduce", "drift"):
        p = sub.add_parser(action)
        p.add_argument("old")
        p.add_argument("new")
        if action == "drift":
            p.add_argument("input")
        elif action == "transduce":
            p.add_argument("ids", nargs="*", type=int)
            p.add_argument("--reencode", action="store_true")
        elif action == "diff":
            p.add_argument("hex")
        elif action == "audit":
            p.add_argument("cache")
            p.add_argument("bundle")
            p.add_argument("public")
            p.add_argument("--checkpoint")
        elif action == "serve":
            p.add_argument("--port", type=int, default=8787)
        else:
            p.add_argument("cache")
            p.add_argument("output")
            p.add_argument("--mode", choices=("repair", "reuse", "reencode"), default="repair")
            p.add_argument("--key")
            p.add_argument("--checkpoint")
    for action in ("import", "export", "cache", "encode", "decode", "batch",
                   "fit", "evaluate", "generate"):
        p = sub.add_parser(action)
        p.add_argument("profile" if action == "import" else "vocab")
        if action in ("cache", "fit", "evaluate"):
            p.add_argument("input" if action == "cache" else "cache")
        if action in ("import", "export", "cache", "fit"):
            p.add_argument("output")
        if action == "encode":
            inputs = p.add_mutually_exclusive_group(required=True)
            for name in ("text", "hex", "file"):
                inputs.add_argument("--" + name)
            p.add_argument("--seed", type=int)
        if action in ("encode", "decode"):
            p.add_argument("--specials", action="store_true")
        if action == "cache":
            p.add_argument("--text", action="store_true")
        if action == "decode":
            p.add_argument("ids", nargs="*", type=int)
        if action == "batch":
            p.add_argument("width", type=int)
            p.add_argument("texts", nargs="+")
            p.add_argument("--truncate", action="store_true")
        if action == "fit":
            p.add_argument("--checkpoint")
            p.add_argument("--seed", type=int, default=7)
            p.add_argument("--steps", type=int, required=True)
        if action in ("evaluate", "generate"):
            p.add_argument("checkpoint")
        if action == "generate":
            p.add_argument("hex")
            p.add_argument("--limit", type=int, default=16)
    for name in ("prune", "restore"):
        p = sub.add_parser(name)
        p.add_argument("vocab")
        p.add_argument("input")
        p.add_argument("output")
        if name == "prune":
            p.add_argument("--budget", type=int, required=True)
    p = sub.add_parser("stream")
    p.add_argument("vocab")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--state")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pause", type=int)
    sub.add_parser("demo").add_argument("directory")
    return cli


def main():
    try:
        result = run(parser().parse_args())
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except (ValueError, OSError, OverflowError) as exc:
        print(json.dumps({"error": getattr(exc, "code", "input"), "message": str(exc)}), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
