"""Matched model experiments with frozen seeds, weights and order."""
from . import plan, replay
from mergework import model
from mergework.files import parse, require
from mergework.vocab import Vocab

SEEDS = (73, 509)
TAGS = ("initial", "old", "expanded", "warm", "cold")
FILES = tuple(f"{seed}.{tag}.model" for seed in SEEDS for tag in TAGS)


def fit(cli, out, seed):
    old, new = out/"old.mw", out/"new.mw"
    def path(tag):
        return out/f"{seed}.{tag}.model"
    flags = ["--steps", plan.STEPS, "--seed", seed]
    initial = cli("fit", old, out/"old.train", path("initial"), *flags)
    from mergework.model import expand
    before, after = [Vocab.unpack(x.read_bytes()) for x in (old, new)]
    path("expanded").write_bytes(expand(before, after, path("initial").read_bytes()))
    runs = []
    for tag, vocab, init in (("old", old, "initial"), ("warm", new, "expanded"), ("cold", new, None)):
        prefix = "old" if tag == "old" else "new"
        args = ["--checkpoint", path(init)] if init else []
        steps = plan.STEPS if init else 2*plan.STEPS
        log = cli("fit", vocab, out/(prefix+".train"), path(tag), "--steps", steps, "--seed", seed, *args)
        evaluation = cli("evaluate", vocab, out/(prefix+".test"), path(tag))
        generated = [cli("generate", vocab, path(tag), prompt.encode().hex()) for prompt in plan.PROMPTS]
        runs.append(dict(tag=tag, log=log, evaluation=evaluation, generated=generated))
    return dict(seed=seed, initial=initial, runs=runs)


def verify_models(files, old, new, records):
    require([record["seed"] for record in records] == list(SEEDS), "seed coverage")
    for record in records:
        seed = record["seed"]
        def wire(tag):
            return files[f"{seed}.{tag}.model"]
        require([r["tag"] for r in record["runs"]] == ["old", "warm", "cold"], "model arms")
        require(wire("expanded") == model.expand(old, new, wire("initial")), "expansion mismatch")
        logs = {r["tag"]:r["log"] for r in record["runs"]}
        logs["initial"] = record["initial"]
        for tag, v, init in (("initial", old, None), ("old", old, "initial"),
                             ("warm", new, "expanded"), ("cold", new, None)):
            prefix = "old" if v is old else "new"
            rows = parse(files[prefix+".train"])["rows"]
            state, start = model.unpack(v, wire(init)) if init else (model.init(v, seed), 0)
            count = plan.STEPS * (2 if tag == "cold" else 1)
            losses = model.fit(state, rows, count, start=start)
            log = logs[tag]
            require(log["steps"] == count + start and len(log["losses"]) == count and
                    max(abs(a-b) for a,b in zip(losses, log["losses"])) < 1e-8, "seed optimizer")
            saved, steps = model.unpack(v, wire(tag))
            require(steps == count + start and all(abs(state[k]-saved[k]).max() < 1e-8 for k in state),
                    "seed checkpoint")
        for run in record["runs"]:
            old_arm = run["tag"] == "old"
            rows = parse(files[("old" if old_arm else "new")+".test"])["rows"]
            replay.check_model(old if old_arm else new, wire(run["tag"]), run, rows, 2*plan.STEPS)
