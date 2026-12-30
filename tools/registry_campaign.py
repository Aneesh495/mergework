"""Exercise the operator commands and replay the signed event chain."""
from mergework import receipt
from mergework.files import canonical, digest, fields, parse, require


def capture(cli, out, scratch):
    path = out/"registry.json"
    key = ["--public", out/"public.bin", "--key", scratch/"key"]
    read = ["--public", out/"public.bin"]
    old, new, uni = [out/(tag+".mw") for tag in ("old", "new", "unigram")]
    original = cli("registry", "init", path, old, *key)
    staged = cli("registry", "register", path, new, *key,
                 "--expected", original["head"], "--parent", original["active"])
    switch = ["registry", "activate", path, digest(new.read_bytes()), *key]
    stale = cli(*switch, "--expected", original["head"], reject=True)
    require(stale["error"] == "stale", "stale write accepted")
    active = cli(*switch, "--expected", staged["head"])
    exported = scratch/"selected.mw"
    cli("registry", "export", path, exported, *read, "--expected", active["head"])
    require(exported.read_bytes() == new.read_bytes(), "wrong active vocabulary")
    previous = cli("registry", "rollback", path, *key, "--expected", active["head"])
    require(previous["active"] == original["active"], "rollback failed")
    args = ["registry", "register", path, uni, *key, "--parent", original["active"],
            "--expected", previous["head"]]
    rejected = cli(*args, reject=True)
    require(rejected["error"] == "incompatible", "unsafe lineage")
    replace = cli(*args, "--mode", "reencode")
    final = cli("registry", "activate", path, digest(uni.read_bytes()), *key,
                "--expected", replace["head"], "--mode", "reencode")
    require(final == cli("registry", "status", path, *read, "--expected", final["head"]),
            "registry persisted state")
    return dict(stale=stale, rejected=rejected, active=active, rollback=previous, final=final)


def verify(files, result, vocabs):
    fields(result, "stale rejected active rollback final")
    require(result["stale"]["error"] == "stale" and result["rejected"]["error"] == "incompatible",
            "registry refusal evidence")
    snapshot = fields(parse(files["registry.json"]), "version objects events")
    require(snapshot["version"] == 1, "registry version")
    old, new, uni = [vocabs[k].fingerprint for k in ("old", "new", "unigram")]
    require(snapshot["objects"] == {v.fingerprint: v.pack().hex() for v in vocabs.values()},
            "registry vocabularies")
    sequence = [("init", None, old, "root"), ("register", old, new, "append"),
                ("activate", old, new, "append"), ("rollback", new, old, "rollback"),
                ("register", old, uni, "reencode"), ("activate", old, uni, "reencode")]
    require(len(snapshot["events"]) == len(sequence), "registry event count")
    prior = "0"*64
    heads = []
    for index, (signed, (action, source, target, mode)) in enumerate(zip(snapshot["events"], sequence)):
        payload = receipt.verify(canonical(signed), files["public.bin"])
        expected = dict(index=index, version=1, action=action, previous=prior,
                        source=source, target=target, mode=mode)
        require(canonical(payload) == canonical(expected), "registry chain")
        prior = digest(canonical(signed))
        heads.append(prior)
    for i, tag, token, stack in [(2, "active", new, [old]), (3, "rollback", old, []),
                                 (5, "final", uni, [old])]:
        parents = {new:old}
        modes = {new:"append"}
        if i == 5:
            parents[uni] = old
            modes[uni] = "reencode"
        require(result[tag] == dict(version=1, head=heads[i], events=i+1, active=token,
                                    parents=parents, policies=modes, rollback=stack), "registry state")
