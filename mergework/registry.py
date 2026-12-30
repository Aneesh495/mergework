"""Signed vocabulary history with compare-and-swap publication.

A registry is a bounded, portable snapshot. The trusted public key and
the last accepted event digest are supplied independently of the file.
"""
from dataclasses import dataclass, field
from pathlib import Path

from . import receipt
from .diff import continuity
from .files import bounded, canonical, digest, fields, parse, read, require, single_writer, unhex, write
from .vocab import Vocab

MAX_VERSIONS = 128
MAX_EVENTS = 512
GENESIS = "0" * 64


@dataclass
class History:
    active: str | None = None
    head: str = GENESIS
    stack: list[str] = field(default_factory=list)
    parents: dict = field(default_factory=dict)
    policies: dict = field(default_factory=dict)
    versions: dict = field(default_factory=dict)
    events: int = 0

    def apply(self, event, objects):
        fields(event, "version index previous action source target mode")
        require(type(event["version"]) is int and event["version"] == 1 and
                type(event["index"]) is int and event["index"] == self.events and
                event["previous"] == self.head, "broken registry chain", "lineage")
        action, source, target, mode = (event[k] for k in ("action", "source", "target", "mode"))
        require(type(target) is str and target in objects, "unregistered target")
        if action == "init":
            require(self.events == 0 and source is None and mode == "root", "invalid root event")
            self.active = target
            self.versions[target] = objects[target]
        elif action == "register":
            require(type(source) is str and source in self.versions and target not in self.versions,
                    "unknown parent or duplicate vocabulary", "lineage")
            require(mode in ("append", "reencode"), "invalid registration mode")
            if mode == "append":
                require(continuity(self.versions[source], objects[target]), "missing stable prefix",
                        "incompatible")
            self.versions[target] = objects[target]
            self.parents[target] = source
            self.policies[target] = mode
        elif action == "activate":
            require(source == self.active and self.parents.get(target) == source and
                    mode == self.policies.get(target), "activation skips the active parent", "lineage")
            self.stack.append(source)
            self.active = target
        elif action == "rollback":
            require(source == self.active and self.stack and self.stack[-1] == target and mode == "rollback",
                    "rollback has no matching activation", "lineage")
            self.active = self.stack.pop()
        else:
            require(False, "unknown registry event")
        self.events += 1

    def describe(self):
        return dict(version=1, active=self.active, head=self.head, events=self.events,
                    parents=self.parents, policies=self.policies, rollback=list(reversed(self.stack)))


def verify(snapshot, public, expected=None):
    obj = fields(parse(snapshot), "version objects events")
    require(type(obj["version"]) is int and obj["version"] == 1, "unsupported registry")
    require(type(obj["objects"]) is dict and type(obj["events"]) is list, "bad registry records")
    bounded(len(obj["objects"]), 1, MAX_VERSIONS)
    bounded(len(obj["events"]), 1, MAX_EVENTS)
    objects = {}
    for name, wire in obj["objects"].items():
        vocab = Vocab.unpack(unhex(wire))
        require(name == vocab.fingerprint, "vocabulary object identity mismatch")
        objects[name] = vocab
    history = History()
    for signed in obj["events"]:
        event = receipt.verify(canonical(signed), public)
        history.apply(event, objects)
        history.head = digest(canonical(signed))
    require(history.versions.keys() == objects.keys(), "unreferenced vocabulary")
    require(expected is None or history.head == expected, "registry has advanced or rolled back", "stale")
    return history


def commit(path, key, public, action, target=None, *, expected=None, parent=None, mode=None):
    """Validate old and proposed snapshots while holding a single-writer lock."""
    path = Path(path)
    require(action in ("init", "register", "activate", "rollback"), "unknown registry operation")
    with single_writer(path):
        require(not path.is_symlink(), "registry must be a regular file")
        if action == "init":
            require(not path.exists() and expected is None and isinstance(target, Vocab), "invalid init")
            history = History()
            obj = dict(version=1, objects={}, events=[])
            source, mode = None, "root"
        else:
            require(type(expected) is str, "expected current head is required")
            raw = read(path)
            history = verify(raw, public, expected)
            obj = parse(raw)
            source = history.active
        if action in ("init", "register"):
            require(isinstance(target, Vocab), "expected a vocabulary")
            if action == "register":
                source = parent
            obj["objects"][target.fingerprint] = target.pack().hex()
            target = target.fingerprint
        elif action == "rollback":
            require(history.stack, "no rollback available", "lineage")
            target, mode = history.stack[-1], "rollback"
        else:
            require(type(target) is str and target in history.policies, "unknown activation target")
            require(history.policies[target] == mode, "activation requires explicit migration mode",
                    "incompatible")
        event = dict(version=1, index=history.events, previous=history.head, action=action,
                     source=source, target=target, mode=mode)
        signed = parse(receipt.sign(event, key))
        obj["events"].append(signed)
        data = canonical(obj)
        result = verify(data, public)
        write(path, data, replace=action != "init")
        return result.describe()
