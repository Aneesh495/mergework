"""Convert one persisted path through a checked byte bridge."""
from .diff import boundaries, compare, continuity
from .encode import decode, encode
from .files import require


def transduce(old, new, ids, *, reencode=False):
    require(type(ids) is list, "expected token list")
    raw = decode(old, ids)
    canonical = encode(old, raw)
    require(canonical == ids, "source path is not a canonical encoding", "incompatible")
    require(continuity(old, new) or reencode, "explicit reencode required", "incompatible")
    diff = compare(old, new, raw)
    result = diff["new"]
    require(decode(new, result) == raw, "target path lost bytes")
    return dict(raw=raw.hex(), old=old.fingerprint, new=new.fingerprint,
                source_offsets=boundaries(old, ids), target_offsets=boundaries(new, result),
                needs_repair=not diff["reusable"], diff=diff)
