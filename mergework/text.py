"""Unicode policy and offset projection. Byte ranges are half-open."""
import codecs
import unicodedata

import regex

from .encode import encode, decode
from .files import Error, MAX_INPUT, bounded, require
from .vocab import BOS, EOS, PAD, SPECIAL

GRAPHEME = regex.compile(r"\X")
MARKER = regex.compile("|".join(map(regex.escape, SPECIAL)))


def normalize(text, policy):
    require(type(text) is str, "expected Unicode string")
    require(policy in ("nfc", "identity"), "bad policy")
    try:
        raw = text.encode()
    except UnicodeEncodeError as exc:
        raise Error("unicode", "surrogates are invalid text") from exc
    bounded(len(raw), 0, MAX_INPUT)
    result = []
    spans = []
    start = offset = 0
    for match in GRAPHEME.finditer(text):
        cluster = match.group()
        value = unicodedata.normalize("NFC", cluster) if policy == "nfc" else cluster
        result.append(value)
        end = start + len(cluster.encode())
        next_offset = offset + len(value.encode())
        spans.append((start, end, offset, next_offset))
        start, offset = end, next_offset
    norm = "".join(result)
    require(policy == "identity" or norm == unicodedata.normalize("NFC", text),
            "normalization crosses grapheme boundary", "unicode")
    bounded(offset, 0, MAX_INPUT)
    return norm, spans


def inspect(vocab, text, *, route=False):
    norm, spans = normalize(text, vocab.policy)
    ids, trace = [], []
    pos = offset = 0
    for match in MARKER.finditer(norm) if route else ():
        data = norm[pos:match.start()].encode()
        ids.extend(encode(vocab, data))
        ids.append(256 + SPECIAL.index(match.group()))
        pos = match.end()
    ids.extend(encode(vocab, norm[pos:].encode(), trace=trace if not route else None))
    require(decode(vocab, ids, specials=route) == norm.encode(), "normalization mismatch")
    tokens = []
    index = 0
    for token in ids:
        piece = vocab.pieces[token] or SPECIAL[token-256].encode()
        end = offset + len(piece)
        while spans[index][3] <= offset:
            index += 1
        last = index
        while spans[last][3] < end:
            last += 1
        tokens.append(dict(id=token, hex=piece.hex(), norm=[offset, end],
                           raw=[spans[index][0], spans[last][1]], graphemes=[index, last+1],
                           exact=offset == spans[index][2] and end == spans[last][3]))
        offset = end
    return dict(normalized=norm, ids=ids, tokens=tokens, clusters=spans, trace=trace)


def batch(vocab, texts, width, *, truncate=False):
    """Reserve BOS and EOS first. Preserve complete graphemes when truncating."""
    bounded(width, 2, 4096)
    rows = []
    for text in texts:
        bounded((len(rows)+1) * width, 1, MAX_INPUT)
        result = inspect(vocab, text)
        ids = result["ids"]
        clipped = len(ids) + 2 > width
        if clipped:
            require(truncate, "sequence exceeds width", "budget")
            ends = {s[3] for s in result["clusters"]}
            count = max((i+1 for i, t in enumerate(result["tokens"][:width-2])
                         if t["norm"][1] in ends), default=0)
            ids = ids[:count]
        length = len(ids) + 2
        rows.append(dict(ids=[BOS, *ids, EOS] + [PAD] * (width-length),
                         mask=[1]*length + [0]*(width-length), truncated=clipped))
    return rows


class TextDecoder:
    def __init__(self, vocab):
        self.vocab = vocab
        self.codec = codecs.getincrementaldecoder("utf-8")("strict")
        self.closed = False
        self.bytes = 0

    def feed(self, ids, *, final=False):
        require(not self.closed, "decoder closed")
        data = decode(self.vocab, ids)
        bounded(self.bytes + len(data), 0, MAX_INPUT)
        self.bytes += len(data)
        try:
            text = self.codec.decode(data, final=final)
        except UnicodeDecodeError as exc:
            self.closed = True
            raise Error("unicode", "invalid or incomplete UTF-8") from exc
        self.closed = final
        return text
