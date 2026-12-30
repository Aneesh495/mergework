"""Small-corpus optimizer oracles. The input bounds keep enumeration finite."""
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise

from .files import bounded
from .vocab import BASE, BYTE_PIECES, MAX_PIECE, Vocab


def rank_fit(corpus, size):
    """Recount the entire raw corpus, matching by literal piece contents."""
    bounded(corpus.size, 1, 4096)
    bounded(size, BASE, BASE + 128)
    pieces = list(BYTE_PIECES)
    ranks = []
    while len(pieces) < size:
        counts = defaultdict(int)
        for raw, weight in corpus.counts.items():
            tokens = list(raw)
            for rank, pair in enumerate(ranks, BASE):
                out = []
                for token in tokens:
                    if out and (out[-1], token) == pair:
                        out[-1] = rank
                    else:
                        out.append(token)
                tokens = out
            for a, b in pairwise(tokens):
                word = pieces[a] + pieces[b]
                if word not in pieces and len(word) <= MAX_PIECE:
                    counts[a, b] += weight
        if not counts:
            break
        score = max(counts.values())
        chosen = min(pair for pair in counts if counts[pair] == score)
        ranks.append(chosen)
        pieces.append(pieces[chosen[0]] + pieces[chosen[1]])
    return Vocab("bpe", tuple(pieces), tuple(ranks))


def enumerated_counts(raw, pieces, weights):
    """Rational path probabilities give an oracle for small equal-score cases."""
    bounded(len(raw), 0, 10)
    total = sum(weights)
    mass = Fraction()
    expected = defaultdict(Fraction)
    candidates = [(i, word, Fraction(weights[i], total)) for i, word in enumerate(pieces) if word]
    stack = [(0, (), Fraction(1))]
    while stack:
        cursor, path, probability = stack.pop()
        if cursor == len(raw):
            mass += probability
            for i in path:
                expected[i] += probability
        else:
            for i, word, weight in candidates:
                if raw.startswith(word, cursor):
                    stack.append((cursor + len(word), path + (i,), probability * weight))
    return {i: count / mass for i, count in expected.items()}


def unigram_fit(corpus, size):
    bounded(corpus.size, 1, 128)
    bounded(size, BASE, BASE + 16)
    limit = size - BASE
    words = defaultdict(int)
    for raw, weight in corpus.counts.items():
        bounded(len(raw), 0, 10)
        for width in range(2, 9):
            for start in range(len(raw) - width + 1):
                words[raw[start:start+width]] += weight
    order = sorted(words, key=lambda word: ((1 - len(word)) * words[word], word))
    pieces = list(BYTE_PIECES) + order[:2*limit]
    weights = [1]*256 + [0]*4 + [1+words[word] for word in pieces[BASE:]]
    for iteration in range(6):
        counts = defaultdict(Fraction)
        for raw, n in corpus.counts.items():
            for i, value in enumerated_counts(raw, pieces, weights).items():
                counts[i] += n * value
        weights = [max(1, round(counts[i]*1000)) if word else 0 for i, word in enumerate(pieces)]
        order = sorted(range(BASE, len(pieces)), key=lambda i: (-weights[i], pieces[i]))
        chosen = list(range(BASE)) + order[:limit*(2 if iteration < 2 else 1)]
        pieces = [pieces[i] for i in chosen]
        weights = [weights[i] for i in chosen]
    return Vocab("unigram", tuple(pieces), weights=tuple(weights))
