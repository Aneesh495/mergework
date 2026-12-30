import json
from .vocab import Vocab
from .diff import compare

if __name__ == "__main__":
    old = Vocab("bpe")
    print(json.dumps(compare(old, old.append(97, 98), b"ab")))
