# Unicode CLDR annotations

Copyright © 1991-2025 Unicode, Inc. See [LICENSE](LICENSE) for the Unicode License V3 and permission notice. The source is the [pinned CLDR repository](https://github.com/unicode-org/cldr/tree/11299982335beb974c1c63c45265184e759c0f41/common/annotations).

Each shard contains 256 distinct non-draft annotation strings, including names and keyword lists. Sort by SHA-256 of the UTF-8 text. Fit on the first 192, evaluate on the last 64. These short strings describe symbols and emoji. They give limited evidence about prose or code. The XML and extracted text hashes are in [freeze.json](freeze.json). Run `python tools/freeze.py` to reproduce the extraction.
