# Independent domain shards

The eight locale files are samples from the CLDR main locale records, copyright © 1991-2025 Unicode, Inc. The [Unicode License V3](../LICENSE) applies. These examples cover names, dates, numeric patterns and units. The extractor excludes draft entries, inherited placeholders and multi-line strings. It sorts unique values by SHA-256 and keeps 256 per locale.

The four English code files hold the first 256 nonblank lines of at most 256 bytes from the respective CPython modules. Copyright Python Software Foundation. See [PSF-LICENSE](PSF-LICENSE). Indentation is retained. These are line samples, so there is no guarantee of executable programs.

[The freeze](freeze.json) lists upstream paths, exact revisions and original and derived hashes. Use `python -m tools.domains` to refresh. Keep these domains separate from the annotation training split when measuring transfer.
