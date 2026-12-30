# Methods and limitations

[The protocol](../tools/plan.py) fixes eight CLDR shards, four prompts and a seed before training. Locale order is English, Spanish, German, French, Japanese, Arabic, Chinese and Hindi. The old recipe weights the first four by four and the last four by one. The extension reverses the emphasis with weights one and six. The update changes both budget and mix, so this comparison cannot isolate either effect.

Each shard contributes 192 training records and 64 held-out records. The separate synthetic code, formula and whitespace inputs exercise data formats. Each latency sample wraps one encode call with a monotonic nanosecond timer. The capture retains the first measurement. The RSS value is the process high-water mark, including earlier work. The rare rate is the share of tokens occurring once in the stratum. A repeatable workload does not imply repeatable timing.

The initial Transformer makes one pass through the 1,536 rows. The old arm continues on the original cache. The warm arm starts from the same saved weights and the repaired cache. The cold arm makes two passes from random initialization on the new cache. All use the same byte sequence schedule and SGD at 0.025. Report the summed negative log likelihood, including EOS, divided by the number of held-out bytes and ln(2).

The [checker](../tools/verify.py) reruns fitting, validates cache hashes and replays every generated path. Its [separate forward pass](../tools/replay.py) calculates likelihoods from the saved tensors. Recomputed hashes cannot rescue an altered token count, boundary, loss, evaluation budget or generation. Timing and RSS are recorded observations. The verifier can check their shape and range.

The eight-language workload covers short annotation text. Different documents, larger models, longer contexts and alternate seeds could reverse the ranking. Overlap across locales is possible. Exact reproducibility of floating-point updates across different BLAS libraries is untested. The fixed experiment measures token and likelihood changes only.
