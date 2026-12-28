# lora-check against a real vLLM server

Recorded on 2026-12-28 with vLLM 0.36.0 (the CPU build), torch 2.16.0,
transformers 5.27.1 and peft 0.22.0, on a 4-core x86-64 Linux machine without
a GPU. Model: `HuggingFaceTB/SmolLM2-135M-Instruct`.

## Adapters: setup

The server was started with `--lora-target-modules q_proj v_proj` and six
adapters. All of them have random, non-zero weights; none was trained. Each
shifts the model's answers by 0.15 to 0.23 nats on average.

| Adapter | What was done to it | Expected |
|---|---|---|
| `healthy-1`, `healthy-2` | nothing | PASS |
| `unmatched` | targets `down_proj`, which the server was not configured for ([vllm#55193](https://github.com/vllm-project/vllm/issues/55193)) | FAIL |
| `quarter-scale` | served with `lora_alpha` divided by four | FAIL |
| `swapped-1`, `swapped-2` | each name points at the other's directory | FAIL |

vLLM loaded all six, listed them in `/v1/models`, answered requests for them
with HTTP 200, and its log at the default level had no warning about
`unmatched`. Its answers were identical to the base model's.

## Adapters: result

```text
lora-check 0.2.0 - verify http://127.0.0.1:18100/v1
base model: HuggingFaceTB/SmolLM2-135M-Instruct   adapters: 6   probes: 32 x 3 repeats   requests: 1582
run-to-run noise (mean |dlogprob|, p90): base 0.0000, healthy-1 0.0000, healthy-2 0.0000, quarter-scale 0.0000, unmatched 0.0000, swapped-1 0.0000, swapped-2 0.0000

MODEL                                       APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
healthy-1                                   PASS     PASS      PASS    PASS   PASS       PASS
healthy-2                                   PASS     PASS      PASS    PASS   PASS       PASS
quarter-scale                               PASS     PASS      PASS    PASS   FAIL       FAIL
unmatched                                   FAIL     PASS      PASS    PASS   WARN       FAIL
swapped-1                                   PASS     PASS      PASS    PASS   FAIL       FAIL
swapped-2                                   PASS     PASS      PASS    PASS   FAIL       FAIL
HuggingFaceTB/SmolLM2-135M-Instruct (base)  -        -         PASS    PASS   PASS       PASS

quarter-scale: FAIL
  reference FAIL  endpoint matches variant 'scale=0.25' (d=0.0518), not the reference (d=0.1784 to
                  the reference): the adapter applied at 0.25x its intended scale
  what to try
    likely  Compare adapter_config.json in the served copy with the trained one, which has r=8,
            lora_alpha=16, use_rslora=False.
unmatched: FAIL
  applied   FAIL  indistinguishable from the base model on all 32 probes (max distance 0.0000 <=
                  threshold 0.0010, no consistent difference across repeats): the adapter has no
                  effect
  reference WARN  endpoint base model is 0.0494 from the reference base, comparable to the
                  adapter's own effect (0.1534): different base weights, quantisation, tokenizer
                  or prompt template - the adapter cannot be validated against this fingerprint
  what to try
    known   The adapter file is fine: under PEFT it moves the answers by 0.1534 nats. The problem
            is on the serving side.
    likely  vLLM may not be set up for the modules this adapter changes. If it was started with
            --lora-target-modules, that list must include: down_proj.
    likely  The module names in the adapter may not line up with the served model. Run `lora-check
            lint ADAPTER --base BASE_MODEL` to compare them. For text adapters on multimodal
            models, use vLLM 0.33.0 or later.
    likely  The engine may not support LoRA on this model family. Try its newest release. As a way
            round it, merge the adapter into the model and check that with `--merged`.
swapped-1: FAIL
  reference FAIL  endpoint matches adapter 'swapped-2' (d=0.0533), not this adapter (d=0.2722 to
                  the reference): adapters are swapped or mis-routed
  what to try
    likely  'swapped-1' answers as 'swapped-2'. Check the name=path pairs in --lora-modules. The
            server says it loaded 'swapped-1' from /tmp/run/swapped-2.
    likely  If adapters were swapped while running, restart the server and check again.
swapped-2: FAIL
  reference FAIL  endpoint matches adapter 'swapped-1' (d=0.0547), not this adapter (d=0.2787 to
                  the reference): adapters are swapped or mis-routed
  what to try
    likely  'swapped-2' answers as 'swapped-1'. Check the name=path pairs in --lora-modules. The
            server says it loaded 'swapped-2' from /tmp/run/swapped-1.
    likely  If adapters were swapped while running, restart the server and check again.

overall: FAIL
```

## Adapters: after following the advice

The server was started again with `down_proj` added to `--lora-target-modules`,
the original `lora_alpha`, and each name pointing at its own directory. The
fingerprint was made again with `--dtype bfloat16`, the server's format; with
the float32 one, `unmatched` was applied but still ended in the REFERENCE
warning above.

```text
lora-check 0.2.0 - verify http://127.0.0.1:18100/v1
base model: HuggingFaceTB/SmolLM2-135M-Instruct   adapters: 6   probes: 32 x 3 repeats   requests: 1582
run-to-run noise (mean |dlogprob|, p90): base 0.0000, healthy-1 0.0000, healthy-2 0.0000, quarter-scale 0.0000, unmatched 0.0000, swapped-1 0.0000, swapped-2 0.0000

MODEL                                       APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
healthy-1                                   PASS     PASS      PASS    PASS   PASS       PASS
healthy-2                                   PASS     PASS      PASS    PASS   PASS       PASS
quarter-scale                               PASS     PASS      PASS    PASS   PASS       PASS
unmatched                                   PASS     PASS      PASS    PASS   PASS       PASS
swapped-1                                   PASS     PASS      PASS    PASS   PASS       PASS
swapped-2                                   PASS     PASS      PASS    PASS   PASS       PASS
HuggingFaceTB/SmolLM2-135M-Instruct (base)  -        -         PASS    PASS   PASS       PASS


overall: PASS
```

## Merged models

Three copies of the model were served, each on its own server: `merged-ok` has
`healthy-1` merged in with `merge_and_unload()`, `merged-quarter` has the
adapter with `lora_alpha` divided by four, and `not-merged` is the original
model under another name. The fingerprint is the float32 one.

| Model | With `--base-server` | Without |
|---|---|---|
| `merged-ok` | PASS | WARN: closest to the reference, cannot rule out a small error |
| `merged-quarter` | FAIL: applied at 0.25x | FAIL: merged at 0.25x |
| `not-merged` | FAIL: not merged | FAIL: not merged |

```text
lora-check 0.2.0 - verify http://127.0.0.1:18101/v1
base model: HuggingFaceTB/SmolLM2-135M-Instruct   adapters: 1   probes: 32 x 3 repeats   requests: 194
run-to-run noise (mean |dlogprob|, p90): base 0.0000, merged-ok 0.0000

MODEL                                       APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
merged-ok                                   PASS     -         -       -      PASS       PASS
HuggingFaceTB/SmolLM2-135M-Instruct (base)  -        -         -       -      PASS       PASS


overall: PASS
```

```text
lora-check 0.2.0 - verify http://127.0.0.1:18101/v1
base model: (not given)   adapters: 1   probes: 32 x 3 repeats   requests: 97
run-to-run noise (mean |dlogprob|, p90): merged-ok 0.0000

MODEL      APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
merged-ok  -        -         -       -      WARN       WARN

merged-ok: WARN
  reference WARN  closest to the reference (d=0.0366, next is variant 'scale=0.75' at d=0.0646),
                  but not within tolerance. Without the original model, rounding cannot be told
                  from a small merge error. Serve the original model too and pass --base-server to
                  settle it

note: No original model: small merge errors cannot be told from rounding (--base-server).

overall: WARN
```

```text
lora-check 0.2.0 - verify http://127.0.0.1:18102/v1
base model: HuggingFaceTB/SmolLM2-135M-Instruct   adapters: 1   probes: 32 x 3 repeats   requests: 194
run-to-run noise (mean |dlogprob|, p90): base 0.0000, merged-quarter 0.0000

MODEL                                       APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
merged-quarter                              PASS     -         -       -      FAIL       FAIL
HuggingFaceTB/SmolLM2-135M-Instruct (base)  -        -         -       -      PASS       PASS

merged-quarter: FAIL
  reference FAIL  endpoint matches variant 'scale=0.25' (d=0.0406), not the reference (d=0.1834 to
                  the reference): the adapter applied at 0.25x its intended scale; estimated scale
                  0.26x (R2=0.70)
  what to try
    likely  Compare adapter_config.json in the merged copy with the trained one, which has r=8,
            lora_alpha=16, use_rslora=False.

overall: FAIL
```

```text
lora-check 0.2.0 - verify http://127.0.0.1:18102/v1
base model: (not given)   adapters: 1   probes: 32 x 3 repeats   requests: 97
run-to-run noise (mean |dlogprob|, p90): merged-quarter 0.0000

MODEL           APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
merged-quarter  -        -         -       -      FAIL       FAIL

merged-quarter: FAIL
  reference FAIL  endpoint is much closer to variant 'scale=0.25' (d=0.0406) than to the reference
                  (d=0.1834): merged at 0.25x its intended strength
  what to try
    likely  Compare adapter_config.json in the merged copy with the trained one, which has r=8,
            lora_alpha=16, use_rslora=False.

note: No original model: small merge errors cannot be told from rounding (--base-server).

overall: FAIL
```

```text
lora-check 0.2.0 - verify http://127.0.0.1:18103/v1
base model: HuggingFaceTB/SmolLM2-135M-Instruct   adapters: 1   probes: 32 x 3 repeats   requests: 194
run-to-run noise (mean |dlogprob|, p90): base 0.0000, not-merged 0.0000

MODEL                                       APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
not-merged                                  FAIL     -         -       -      FAIL       FAIL
HuggingFaceTB/SmolLM2-135M-Instruct (base)  -        -         -       -      PASS       PASS

not-merged: FAIL
  applied   FAIL  indistinguishable from the base model on all 32 probes (max distance 0.0000 <=
                  threshold 0.0010, no consistent difference across repeats): the adapter was not
                  merged into this model
  reference FAIL  endpoint matches the BASE model (d=0.0403), not the adapter (d=0.2069 to the
                  reference): the adapter was not merged into the model being served
  what to try
    known   The adapter file is fine: under PEFT it moves the answers by 0.2061 nats. The problem
            is in the merge or in what is served.
    likely  The original weights were saved or served instead of the merged ones.
            `merge_and_unload()` returns the merged model: save that return value together with
            the tokenizer, and check the path the server was started with.

overall: FAIL
```

```text
lora-check 0.2.0 - verify http://127.0.0.1:18103/v1
base model: (not given)   adapters: 1   probes: 32 x 3 repeats   requests: 97
run-to-run noise (mean |dlogprob|, p90): not-merged 0.0000

MODEL       APPLIED  DISTINCT  STABLE  CACHE  REFERENCE  VERDICT
not-merged  -        -         -       -      FAIL       FAIL

not-merged: FAIL
  reference FAIL  endpoint is much closer to base model (d=0.0403) than to the reference
                  (d=0.2069): the adapter was not merged into the model being served
  what to try
    known   The adapter file is fine: under PEFT it moves the answers by 0.2061 nats. The problem
            is in the merge or in what is served.
    likely  The original weights were saved or served instead of the merged ones.
            `merge_and_unload()` returns the merged model: save that return value together with
            the tokenizer, and check the path the server was started with.

note: No original model: small merge errors cannot be told from rounding (--base-server).

overall: FAIL
```

Reproduce all of it with [`scripts/real_vllm_check.py`](../scripts/real_vllm_check.py),
which exits 0 only when every model gets the expected verdict.

## What this does and does not show

- `unmatched` is a real vLLM behaviour. The other faults were made by hand, to
  see whether the tool names them; vLLM did what it was told.
- The advice was followed by someone who knew what had been broken. That it
  fits these faults says nothing about faults it has no entry for.
- Without a fingerprint only `unmatched` fails: `quarter-scale` and the swapped
  pair pass, as documented.
- In the first run the server used bfloat16 and the fingerprint float32, which
  moved the base model by 0.049 nats, about a third of the weakest adapter's
  effect. With adapters four times weaker, about 0.05 nats, every REFERENCE
  check ended in a warning.
- Not covered: GPUs, quantised models, trained adapters, large batches, more
  than one replica, and SGLang. The CPU server was perfectly repeatable, so
  this says nothing about noisy endpoints.
