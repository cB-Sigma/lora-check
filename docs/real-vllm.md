# lora-check against a real vLLM server

Recorded on 2026-12-28 with vLLM 0.36.0 (the CPU build), torch 2.16.0,
transformers 5.27.1 and peft 0.22.0, on a 4-core x86-64 Linux machine without
a GPU. Model: `HuggingFaceTB/SmolLM2-135M-Instruct`.

## Setup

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

## Result

```text
lora-check 0.1.0 - verify http://127.0.0.1:18100/v1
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
unmatched: FAIL
  applied   FAIL  indistinguishable from the base model on all 32 probes (max distance 0.0000 <=
                  threshold 0.0010, no consistent difference across repeats): the adapter has no
                  effect
  reference WARN  endpoint base model is 0.0494 from the reference base, comparable to the
                  adapter's own effect (0.1534): different base weights, quantisation, tokenizer
                  or prompt template - the adapter cannot be validated against this fingerprint
swapped-1: FAIL
  reference FAIL  endpoint matches adapter 'swapped-2' (d=0.0533), not this adapter (d=0.2722 to
                  the reference): adapters are swapped or mis-routed
swapped-2: FAIL
  reference FAIL  endpoint matches adapter 'swapped-1' (d=0.0547), not this adapter (d=0.2787 to
                  the reference): adapters are swapped or mis-routed

overall: FAIL
```

Reproduce it with [`scripts/real_vllm_check.py`](../scripts/real_vllm_check.py),
which exits 0 only when every adapter gets the expected verdict.

## What this does and does not show

- `unmatched` is a real vLLM behaviour. The other two faults were made by hand
  on the serving side, to see whether the tool names them; vLLM did what it was
  told.
- Without the fingerprint only `unmatched` fails: `quarter-scale` and the
  swapped pair pass, as documented.
- The REFERENCE warning for `unmatched` is caution, not a miss. The server ran
  in bfloat16 and the reference in float32, which moved the base model by
  0.049 nats, about a third of that adapter's own effect. With adapters four
  times weaker, about 0.05 nats, every REFERENCE check ended in that warning.
- Not covered: GPUs, quantised models, trained adapters, large batches, more
  than one replica, and SGLang. The CPU server was perfectly repeatable, so
  this says nothing about noisy endpoints.
