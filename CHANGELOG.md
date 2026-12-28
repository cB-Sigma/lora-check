# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-28

### Added

- `verify --merged [SERVED=]NAME`: check a model that has an adapter merged into
  its weights, against the fingerprint and, with `--base-server`, against the
  original model.
- Advice after a failed check: likely reasons and what to try, marked `known`
  when the measurements establish them. In text, Markdown and JSON reports
  (`advice`).
- `scripts/real_vllm_check.py` now also applies the advice and checks again, and
  covers merged models; output in `docs/real-vllm.md`.

### Changed

- In JSON reports `base` is `null` when a merged model was checked without the
  original model.

## [0.1.0] - 2026-12-28

First public version.

### Added

- `lora-check verify`: black-box probing of an OpenAI-compatible endpoint with
  the checks APPLIED, DISTINCT, STABLE, CACHE (`--cache-salt`) and REFERENCE
  (`--fingerprint`); adapter discovery from `/v1/models`; noise calibration
  from repeated requests; text, JSON and Markdown reports; CI exit codes.
- `lora-check fingerprint`: reference next-token distributions computed with
  transformers + PEFT, including mis-application variants (other scales,
  `rank_pattern`/`alpha_pattern` ignored, rsLoRA ignored).
- `lora-check lint`: static checks of `adapter_config.json` and the
  safetensors header for local directories and Hub repositories, against a
  base checkpoint and against sourced vLLM and SGLang rules.
- `lora-check mine`: selection of the most sensitive probes from a fingerprint.
- `lora-check sim` and `--demo`: a simulated multi-LoRA server with injectable
  faults, used for the demo, the tests and the evaluation table.

### Known limitations

- Run against one real engine only, vLLM 0.36.0 on CPU; not against SGLang.
- Endpoints without log-probs are not supported.
