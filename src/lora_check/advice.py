"""Turn failed checks into likely reasons and things to try.

The endpoint is a black box: its start-up options and logs are not visible
from outside.  Each hint therefore says whether the measurements establish it
(``certain``) or whether it is a known cause that fits (not ``certain``).
Engine facts and their sources are listed in docs/engines.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_EMBEDDINGS = ("embed_tokens", "lm_head", "wte", "embed_in", "embed_out", "output")


@dataclass(frozen=True)
class Hint:
    """One reason and what to do about it."""

    text: str
    certain: bool = False

    def to_json(self) -> dict[str, Any]:
        return {"text": self.text, "certain": self.certain}


@dataclass
class Case:
    """What is known about one failing model."""

    name: str
    engine: str = "vllm"
    merged: bool = False
    failed: Mapping[str, str] = field(default_factory=dict)
    """Check name -> cause, for the checks that did not pass."""
    config: Mapping[str, Any] = field(default_factory=dict)
    """The adapter's PEFT config as stored in the fingerprint, if any."""
    effect: float | None = None
    """Mean effect of the adapter under PEFT, in nats, if a fingerprint has it."""
    min_effect: float = 1e-3
    scale: float | None = None
    """Relative strength the endpoint appears to use."""
    variant: str | None = None
    match: str | None = None
    """The other adapter whose answers the endpoint gives."""
    root: str | None = None
    """Where the server says it loaded the adapter from."""
    twins: Mapping[str, str | None] = field(default_factory=dict)
    """Identically behaving adapters and where they were loaded from."""


def _targets(config: Mapping[str, Any]) -> list[str]:
    targets = config.get("target_modules")
    if isinstance(targets, str) or not isinstance(targets, Sequence):
        return []  # a regular expression names no list of modules
    return sorted({str(t).rsplit(".", 1)[-1] for t in targets})


def _strength(config: Mapping[str, Any]) -> str:
    if config.get("r") is None or config.get("lora_alpha") is None:
        return "r, lora_alpha and use_rslora"
    return (
        f"r={config['r']}, lora_alpha={config['lora_alpha']}, "
        f"use_rslora={bool(config.get('use_rslora'))}"
    )


def _not_applied(case: Case) -> list[Hint]:
    if case.effect is not None and case.effect <= case.min_effect:
        return [
            Hint(
                f"The adapter itself does nothing: under PEFT it moves the answers by only "
                f"{case.effect:.4f} nats. Check that the trained weights were saved; PEFT starts "
                "lora_B at zero, so an untrained adapter has no effect.",
                certain=True,
            )
        ]
    hints: list[Hint] = []
    if case.effect is not None:
        hints.append(
            Hint(
                f"The adapter file is fine: under PEFT it moves the answers by {case.effect:.4f} "
                "nats. The problem is "
                + ("in the merge or in what is served." if case.merged else "on the serving side."),
                certain=True,
            )
        )
    if case.merged:
        hints.append(
            Hint(
                "The original weights were saved or served instead of the merged ones. "
                "`merge_and_unload()` returns the merged model: save that return value together "
                "with the tokenizer, and check the path the server was started with."
            )
        )
        return hints
    targets = _targets(case.config)
    listed = " ".join(targets) if targets else "every module in the adapter's target_modules"
    if case.engine == "vllm" and targets and all(t in _EMBEDDINGS for t in targets):
        hints.append(
            Hint(
                f"This adapter only changes {listed}, which vLLM skips by default. "
                "Start it with --enable-lora-embedding-modules."
            )
        )
    elif case.engine in ("vllm", "sglang"):
        engine = "vLLM" if case.engine == "vllm" else "SGLang"
        hints.append(
            Hint(
                f"{engine} may not be set up for the modules this adapter changes. If it was "
                f"started with --lora-target-modules, that list must include: {listed}."
            )
        )
    if case.engine == "sglang":
        hints.append(
            Hint(
                "The request may not select the adapter. SGLang documents the model name "
                "`base-model:adapter-name`."
            )
        )
    hints.append(
        Hint(
            "The module names in the adapter may not line up with the served model. Run "
            "`lora-check lint ADAPTER --base BASE_MODEL` to compare them."
            + (
                " For text adapters on multimodal models, use vLLM 0.33.0 or later."
                if case.engine == "vllm"
                else ""
            )
        )
    )
    hints.append(
        Hint(
            "The engine may not support LoRA on this model family. Try its newest release. As a "
            "way round it, merge the adapter into the model and check that with `--merged`."
        )
    )
    return hints


def _wrong_scale(case: Case) -> list[Hint]:
    amount = f" at {case.scale:.3g}x" if case.scale is not None else ""
    if case.variant == "patterns-ignored":
        return [
            Hint(
                "rank_pattern/alpha_pattern were ignored. vLLM reads them from 0.32.0 on; "
                "otherwise fold each module's scale into lora_B and use one lora_alpha."
            )
        ]
    if case.variant == "rslora-ignored":
        return [
            Hint(
                "use_rslora was ignored. Use an engine release that reads it, or set lora_alpha to "
                "lora_alpha * sqrt(r) and use_rslora to false."
            )
        ]
    hints = [
        Hint(
            f"Compare adapter_config.json in the {'merged' if case.merged else 'served'} copy "
            f"with the trained one, which has {_strength(case.config)}."
        )
    ]
    if case.merged and case.scale is not None and case.scale > 1.5:
        hints.insert(
            0, Hint(f"The adapter may have been applied more than once{amount}: merge it once.")
        )
    return hints


def _wrong_adapter(case: Case) -> list[Hint]:
    if case.merged:
        return [Hint(f"Merge {case.name!r} instead of {case.match!r}, then serve that copy.")]
    where = f" The server says it loaded {case.name!r} from {case.root}." if case.root else ""
    option = {
        "vllm": "the name=path pairs in --lora-modules",
        "sglang": "the name=path pairs in --lora-paths",
    }.get(case.engine, "which path each adapter name points to")
    return [
        Hint(f"{case.name!r} answers as {case.match!r}. Check {option}.{where}"),
        Hint("If adapters were swapped while running, restart the server and check again."),
    ]


def _distinct(case: Case) -> list[Hint]:
    same = [t for t, root in case.twins.items() if root and root == case.root]
    if same:
        names = ", ".join(repr(t) for t in same)
        return [
            Hint(
                f"The server loaded {case.name!r} and {names} from the same place: {case.root}. "
                "Give each name its own path.",
                certain=True,
            )
        ]
    return [
        Hint("Compare the adapter files behind these names; one may be a copy of the other."),
        Hint("If their APPLIED check fails too, fix that first: ignored adapters all look alike."),
    ]


def _stable(case: Case) -> list[Hint]:
    hints = [
        Hint(
            "Answers depend on which other requests are being served, which points to a fault in "
            "the engine. Try its newest release."
        )
    ]
    if case.engine == "vllm":
        hints.append(
            Hint(
                "To narrow it down on vLLM, repeat with --enforce-eager and with "
                "--data-parallel-size 1; earlier faults of this kind disappeared with one of them."
            )
        )
    hints.append(Hint("Until it is fixed, serve one adapter per server, or merge the adapter."))
    return hints


def _cache(_: Case) -> list[Hint]:
    return [
        Hint(
            "The prefix cache holds answers from other weights. Restart the server, and load "
            "updated weights under a new adapter name instead of reusing the old one."
        )
    ]


def _base_mismatch(_: Case) -> list[Hint]:
    return [
        Hint(
            "The server may use another number format than the fingerprint, which is made in float32 "
            "by default. Make it again in the server's, for example with "
            "`lora-check fingerprint --dtype bfloat16`."
        ),
        Hint(
            "Otherwise the base model differs: check its name, revision and quantisation, and that "
            "the prompt template is the same on both sides."
        ),
    ]


def advise(case: Case) -> list[Hint]:
    """Likely reasons for the failures in ``case``, most useful first."""
    reference = case.failed.get("reference")
    hints: list[Hint] = []
    if "applied" in case.failed or reference == "adapter-ignored":
        hints += _not_applied(case)
    elif reference in ("wrong-scale", "wrong-application"):
        hints += _wrong_scale(case)
    elif reference == "wrong-adapter":
        hints += _wrong_adapter(case)
    elif reference == "base-mismatch":
        hints += _base_mismatch(case)
    elif reference == "unknown-mismatch":
        hints.append(
            Hint(
                "The answers fit none of the known mistakes. Check the adapter version, the "
                "tokenizer and the prompt template, then make a new fingerprint."
            )
        )
    for check, reasons in (("distinct", _distinct), ("stable", _stable), ("cache", _cache)):
        if check in case.failed:
            hints += reasons(case)
    return hints
