"""What the tool suggests when a check fails."""

from __future__ import annotations

import pytest

from lora_check.advice import Case, advise

CONFIG = {"r": 8, "lora_alpha": 16, "target_modules": ["model.layers.0.mlp.down_proj", "q_proj"]}


def _text(case: Case) -> str:
    return " ".join(hint.text for hint in advise(case))


def test_untrained_adapter_is_the_only_reason_given() -> None:
    hints = advise(Case("a", failed={"applied": ""}, config=CONFIG, effect=0.0))
    assert [h.certain for h in hints] == [True]
    assert "untrained" in hints[0].text


def test_ignored_adapter_names_its_modules() -> None:
    case = Case("a", failed={"applied": "", "reference": "adapter-ignored"}, config=CONFIG)
    assert "must include: down_proj q_proj." in _text(case)
    assert not any(h.certain for h in advise(case))  # nothing is proven without a fingerprint
    case.effect = 0.3
    assert advise(case)[0].certain


def test_embedding_only_adapter_on_vllm() -> None:
    config = {"target_modules": ["lm_head"]}
    assert "--enable-lora-embedding-modules" in _text(
        Case("a", "vllm", False, {"applied": ""}, config)
    )
    assert "--enable-lora-embedding-modules" not in _text(
        Case("a", "sglang", False, {"applied": ""}, config)
    )


@pytest.mark.parametrize("engine", ["sglang", "openai"])
def test_vllm_options_are_not_suggested_for_other_engines(engine: str) -> None:
    for failed in ({"applied": ""}, {"stable": ""}, {"reference": "wrong-adapter"}):
        text = _text(Case("a", engine, failed=failed, match="b"))
        assert "vLLM" not in text
        assert "--lora-modules" not in text


def test_same_path_behind_two_names_is_certain() -> None:
    case = Case("a", failed={"distinct": ""}, root="/x", twins={"b": "/x", "c": "/y"})
    (hint,) = advise(case)
    assert hint.certain
    assert "'b'" in hint.text
    assert "'c'" not in hint.text
    case.twins = {"c": "/y"}
    assert not any(h.certain for h in advise(case))


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("patterns-ignored", "0.32.0"),
        ("rslora-ignored", "use_rslora"),
        ("scale=0.25", "r=8, lora_alpha=16"),
    ],
)
def test_wrong_strength(variant: str, expected: str) -> None:
    failed = {"reference": "wrong-scale"}
    assert expected in _text(Case("a", failed=failed, config=CONFIG, variant=variant, scale=0.25))


@pytest.mark.parametrize(
    "failed",
    [
        {"stable": ""},
        {"cache": ""},
        {"reference": "base-mismatch"},
        {"reference": "unknown-mismatch"},
    ],
)
def test_every_failure_has_advice(failed: dict[str, str]) -> None:
    assert advise(Case("a", failed=failed))


def test_nothing_failed() -> None:
    assert advise(Case("a")) == []
