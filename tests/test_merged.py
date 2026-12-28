"""`verify --merged`: a model with the adapter merged into its weights."""

from __future__ import annotations

from typing import Any

import pytest

from lora_check.cli import main
from lora_check.client import Client, EndpointError
from lora_check.fingerprint import Fingerprint
from lora_check.probes import Probe
from lora_check.report import render_verify
from lora_check.sim import Faults, SimConfig, SimServer, mock_transport, running_server
from lora_check.verify import FAIL, PASS, WARN, VerifyConfig, VerifyReport, run_verify_merged


class OneModel:
    """Serve one of the simulator's models as if it were the server's only model."""

    def __init__(self, served_as: str, source: str, **config: Any) -> None:
        self.sim = SimServer(SimConfig(adapters=("a1", "a2"), **config))
        self.served_as, self.source = served_as, source

    def handle(
        self, method: str, path: str, body: dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        if method == "GET":
            return 200, {"data": [{"id": self.served_as, "parent": None}]}
        assert body is not None
        if body["model"] != self.served_as:
            return 404, {"error": {"message": "no such model"}}
        return self.sim.handle(method, path, {**body, "model": self.source})


BASE = SimConfig().base_model


@pytest.fixture
def fingerprint(probes: list[Probe]) -> Fingerprint:
    return SimServer(SimConfig(adapters=("a1", "a2"))).reference_fingerprint(probes)


def _run(
    probes: list[Probe],
    app: OneModel,
    fingerprint: Fingerprint | None,
    original: OneModel | None = None,
    adapter: str = "a1",
) -> VerifyReport:
    client = Client("http://merged", transport=mock_transport(app))
    base = Client("http://original", transport=mock_transport(original)) if original else None
    config = VerifyConfig(probes=probes, fingerprint=fingerprint)
    return run_verify_merged(client, config, adapter, base_client=base)


@pytest.mark.parametrize("with_original", [True, False])
@pytest.mark.parametrize(
    ("source", "faults", "verdict", "cause", "advice"),
    [
        ("a1", Faults(), PASS, "match", None),
        (BASE, Faults(), FAIL, "adapter-ignored", "merge_and_unload"),
        ("a2", Faults(), FAIL, "wrong-adapter", "Merge"),
        ("a1", Faults(scale={"a1": 0.25}), FAIL, "wrong-scale", "adapter_config.json"),
        ("a1", Faults(scale={"a1": 2.0}), FAIL, "wrong-scale", "more than once"),
    ],
)
def test_merged_verdicts(
    probes: list[Probe],
    fingerprint: Fingerprint,
    with_original: bool,
    source: str,
    faults: Faults,
    verdict: str,
    cause: str,
    advice: str | None,
) -> None:
    app = OneModel("tuned", source, faults=faults)
    report = _run(probes, app, fingerprint, OneModel("original", BASE) if with_original else None)
    (merged,) = report.adapters
    assert (report.verdict, merged.checks["reference"].evidence["cause"]) == (verdict, cause)
    assert ("applied" in merged.checks) is with_original
    assert (report.to_json()["base"] is not None) is with_original
    text = " ".join(hint.text for hint in merged.advice)
    assert (advice in text) if advice else not text
    assert "--lora-target-modules" not in text  # serving options do not apply to a merged model
    for fmt in ("text", "markdown", "json"):
        assert "tuned" in render_verify(report, fmt)


def test_rounding_is_a_warning_without_the_original_and_a_pass_with_it(
    probes: list[Probe], fingerprint: Fingerprint
) -> None:
    class Shifted(OneModel):
        """Adds the same small numeric offset an engine's dtype would."""

        def handle(
            self, method: str, path: str, body: dict[str, Any] | None
        ) -> tuple[int, dict[str, Any]]:
            status, payload = super().handle(method, path, body)
            for choice in payload.get("choices", []):
                top = choice["logprobs"]["top_logprobs"][0]
                for i, token in enumerate(top):
                    top[token] += 0.04 if i % 2 else -0.04
            return status, payload

    alone = _run(probes, Shifted("tuned", "a1"), fingerprint)
    assert alone.verdict == WARN
    assert alone.adapters[0].checks["reference"].evidence["cause"] == "offset-unknown"
    assert "--base-server" in alone.adapters[0].checks["reference"].summary
    both = _run(probes, Shifted("tuned", "a1"), fingerprint, Shifted("original", BASE))
    assert both.verdict == PASS


def test_same_model_name_on_both_servers(probes: list[Probe], fingerprint: Fingerprint) -> None:
    report = _run(probes, OneModel("m", "a1"), fingerprint, OneModel("m", BASE))
    assert report.verdict == PASS
    assert report.base.name == "m (original)"


def test_without_fingerprint_only_applied_is_checked(probes: list[Probe]) -> None:
    good = _run(probes, OneModel("tuned", "a1"), None, OneModel("original", BASE))
    assert good.verdict == PASS
    assert any("No fingerprint" in note for note in good.notes)
    bad = _run(probes, OneModel("tuned", BASE), None, OneModel("original", BASE))
    assert bad.adapters[0].checks["applied"].status == FAIL
    assert "not merged" in bad.adapters[0].checks["applied"].summary


def test_input_errors(probes: list[Probe], fingerprint: Fingerprint) -> None:
    app = OneModel("tuned", "a1")
    with pytest.raises(EndpointError, match="fingerprint, the original model or both"):
        _run(probes, app, None)
    with pytest.raises(EndpointError, match="no adapter 'zz'"):
        _run(probes, app, fingerprint, adapter="zz")


def test_cli(tmp_path: Any, probes: list[Probe], fingerprint: Fingerprint) -> None:
    path = tmp_path / "fp.json"
    fingerprint.save(path)
    args = ["verify", "--fingerprint", str(path), "--quiet", "--base-url"]
    with (
        running_server(OneModel("tuned", "a1")) as good,
        running_server(OneModel("tuned", BASE)) as bad,
        running_server(OneModel("original", BASE)) as original,
    ):
        assert main([*args, good, "--merged", "a1"]) == 0
        assert main([*args, good, "--merged", "tuned=a1", "--base-server", original]) == 0
        assert main([*args, bad, "--merged", "a1"]) == 1
        assert main([*args, good, "--merged", "a1", "--adapter", "a1"]) == 2
        assert main([*args, good, "--base-server", original]) == 2
        assert main(["verify", "--base-url", good, "--merged", "a1"]) == 2
