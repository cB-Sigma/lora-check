"""Run ``lora-check verify`` against real vLLM servers with good and broken adapters.

Creates six small LoRA adapters with random, non-zero weights for
SmolLM2-135M-Instruct and fingerprints them with transformers + PEFT.  Then:

1. ``broken``: serves them with four faults made on purpose
   (``unmatched`` only targets a module the server was not configured for,
   ``quarter-scale`` has ``lora_alpha`` divided by four, and ``swapped-1/2``
   point at each other's directory);
2. ``fixed``: serves them again after doing what the report suggested, with the
   fingerprint made in the server's number format (bfloat16);
3. ``merged``: serves a correct merge, one at a quarter of the strength and
   the unmerged model, each checked with and without the original model.

Works on a CPU build of vLLM.  vLLM pins its own dependencies, so give it a
separate environment and pass its executable:

    python scripts/real_vllm_check.py --vllm /path/to/venv/bin/vllm

Needs ``lora-check[fingerprint]`` in the current environment.  Exits 0 when
every model got the expected verdict.  Recorded output: docs/real-vllm.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ATTENTION = ["q_proj", "v_proj"]
TRAINED: dict[str, list[str]] = {
    "healthy-1": ATTENTION,
    "healthy-2": ATTENTION,
    "quarter-scale": ATTENTION,
    "unmatched": ["down_proj"],
    "swapped-1": ATTENTION,
    "swapped-2": ATTENTION,
}
SERVED_FROM = {
    "quarter-scale": "quarter-scale.served",
    "swapped-1": "swapped-2",
    "swapped-2": "swapped-1",
}
EXPECTED = {name: "PASS" if name.startswith("healthy") else "FAIL" for name in TRAINED}


def make_adapters(root: Path, std: float) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    for seed, (name, targets) in enumerate(TRAINED.items(), start=1):
        torch.manual_seed(seed)
        base: Any = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
        model: Any = get_peft_model(
            base, LoraConfig(r=8, lora_alpha=16, target_modules=targets, task_type="CAUSAL_LM")
        )
        for key, value in model.named_parameters():
            if "lora_B" in key:  # PEFT starts lora_B at zero, which is no adapter at all
                torch.nn.init.normal_(value, std=std)
        model.save_pretrained(root / name)
    served = root / SERVED_FROM["quarter-scale"]
    shutil.copytree(root / "quarter-scale", served)
    config = json.loads((served / "adapter_config.json").read_text(encoding="utf-8"))
    config["lora_alpha"] /= 4
    (served / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")


def make_merged(root: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(MODEL)
    sources = {"merged-ok": "healthy-1", "merged-quarter": "quarter-scale.served", "not-merged": ""}
    for name, adapter in sources.items():
        model: Any = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
        if adapter:
            model = PeftModel.from_pretrained(model, root / adapter).merge_and_unload()
        model.to(torch.bfloat16).save_pretrained(root / name)
        tokenizer.save_pretrained(root / name)


def lora_check(*args: str) -> str:
    done = subprocess.run(
        [sys.executable, "-m", "lora_check", *args], text=True, capture_output=True, check=False
    )
    if not done.stdout and done.returncode != 0:
        raise SystemExit(done.stderr)
    return done.stdout


@contextmanager
def vllm(executable: str, model: str, port: int, log: Path, *options: str) -> Iterator[str]:
    """A running vLLM server; yields its URL."""
    url = f"http://127.0.0.1:{port}"
    command = [executable, "serve", model, "--host", "127.0.0.1", "--port", str(port)]
    command += ["--max-model-len", "1024", *options]
    with log.open("wb") as sink:
        server = subprocess.Popen(command, stdout=sink, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if server.poll() is not None:
                    break
                try:
                    if httpx.get(f"{url}/v1/models", timeout=2).status_code == 200:
                        yield url
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(1)
            raise SystemExit(f"vLLM did not start:\n{log.read_text(encoding='utf-8')[-3000:]}")
        finally:
            server.terminate()
            server.wait(timeout=60)


def verdicts(output: str, names: set[str]) -> dict[str, str]:
    rows = [line.split() for line in output.splitlines()]
    return {row[0]: row[-1] for row in rows if len(row) == 7 and row[0] in names}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vllm", default="vllm", help="vllm executable")
    parser.add_argument("--port", type=int, default=18100, help="first of four ports to use")
    parser.add_argument("--std", type=float, default=0.05, help="spread of the lora_B weights")
    args = parser.parse_args()
    ok = True

    def judge(title: str, output: str, expected: dict[str, str]) -> None:
        nonlocal ok
        got = verdicts(output, set(expected))
        ok = ok and got == expected
        print(f"===== {title}\n\n{output}" + ("" if got == expected else f"\nUNEXPECTED: {got}\n"))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_adapters(root, args.std)
        make_merged(root)
        fingerprint = str(root / "adapters.fp.json")
        named = [part for name in TRAINED for part in ("--adapter", f"{name}={root / name}")]
        lora_check("fingerprint", "--base", MODEL, *named, "-o", fingerprint)
        same_dtype = str(root / "adapters.bf16.fp.json")
        lora_check(
            *("fingerprint", "--base", MODEL, *named, "-o", same_dtype, "--dtype", "bfloat16")
        )
        common = ("--fingerprint", fingerprint, "--token-ids", "--quiet")

        lora = ("--enable-lora", "--max-loras", "6", "--max-lora-rank", "8")
        broken = [f"{name}={root / SERVED_FROM.get(name, name)}" for name in TRAINED]
        fixed = [f"{name}={root / name}" for name in TRAINED]
        runs = {
            "broken": ([*ATTENTION], broken, fingerprint, EXPECTED),
            "fixed": (
                [*ATTENTION, "down_proj"],
                fixed,
                same_dtype,
                dict.fromkeys(TRAINED, "PASS"),
            ),
        }
        for title, (targets, modules, reference, expected) in runs.items():
            options = (*lora, "--lora-target-modules", *targets, "--lora-modules", *modules)
            with vllm(args.vllm, MODEL, args.port, root / f"{title}.log", *options) as url:
                output = lora_check(
                    *("verify", "--base-url", url, "--cache-salt", "--token-ids", "--quiet"),
                    *("--fingerprint", reference),
                )
            judge(title, output, expected)

        cases = {
            "merged-ok": ("healthy-1", "PASS", "WARN"),
            "merged-quarter": ("quarter-scale", "FAIL", "FAIL"),
            "not-merged": ("healthy-1", "FAIL", "FAIL"),
        }
        with vllm(args.vllm, MODEL, args.port, root / "original.log") as original:
            for i, (name, (adapter, with_original, alone)) in enumerate(cases.items(), start=1):
                served = ("--served-model-name", name)
                log = root / f"{name}.log"
                with vllm(args.vllm, str(root / name), args.port + i, log, *served) as url:
                    merged = ("verify", "--base-url", url, "--merged", adapter, *common)
                    judge(
                        f"{name}, original model available",
                        lora_check(*merged, "--base-server", original),
                        {name: with_original},
                    )
                    judge(f"{name}, on its own", lora_check(*merged), {name: alone})
    print("all verdicts as expected" if ok else "SOME VERDICTS WERE UNEXPECTED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
