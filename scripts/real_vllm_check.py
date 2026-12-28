"""Run ``lora-check verify`` against a real vLLM server with good and broken adapters.

Creates six small LoRA adapters with random, non-zero weights for
SmolLM2-135M-Instruct, fingerprints them with transformers + PEFT, serves them
with vLLM and verifies the endpoint.  Four of the six are broken on purpose:

* ``unmatched``      only targets a module the server was not configured for
* ``quarter-scale``  served with ``lora_alpha`` divided by four
* ``swapped-1/2``    each name points at the other adapter's directory

Works on a CPU build of vLLM.  vLLM pins its own dependencies, so give it a
separate environment and pass its executable:

    python scripts/real_vllm_check.py --vllm /path/to/venv/bin/vllm

Needs ``lora-check[fingerprint]`` in the current environment.  Exits 0 when
every adapter got the expected verdict.  Recorded output: docs/real-vllm.md.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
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


def lora_check(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "lora_check", *args], text=True, capture_output=True, check=False
    )


def wait_until_ready(url: str, server: subprocess.Popen[bytes], log: Path) -> None:
    for _ in range(300):
        if server.poll() is not None:
            break
        try:
            if httpx.get(f"{url}/v1/models", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(1)
    raise SystemExit(f"vLLM did not start:\n{log.read_text(encoding='utf-8')[-3000:]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vllm", default="vllm", help="vllm executable")
    parser.add_argument("--port", type=int, default=18100)
    parser.add_argument("--std", type=float, default=0.05, help="spread of the lora_B weights")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_adapters(root, args.std)
        fingerprint = root / "adapters.fp.json"
        named = [part for name in TRAINED for part in ("--adapter", f"{name}={root / name}")]
        done = lora_check("fingerprint", "--base", MODEL, *named, "-o", str(fingerprint))
        if done.returncode != 0:
            raise SystemExit(done.stderr)

        log = root / "vllm.log"
        modules = [f"{name}={root / SERVED_FROM.get(name, name)}" for name in TRAINED]
        command = [
            *(args.vllm, "serve", MODEL, "--host", "127.0.0.1", "--port", str(args.port)),
            *("--max-model-len", "1024", "--enable-lora", "--max-loras", "6"),
            *("--max-lora-rank", "8", "--lora-target-modules", *ATTENTION),
            *("--lora-modules", *modules),
        ]
        with log.open("wb") as sink:
            server = subprocess.Popen(command, stdout=sink, stderr=subprocess.STDOUT)
            try:
                wait_until_ready(url, server, log)
                flags = ("--fingerprint", str(fingerprint), "--token-ids", "--cache-salt")
                result = lora_check("verify", "--base-url", url, *flags, "--quiet")
            finally:
                server.terminate()
                server.wait(timeout=60)
    print(result.stdout or result.stderr)
    rows = [line.split() for line in result.stdout.splitlines()]
    verdicts = {row[0]: row[-1] for row in rows if len(row) == 7 and row[0] in EXPECTED}
    if verdicts != EXPECTED:
        print(f"unexpected verdicts: {verdicts}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
