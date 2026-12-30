"""Local-only GGUF and MLX inference with Apple Silicon Metal support and sequential memory release."""
import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from .corpus import MODELS, ROOT

CLASSIFIER = ROOT / "models/qwen25_3b_wto_lora/gguf/Qwen2.5-3B-Instruct.Q4_K_M.gguf"
SPECIALIST = MODELS / "wto-specialist.gguf"
ADAPTER = MODELS / "wto-adapter"
MLX_BASE = MODELS / "wto-mlx"
LOCK = threading.Lock()
_METAL_FALLBACK_TO_CPU = False


def has_adapter() -> bool:
    return all(p.is_file() for p in (ADAPTER / "READY", ADAPTER / "adapters.safetensors", MLX_BASE / "config.json"))


def should_use_metal() -> bool:
    if _METAL_FALLBACK_TO_CPU:
        return False
    env_flag = os.getenv("GEOECON_METAL")
    if env_flag is not None:
        return env_flag == "1"
    return sys.platform == "darwin" and platform.machine() == "arm64"


def peak_memory_mb() -> float:
    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
    return round(max(self_rss, child_rss) / divisor, 2)


CATEGORIES = "TBT SPS SCM DS IP AG SVC TPR ADP SG RTA".split()


def qwen7() -> Path:
    if os.getenv("GEOECON_QWEN7_GGUF"):
        return Path(os.environ["GEOECON_QWEN7_GGUF"]).expanduser()
    base = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
    manifest = base / "manifests/registry.ollama.ai/library/qwen2.5/7b"
    if manifest.exists():
        for layer in json.loads(manifest.read_text(encoding="utf-8"))["layers"]:
            if layer["mediaType"] == "application/vnd.ollama.image.model":
                return base / "blobs" / layer["digest"].replace(":", "-")
    return MODELS / "qwen2.5-7b.gguf"


def schema(**fields):
    return {
        "type": "object",
        "properties": {k: {"type": "string", **({"enum": v} if v else {})} for k, v in fields.items()},
        "required": list(fields),
        "additionalProperties": False,
    }


def check(obj, spec):
    if type(obj) is not dict or set(obj) != set(spec["properties"]):
        raise ValueError("Kunci JSON model tidak sesuai skema")
    for key, rule in spec["properties"].items():
        value = obj[key]
        if type(value) is not str or not value.strip() or ("enum" in rule and value not in rule["enum"]):
            raise ValueError(f"Nilai model tidak valid untuk {key}")
    return obj


def _extract_json_object(raw_text: str) -> dict:
    stripped = raw_text.strip()
    try:
        return json.loads(stripped)
    except ValueError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


class Local:
    def __init__(self):
        self.paths = {"writer": qwen7(), "classifier": CLASSIFIER}
        if SPECIALIST.is_file():
            self.paths["specialist"] = SPECIALIST
        elif has_adapter():
            self.paths["specialist"] = ADAPTER

    def ask(self, role, system, text, spec, tokens=180):
        global _METAL_FALLBACK_TO_CPU
        binary = shutil.which("llama-completion")
        model = self.paths[role]
        if role == "specialist" and model == ADAPTER:
            mlx_bin = shutil.which("mlx_lm.generate")
            if not mlx_bin:
                raise RuntimeError("mlx_lm.generate tidak ditemukan untuk adapter spesialis WTO")
            clean_input = str(text).replace("<|", "< |")
            args = [
                mlx_bin,
                "--model",
                str(MLX_BASE),
                "--adapter-path",
                str(ADAPTER),
                "--system-prompt",
                system,
                "--prompt",
                clean_input,
                "--temp",
                "0",
                "--max-tokens",
                str(tokens),
                "--verbose",
                "false",
            ]
            with LOCK:
                result = subprocess.run(
                    args,
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=True,
                    stdin=subprocess.DEVNULL,
                    env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                )
            return check(_extract_json_object(result.stdout), spec)
        if not binary or not model.is_file():
            raise RuntimeError(f"Perlu llama-completion dan GGUF lokal untuk {role}. Pilih mode Bukti.")
        clean = str(text).replace("<|", "< |")
        prompt = (
            f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n"
            f"{clean}<|im_end|>\n<|im_start|>assistant\n"
        )
        base_args = [
            binary,
            "-m",
            str(model),
            "--offline",
            "-no-cnv",
            "--simple-io",
            "--no-display-prompt",
            "-c",
            "4096",
            "-t",
            str(min(6, os.cpu_count() or 4)),
            "-n",
            str(tokens),
            "--temp",
            "0",
            "--seed",
            "42",
            "-j",
            json.dumps(spec),
            "-p",
            prompt,
        ]
        use_metal = should_use_metal()
        args = list(base_args)
        if not use_metal:
            args[1:1] = ["--device", "none", "-fit", "off", "-ngl", "0", "--no-op-offload", "--no-kv-offload"]
        with LOCK:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
            if proc.returncode and use_metal and os.getenv("GEOECON_METAL") != "1":
                _METAL_FALLBACK_TO_CPU = True
                cpu_args = list(base_args)
                cpu_args[1:1] = ["--device", "none", "-fit", "off", "-ngl", "0", "--no-op-offload", "--no-kv-offload"]
                proc = subprocess.run(cpu_args, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        if proc.returncode:
            raise RuntimeError(f"llama-completion {role}: {proc.stderr[-460:]}")
        content = re.sub(r"\s*\[end of text\]\s*$", "", proc.stdout).strip()
        return check(json.loads(content), spec)
