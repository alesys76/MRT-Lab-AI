"""Local German summary of structured MRT-Lab model scores via existing Qwen3.5-9B GGUF.

Renders all 12 RSNA classes deterministically from JSON data, restricts the LLM
to a short German summary, model divergences, and technical limitations, caches
outputs by result+model+prompt hash, and provides deterministic fallbacks when
inference failed or the LLM is unavailable. Never sends images or PHI.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_QWEN_GGUF = Path(
    os.environ.get("MRTLAB_LLM_MODEL_PATH", "models/llm/Qwen3.5-9B-Q4_K_M.gguf")
)
DEFAULT_LLAMA_SERVER = Path(
    os.environ.get("MRTLAB_LLAMA_SERVER_BIN")
    or shutil.which("llama-server")
    or "tools/llama.cpp/llama-server.exe"
)
LLM_MODEL_INFO = {
    "name": "Qwen3.5-9B",
    "quantization": "Q4_K_M",
    "backend": "llama.cpp (Vulkan AVX2, local HTTP 127.0.0.1)",
}
PROMPT_VERSION = "mrtlab_llm_summary_v2"
SYSTEM_PROMPT = (
    "Du fasst experimentelle Knie-MRT-Forschungsscores kurz und verstaendlich auf Deutsch zusammen. "
    "Keine Diagnosen, keine Wahrscheinlichkeiten, keine erfundenen Grenzwerte, keine Wiederholung aller 12 Klassen. "
    "Antworte ausschliesslich als kompaktes JSON mit genau drei String-Feldern: "
    "zusammenfassung (2-3 Saetze), modellabweichungen (1-2 Saetze zu Unterschieden zwischen ResNet18 und Raptor), "
    "einschraenkungen (1-2 Saetze zu technischen Grenzen / fehlenden Sequenzen)."
)


def build_llm_payload(report: Dict[str, Any]) -> Dict[str, Any]:
    """Builds a strictly PHI-free, image-free structured JSON payload from model scores."""
    rows = []
    for row in report.get("table", []):
        rows.append(
            {
                "klasse": row["class"],
                "resnet18_sigmoid": None if row.get("rsna_resnet18_sigmoid") is None else round(float(row["rsna_resnet18_sigmoid"]), 4),
                "raptor_sigmoid": None if row.get("raptor_coatnet_sigmoid") is None else round(float(row["raptor_coatnet_sigmoid"]), 4),
            }
        )
    return {
        "hinweis": "Rohscores (Sigmoid-Transformierte) zweier Forschungsmodelle, keine Wahrscheinlichkeiten, keine Diagnose.",
        "serienfilter": report.get("series_filter", {}),
        "klassen": rows,
    }


def has_valid_inference_scores(report: Dict[str, Any]) -> bool:
    for row in report.get("table", []):
        if row.get("rsna_resnet18_sigmoid") is not None or row.get("raptor_coatnet_sigmoid") is not None:
            return True
    return False


def build_deterministic_fallback_explanation(report: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
    """Returns a clear, deterministic German summary when inference failed or LLM is unavailable."""
    table = report.get("table", [])
    warnings = list(report.get("series_filter", {}).get("warnings", []))
    if not has_valid_inference_scores(report):
        return {
            "source": "deterministic_fallback",
            "zusammenfassung": (
                "Fuer diese Untersuchung liegen keine gueltigen Modellwerte vor (Inferenz fehlgeschlagen oder abgebrochen). "
                "Es koennen daher keine Modellausgaben verglichen werden."
            ),
            "modellabweichungen": "Kein Modellvergleich moeglich, da mindestens ein oder beide Modelle keine Rohscores geliefert haben.",
            "einschraenkungen": (
                f"Technische Hinweise: {', '.join(warnings) if warnings else (reason or 'Keine verwertbaren Bilddaten')}. "
                "Forschungssoftware — keine klinische Diagnose."
            ),
        }

    diffs: List[tuple[float, str, float, float]] = []
    for row in table:
        r18 = row.get("rsna_resnet18_sigmoid")
        rap = row.get("raptor_coatnet_sigmoid")
        if r18 is not None and rap is not None:
            diffs.append((abs(float(r18) - float(rap)), str(row["class"]), float(r18), float(rap)))
    diffs.sort(reverse=True)

    if diffs:
        top_d, top_c, r18_v, rap_v = diffs[0]
        div_txt = (
            f"Groesste Abweichung bei '{top_c}' (ResNet18={r18_v:.4f}, Raptor={rap_v:.4f}, Differenz={top_d:.4f})."
        )
    else:
        div_txt = "Nur ein Modell hat gueltige Werte geliefert; direkter Modellvergleich nicht moeglich."

    warn_txt = f" Serienhinweise: {', '.join(warnings)}." if warnings else ""
    reason_txt = f" (Fallback aktiv: {reason})" if reason else ""
    return {
        "source": "deterministic_fallback",
        "zusammenfassung": (
            f"Deterministische Zusammenfassung fuer {len(table)} anatomische Klassen aus den vorliegenden JSON-Rohscores{reason_txt}."
        ),
        "modellabweichungen": div_txt,
        "einschraenkungen": (
            "Rohscores sind keine Wahrscheinlichkeiten und ersetzen keine aerztliche Befundung." + warn_txt
        ),
    }


def validate_llm_explanation_json(raw_text: str, source_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Parses compact LLM summary JSON (zusammenfassung, modellabweichungen, einschraenkungen)."""
    text = raw_text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    if not text.startswith("{") and "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("llm_json_not_object")
    for req in ("zusammenfassung", "modellabweichungen", "einschraenkungen"):
        val = parsed.get(req)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"llm_json_missing_or_empty:{req}")
    return {
        "source": "llm",
        "zusammenfassung": parsed["zusammenfassung"].strip(),
        "modellabweichungen": parsed["modellabweichungen"].strip(),
        "einschraenkungen": parsed["einschraenkungen"].strip(),
    }


def compute_llm_cache_key(
    report: Dict[str, Any],
    model_path: Path = DEFAULT_QWEN_GGUF,
) -> str:
    """Computes deterministic cache key from result payload, model identity, and prompt hash."""
    payload = build_llm_payload(report)
    model_stat = (
        f"{model_path.name}:{model_path.stat().st_size}:{int(model_path.stat().st_mtime)}"
        if model_path.is_file()
        else str(model_path)
    )
    key_obj = {
        "payload": payload,
        "model": model_stat,
        "prompt_version": PROMPT_VERSION,
        "prompt_hash": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:16],
    }
    return hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def check_llm_availability(
    model_path: Path = DEFAULT_QWEN_GGUF,
    server_bin: Path = DEFAULT_LLAMA_SERVER,
) -> Dict[str, Any]:
    return {
        "model_exists": model_path.is_file(),
        "server_exists": server_bin.is_file(),
        "model_path": str(model_path),
        "server_bin": str(server_bin),
        **LLM_MODEL_INFO,
    }


def generate_local_llm_explanation(
    report: Dict[str, Any],
    model_path: Path = DEFAULT_QWEN_GGUF,
    server_bin: Path = DEFAULT_LLAMA_SERVER,
    cache_dir: Optional[Path] = None,
    port: int = 8083,
    timeout_s: float = 60.0,
) -> Dict[str, Any]:
    """Generates short German summary via local Qwen3.5-9B with hash cache and deterministic fallback."""
    if not has_valid_inference_scores(report):
        return build_deterministic_fallback_explanation(report, reason="keine_gueltigen_scores")

    cache_key = compute_llm_cache_key(report, model_path=model_path)
    if cache_dir is not None:
        cache_file = cache_dir / f"llm_{cache_key}.json"
        if cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                validated = validate_llm_explanation_json(json.dumps(cached))
                return {**validated, "cache_hit": True, "cache_key": cache_key}
            except Exception:
                pass

    if not model_path.is_file() or not server_bin.is_file():
        return build_deterministic_fallback_explanation(report, reason="llm_nicht_verfuegbar")

    payload = build_llm_payload(report)
    req_body = {
        "model": "qwen3.5-9b",
        "temperature": 0.1,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
    }

    proc: Optional[subprocess.Popen[bytes]] = None
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    health_url = f"http://127.0.0.1:{port}/health"

    def _is_ready() -> bool:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    try:
        if not _is_ready():
            proc = subprocess.Popen(
                [
                    str(server_bin),
                    "-m", str(model_path),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "-c", "4096",
                    "-ngl", "99",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return build_deterministic_fallback_explanation(report, reason=f"llama_exit_{proc.returncode}")
                if _is_ready():
                    break
                time.sleep(0.5)
            else:
                return build_deterministic_fallback_explanation(report, reason="llama_startup_timeout")

        req = urllib.request.Request(
            url,
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_resp = json.loads(resp.read().decode("utf-8"))

        content = raw_resp["choices"][0]["message"]["content"]
        result = validate_llm_explanation_json(content, payload)
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / f"llm_{cache_key}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return {**result, "cache_hit": False, "cache_key": cache_key}
    except Exception as exc:
        return build_deterministic_fallback_explanation(report, reason=type(exc).__name__)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
