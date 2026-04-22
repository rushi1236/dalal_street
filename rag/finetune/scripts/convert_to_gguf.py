#!/usr/bin/env python3
import subprocess
import sys

subprocess.check_call(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "transformers",
        "peft",
        "torch",
        "huggingface_hub",
        "sentencepiece",
    ]
)

"""
Download a LoRA adapter from Hugging Face Hub, merge it into the base model,
convert the merged model to GGUF, and register it with Ollama.
"""

import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent.parent

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
HF_REPO_ID = "Rushisagar221/dalal-street-financial-llm"
LOCAL_DIR = ROOT / Path("finetune/models/lora_adapter")
MERGED_DIR = ROOT / Path("finetune/models/merged_model")
GGUF_DIR = ROOT / Path("finetune/models/gguf")
GGUF_FILENAME = "dalal-street-llm-q4_k_m.gguf"
OLLAMA_NAME = "dalal-street-llm"
MODELFILE = ROOT / Path("finetune/models/gguf/Modelfile")
LLAMA_CPP_DIR = ROOT / "finetune/models/llama.cpp"


def fail(step_name: str, error: Exception) -> None:
    print(f"{step_name} failed: {error}")
    sys.exit(1)


def format_elapsed(seconds: float) -> str:
    return f"{seconds:.2f}s ({seconds / 60.0:.2f} min)"


def step_1_download_adapter() -> None:
    step_name = "Step 1 - Download adapter from Hub"
    try:
        from huggingface_hub import snapshot_download

        LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        adapter_config = LOCAL_DIR / "adapter_config.json"

        if not adapter_config.exists():
            snapshot_download(repo_id=HF_REPO_ID, local_dir=str(LOCAL_DIR))

        print(f"Adapter downloaded to {LOCAL_DIR}")
    except Exception as error:
        fail(step_name, error)


def step_2_merge_adapter() -> None:
    step_name = "Step 2 - Merge adapter into base model"
    start_time = time.perf_counter()
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        merged_config = MERGED_DIR / "config.json"
        if not merged_config.exists():
            MERGED_DIR.mkdir(parents=True, exist_ok=True)

            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                torch_dtype=torch.float16,
                device_map="cpu",
            )
            model = PeftModel.from_pretrained(base_model, str(LOCAL_DIR))
            model = model.merge_and_unload()
            model.save_pretrained(str(MERGED_DIR))
            tokenizer.save_pretrained(str(MERGED_DIR))

        elapsed = time.perf_counter() - start_time
        print(f"Merged model saved to {MERGED_DIR}")
        print(f"Step 2 timing: {format_elapsed(elapsed)}")
    except Exception as error:
        fail(step_name, error)


def step_3_convert_to_gguf() -> Path:
    step_name = "Step 3 - Convert merged model to GGUF"
    start_time = time.perf_counter()
    try:
        if not LLAMA_CPP_DIR.exists():
            subprocess.run(
                [
                    "git",
                    "clone",
                    "https://github.com/ggerganov/llama.cpp",
                    str(LLAMA_CPP_DIR),
                ],
                check=True,
            )

        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-r",
                str(LLAMA_CPP_DIR / "requirements.txt"),
            ],
            check=True,
        )

        GGUF_DIR.mkdir(parents=True, exist_ok=True)
        gguf_path = GGUF_DIR / GGUF_FILENAME

        if not gguf_path.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(LLAMA_CPP_DIR / "convert_hf_to_gguf.py"),
                    str(MERGED_DIR),
                    "--outfile",
                    str(gguf_path),
                    "--outtype",
                    "q4_k_m",
                ],
                check=True,
            )

        elapsed = time.perf_counter() - start_time
        print(f"GGUF saved to {gguf_path}")
        print(f"Step 3 timing: {format_elapsed(elapsed)}")
        return gguf_path
    except Exception as error:
        fail(step_name, error)
        raise


def ensure_ollama_running() -> None:
    result = subprocess.run(
        ["ollama", "list"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "Ollama is not running."
        raise RuntimeError(
            f"Ollama must be running before Step 4. Start the Ollama service first. Details: {stderr}"
        )


def step_4_register_with_ollama(gguf_path: Path) -> None:
    step_name = "Step 4 - Register GGUF with Ollama"
    try:
        ensure_ollama_running()

        modelfile_content = f"""FROM {gguf_path}

TEMPLATE \"\"\"{{{{- if .Messages }}}}
{{{{- range .Messages }}}}<|start_header_id|>{{{{ .Role }}}}<|end_header_id|>

{{{{ .Content }}}}<|eot_id|>
{{{{- end }}}}<|start_header_id|>assistant<|end_header_id|>

{{{{- else }}}}{{{{- if .System }}}}<|start_header_id|>system<|end_header_id|>

{{{{ .System }}}}<|eot_id|>{{{{- end }}}}<|start_header_id|>user<|end_header_id|>

{{{{ .Prompt }}}}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

{{{{- end }}}}\"\"\"

SYSTEM You are a financial analyst specializing in Indian equity markets. Answer questions about company financials with specific numbers, always attributing each figure to its source using [Source: Company FY Section] format. Use the three-tier framework: Tier 1 = capital compounders (ROCE >=18%, ROE >=15%, PAT CAGR >=12%, FCF positive 2/3 years), Tier 2 = growth stocks (Revenue CAGR >=25%), Tier 3 = pre-profitability scalers (Revenue CAGR >=40%). Be precise, cite every number, and flag data gaps explicitly.

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.1
PARAMETER num_ctx 4096
PARAMETER stop "<|start_header_id|>"
PARAMETER stop "<|end_header_id|>"
PARAMETER stop "<|eot_id|>"
"""

        MODELFILE.parent.mkdir(parents=True, exist_ok=True)
        MODELFILE.write_text(modelfile_content, encoding="utf-8")

        subprocess.run(
            [
                "ollama",
                "create",
                OLLAMA_NAME,
                "-f",
                str(MODELFILE),
            ],
            check=True,
        )

        print(f"Ollama model registered as {OLLAMA_NAME}")
    except Exception as error:
        fail(step_name, error)


def step_5_smoke_test() -> None:
    step_name = "Step 5 - Smoke test"
    try:
        result = subprocess.run(
            [
                "ollama",
                "run",
                OLLAMA_NAME,
                "What was Asian Paints ROCE in FY25? Answer in one sentence.",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        print("Smoke test response:")
        print(result.stdout)
    except Exception as error:
        fail(step_name, error)


def print_final_summary() -> None:
    print("============================================================")
    print("CONVERSION COMPLETE")
    print("============================================================")
    print("  Merged model : finetune/models/merged_model/")
    print("  GGUF file    : finetune/models/gguf/dalal-street-llm-q4_k_m.gguf")
    print("  Ollama model : dalal-street-llm")
    print("  ")
    print("Next steps:")
    print('  1. Update src/generation/config.py  - set model name to "dalal-street-llm"')
    print("  2. Run evaluate_model.py to benchmark Phase 1.5 vs Phase 1")
    print("  3. Check citation rate improvement on peer comparison queries")
    print("============================================================")


def main() -> None:
    step_1_download_adapter()
    step_2_merge_adapter()
    gguf_path = step_3_convert_to_gguf()
    step_4_register_with_ollama(gguf_path)
    step_5_smoke_test()
    print_final_summary()


if __name__ == "__main__":
    main()
