#!/usr/bin/env python3
"""
QLoRA fine-tuning script for Google Colab free T4.
"""

from __future__ import annotations

import gc
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


# ============================================================================
# Section 0 - Constants
# ============================================================================

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
HF_USERNAME = "Rushisagar221"
HF_REPO_NAME = "dalal-street-financial-llm"

MAX_SEQ_LEN = 2048
DTYPE = None
LOAD_IN_4BIT = True

lora_rank = 16
lora_alpha = 32
lora_dropout = 0.0
target_modules = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
bias = "none"
use_gradient_checkpointing = "unsloth"
random_state = 42
use_rslora = False

per_device_train_batch_size = 2
per_device_eval_batch_size = 2
gradient_accumulation_steps = 4
warmup_ratio = 0.10
num_train_epochs = 3
learning_rate = 2e-4
fp16 = True
bf16 = False

logging_steps = 25
save_strategy = "epoch"
save_total_limit = 3
evaluation_strategy = "epoch"
load_best_model_at_end = True
metric_for_best_model = "eval_loss"
optim = "adamw_8bit"
weight_decay = 0.01
lr_scheduler_type = "cosine"
seed = 42
report_to = "none"

DRIVE_ROOT = Path("/content/drive/MyDrive/dalal_street/finetune")
TRAIN_PATH = DRIVE_ROOT / "data" / "train_pairs.jsonl"
VAL_PATH = DRIVE_ROOT / "data" / "val_pairs.jsonl"
LOCAL_ADAPTER_PATH = DRIVE_ROOT / "models" / "lora_adapter"
CHECKPOINT_DIR = DRIVE_ROOT / "models" / "checkpoints"
SANITY_CHECKPOINT_DIR = DRIVE_ROOT / "models" / "sanity_checkpoints"
SUMMARY_PATH = DRIVE_ROOT / "reports" / "training_run_summary.md"

HUB_REPO_ID = f"{HF_USERNAME}/{HF_REPO_NAME}"

COLAB_PACKAGE_LIST = [
    "unsloth", "trl", "peft", "bitsandbytes",
    "transformers", "datasets", "huggingface_hub",
]


@dataclass
class RunArtifacts:
    model: Any
    tokenizer: Any
    trainer: Any
    train_result: Any
    final_eval_metrics: Dict[str, Any]


# ============================================================================
# Section 1 - Install block
# ============================================================================

def in_colab() -> bool:
    return "google.colab" in sys.modules


def install_dependencies_if_needed() -> None:
    if not in_colab():
        print("Not running inside Google Colab. Skipping pip install block.")
        return
    print("Installing Colab dependencies...")
    command = [sys.executable, "-m", "pip", "install", "-q"] + COLAB_PACKAGE_LIST
    subprocess.check_call(command)
    print("Dependency install complete.")


# ============================================================================
# Section 2 - Mount Drive and authenticate Hugging Face
# ============================================================================

def mount_drive_and_login() -> str:
    if not in_colab():
        raise EnvironmentError(
            "This script is intended to run inside Google Colab."
        )

    from google.colab import drive, userdata
    from huggingface_hub import login

    drive.mount("/content/drive")

    # .strip() removes hidden \r\n that Colab secrets paste sometimes adds
    hf_token = userdata.get("HF_TOKEN").strip()
    if not hf_token:
        raise ValueError(
            "Missing Colab secret 'HF_TOKEN'. Add it in Colab Secrets before running."
        )

    login(token=hf_token)

    LOCAL_ADAPTER_PATH.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    SANITY_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    return hf_token


# ============================================================================
# Section 3 - Load model with Unsloth
# ============================================================================

def load_unsloth_model(hf_token: str) -> Tuple[Any, Any]:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
        token=hf_token,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        target_modules=target_modules,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=bias,
        use_gradient_checkpointing=use_gradient_checkpointing,
        random_state=random_state,
        use_rslora=use_rslora,
    )

    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


# ============================================================================
# Section 4 - Load dataset and format with chat template
# ============================================================================

def load_and_format_datasets(tokenizer: Any) -> Tuple[Any, Any]:
    from datasets import load_dataset
    from unsloth.chat_templates import get_chat_template

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Train file not found: {TRAIN_PATH}")
    if not VAL_PATH.exists():
        raise FileNotFoundError(f"Validation file not found: {VAL_PATH}")

    dataset_dict = load_dataset(
        "json",
        data_files={"train": str(TRAIN_PATH), "validation": str(VAL_PATH)},
    )

    tokenizer = get_chat_template(tokenizer, chat_template="llama-3")

    def apply_chat_template(batch: Dict[str, Any]) -> Dict[str, Any]:
        texts = [
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False,
            )
            for messages in batch["messages"]
        ]
        return {"text": texts}

    train_dataset = dataset_dict["train"].map(
        apply_chat_template, batched=True,
        remove_columns=dataset_dict["train"].column_names,
        desc="Formatting train ChatML",
    )
    val_dataset = dataset_dict["validation"].map(
        apply_chat_template, batched=True,
        remove_columns=dataset_dict["validation"].column_names,
        desc="Formatting validation ChatML",
    )

    return train_dataset, val_dataset


# ============================================================================
# Shared helpers
# ============================================================================

def create_training_arguments(output_dir: Path, full_run: bool) -> Any:
    from transformers import TrainingArguments

    if full_run:
        return TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_ratio=warmup_ratio,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            fp16=fp16, bf16=bf16,
            logging_steps=logging_steps,
            save_strategy=save_strategy,
            save_total_limit=save_total_limit,
            evaluation_strategy=evaluation_strategy,
            load_best_model_at_end=load_best_model_at_end,
            metric_for_best_model=metric_for_best_model,
            greater_is_better=False,
            optim=optim, weight_decay=weight_decay,
            lr_scheduler_type=lr_scheduler_type,
            seed=seed, report_to=report_to,
            save_safetensors=True,
        )

    return TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_ratio=0.0, num_train_epochs=1,
        learning_rate=learning_rate,
        fp16=fp16, bf16=bf16,
        logging_steps=10, save_strategy="no",
        evaluation_strategy="no",
        optim=optim, weight_decay=weight_decay,
        lr_scheduler_type="linear",
        seed=seed, report_to=report_to,
    )


def build_trainer(
    model: Any, tokenizer: Any,
    train_dataset: Any, eval_dataset: Optional[Any],
    output_dir: Path, full_run: bool,
) -> Any:
    from trl import SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer,
        train_dataset=train_dataset, eval_dataset=eval_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN, packing=False,
        args=create_training_arguments(output_dir=output_dir, full_run=full_run),
    )

    instruction_part = "<|start_header_id|>user<|end_header_id|>\n\n"
    response_part = "<|start_header_id|>assistant<|end_header_id|>\n\n"

    try:
        trainer = train_on_responses_only(
            trainer,
            instruction_part=instruction_part,
            response_part=response_part,
        )
    except TypeError:
        trainer = train_on_responses_only(
            trainer,
            user_part=instruction_part,
            assistant_part=response_part,
        )

    return trainer


def cleanup_torch_objects(*objects: Any) -> None:
    for obj in objects:
        del obj
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def extract_final_train_loss(train_result: Any, trainer: Any) -> Optional[float]:
    if getattr(train_result, "training_loss", None) is not None:
        return float(train_result.training_loss)
    log_history = getattr(getattr(trainer, "state", None), "log_history", []) or []
    train_logs = [entry["loss"] for entry in log_history if "loss" in entry]
    return float(train_logs[-1]) if train_logs else None


def extract_final_eval_loss(trainer: Any) -> Optional[float]:
    log_history = getattr(getattr(trainer, "state", None), "log_history", []) or []
    eval_logs = [entry["eval_loss"] for entry in log_history if "eval_loss" in entry]
    return float(eval_logs[-1]) if eval_logs else None


# ============================================================================
# Section 5 - Sanity check (disabled by default)
# ============================================================================

def run_sanity_check(hf_token: str) -> None:
    print("\n=== Sanity check: 50-example, 1-epoch smoke test ===")
    model, tokenizer = load_unsloth_model(hf_token)
    train_dataset, _ = load_and_format_datasets(tokenizer)
    sanity_dataset = train_dataset.select(range(min(50, len(train_dataset))))

    trainer = build_trainer(
        model=model, tokenizer=tokenizer,
        train_dataset=sanity_dataset, eval_dataset=None,
        output_dir=SANITY_CHECKPOINT_DIR, full_run=False,
    )

    train_result = trainer.train()
    sanity_loss = extract_final_train_loss(train_result, trainer)
    print(f"Sanity check train loss: {sanity_loss:.4f}" if sanity_loss is not None else "Sanity loss unavailable.")

    if sanity_loss is not None and sanity_loss > 3.0:
        print("WARNING: loss > 3.0. Verify dataset formatting before full run.")

    cleanup_torch_objects(trainer, model, tokenizer, train_dataset, sanity_dataset)


# ============================================================================
# Section 6 - Full training
# ============================================================================

def run_full_training(hf_token: str) -> RunArtifacts:
    print("\n=== Full training run ===")
    from transformers import TrainerCallback

    model, tokenizer = load_unsloth_model(hf_token)
    train_dataset, val_dataset = load_and_format_datasets(tokenizer)

    trainer = build_trainer(
        model=model, tokenizer=tokenizer,
        train_dataset=train_dataset, eval_dataset=val_dataset,
        output_dir=CHECKPOINT_DIR, full_run=True,
    )

    class EpochMetricsCallback(TrainerCallback):
        def __init__(self) -> None:
            self.last_train_loss: Optional[float] = None

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            if "loss" in logs and "eval_loss" not in logs:
                self.last_train_loss = float(logs["loss"])
            if "eval_loss" in logs:
                epoch = logs.get("epoch", state.epoch)
                train_text = f"{self.last_train_loss:.4f}" if self.last_train_loss is not None else "n/a"
                print(f"Epoch {epoch:.2f} | train_loss={train_text} | eval_loss={float(logs['eval_loss']):.4f}")

    trainer.add_callback(EpochMetricsCallback())

    train_result = trainer.train()
    final_eval_metrics = trainer.evaluate()

    final_train_loss = extract_final_train_loss(train_result, trainer)
    final_eval_loss = final_eval_metrics.get("eval_loss", extract_final_eval_loss(trainer))

    print(f"Final train loss: {final_train_loss:.4f}" if final_train_loss is not None else "Final train loss unavailable.")
    print(f"Final eval loss: {final_eval_loss:.4f}" if final_eval_loss is not None else "Final eval loss unavailable.")

    return RunArtifacts(
        model=model, tokenizer=tokenizer, trainer=trainer,
        train_result=train_result, final_eval_metrics=final_eval_metrics,
    )


# ============================================================================
# Section 7 - Save and push
# ============================================================================

def save_and_push_adapter(model: Any, tokenizer: Any, hf_token: str) -> str:
    LOCAL_ADAPTER_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(LOCAL_ADAPTER_PATH))
    tokenizer.save_pretrained(str(LOCAL_ADAPTER_PATH))
    model.push_to_hub(HUB_REPO_ID, token=hf_token)
    tokenizer.push_to_hub(HUB_REPO_ID, token=hf_token)
    return f"https://huggingface.co/{HUB_REPO_ID}"


# ============================================================================
# Section 8 - Training summary
# ============================================================================

def write_training_summary(
    train_count: int,
    final_train_loss: Optional[float],
    final_eval_loss: Optional[float],
    hub_url: str,
) -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    content = f"""# Training Run Summary

- Base model: `{BASE_MODEL}`
- Hugging Face repo: `{HUB_REPO_ID}`
- LoRA rank: `{lora_rank}`
- LoRA alpha: `{lora_alpha}`
- Training pairs: `{train_count}`
- Epochs: `{num_train_epochs}`
- Final train loss: `{final_train_loss}`
- Final eval loss: `{final_eval_loss}`
- Local adapter path: `{LOCAL_ADAPTER_PATH}`
- Hub URL: `{hub_url}`
- Timestamp: `{timestamp}`
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


# ============================================================================
# Section 9 - Next steps
# ============================================================================

def print_next_steps() -> None:
    print("\nTraining complete.")
    print(f"Adapter saved to: {LOCAL_ADAPTER_PATH}/")
    print(f"Hub: https://huggingface.co/{HUB_REPO_ID}")
    print("Next: run convert_to_gguf.py locally to merge adapter -> GGUF -> Ollama")


# ============================================================================
# Main
# ============================================================================

def main() -> None:
    install_dependencies_if_needed()
    hf_token = mount_drive_and_login()

    # run_sanity_check(hf_token)   # uncomment only if debugging data pipeline

    artifacts = run_full_training(hf_token)
    hub_url = save_and_push_adapter(
        model=artifacts.model,
        tokenizer=artifacts.tokenizer,
        hf_token=hf_token,
    )

    final_train_loss = extract_final_train_loss(artifacts.train_result, artifacts.trainer)
    final_eval_loss = artifacts.final_eval_metrics.get("eval_loss", extract_final_eval_loss(artifacts.trainer))

    write_training_summary(
        train_count=count_jsonl_rows(TRAIN_PATH),
        final_train_loss=final_train_loss,
        final_eval_loss=final_eval_loss,
        hub_url=hub_url,
    )

    print_next_steps()


if __name__ == "__main__":
    main()