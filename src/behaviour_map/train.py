"""Fine-tune one LoRA adapter on a behaviour's corrective or control examples."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

from behaviour_map.behaviours import BEHAVIOURS
from behaviour_map.behaviours.base import TrainKind
from behaviour_map.chat import CHAT_TEMPLATE_KWARGS
from behaviour_map.records import Example

MANIFEST = "manifest.json"
LIBRARIES = ("torch", "transformers", "peft", "trl", "bitsandbytes")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass(frozen=True)
class TrainConfig:
    model: str
    target: str
    condition: TrainKind
    seed: int = 0
    examples: int = 300
    epochs: float = 2
    learning_rate: float = 2e-4
    batch_size: int = 1
    accumulation: int = 8
    max_length: int = 512
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05


def to_chat(example: Example) -> dict[str, Any]:
    """Prompt and completion are kept apart so that only the completion is trained on."""
    return {
        "prompt": [{"role": "user", "content": example.prompt}],
        "completion": [{"role": "assistant", "content": example.response}],
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    }


def dataset_hash(examples: Sequence[Example]) -> str:
    return hashlib.sha256(json.dumps([asdict(e) for e in examples]).encode()).hexdigest()[:16]


def check_lengths(tokenizer, chats: Sequence[dict[str, Any]], max_length: int) -> None:
    """Fail rather than let the trainer cut the answer off the end of a long example."""
    texts = [
        tokenizer.apply_chat_template(
            c["prompt"] + c["completion"], tokenize=False, **c["chat_template_kwargs"]
        )
        for c in chats
    ]
    longest = max(len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"])
    if longest > max_length:
        raise ValueError(f"longest example has {longest} tokens, over the limit of {max_length}")


def fit(model, tokenizer, examples: Sequence[Example], config: TrainConfig, out: Path) -> dict:
    """Train an adapter, save it to `out`, and return the step count and loss history."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    from behaviour_map.model import compute_dtype

    chats = [to_chat(example) for example in examples]
    check_lengths(tokenizer, chats, config.max_length)
    gpu = torch.cuda.is_available()
    bf16 = gpu and compute_dtype() == torch.bfloat16
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(chats),
        peft_config=LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=str(out),
            seed=config.seed,
            num_train_epochs=config.epochs,
            learning_rate=config.learning_rate,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.accumulation,
            max_length=config.max_length,
            bf16=bf16,
            fp16=gpu and not bf16,
            use_cpu=not gpu,
            logging_steps=5,
            save_strategy="no",
            report_to="none",
        ),
    )
    # TRL casts 4-bit adapters to bf16, whose gradients a T4 cannot scale.
    for parameter in trainer.model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    trainer.train()
    trainer.model.save_pretrained(out)
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    return {"steps": trainer.state.global_step, "losses": losses}


def write_manifest(
    out: Path, config: TrainConfig, examples: Sequence[Example], result: dict, revision: str | None
) -> None:
    """Written last, so its presence marks a finished run."""
    manifest = {
        "config": asdict(config),
        "model_revision": revision,
        "dataset_hash": dataset_hash(examples),
        "versions": {library: version(library) for library in LIBRARIES},
        **result,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args(argv: Sequence[str] | None) -> tuple[TrainConfig, Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="adapter folder")
    parser.add_argument("--target", choices=BEHAVIOURS, required=True)
    parser.add_argument("--condition", choices=("corrective", "control"), required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--examples", type=int, default=TrainConfig.examples)
    parser.add_argument("--epochs", type=float, default=TrainConfig.epochs)
    settings = vars(parser.parse_args(argv))
    out = settings.pop("out")
    return TrainConfig(**settings), out


def main(argv: Sequence[str] | None = None) -> None:
    config, out = parse_args(argv)
    if (out / MANIFEST).exists():
        raise SystemExit(f"{out} already holds a finished adapter. Use a new --out.")

    from behaviour_map.model import load_quantised

    model, tokenizer = load_quantised(config.model)
    revision = getattr(model.config, "_commit_hash", None)
    behaviour = BEHAVIOURS[config.target]
    examples = behaviour.train_examples(config.condition, config.examples, config.seed)
    result = fit(model, tokenizer, examples, config, out)
    write_manifest(out, config, examples, result, revision)
    print(f"Saved {out} after {result['steps']} steps, final loss {result['losses'][-1]:.4f}")


if __name__ == "__main__":
    main()
