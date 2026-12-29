"""LoRA / QLoRA fine-tuning script for Lumine2 (Qwen3.5-9B multimodal action/reasoning).

Key alignment rules verified against ``server/sash/server.py`` and ``server/sash/engine.py``:
  1. Never inject Qwen3.5's native ``<think>\\n`` prefix: every assistant turn starts
     directly after ``<|im_start|>assistant\\n`` with ``<|action_start|>...`` (Instant)
     or ``<|thought_start|>...<|thought_end|><|action_start|>...`` (Reasoning).
  2. Strict Assistant-only Loss Masking: system prompts, user frames/image pads, and
     assistant headers are masked with ``-100``.
  3. LoRA target discovery selects language-model attention/Gated-DeltaNet/MLP linear
     projections while excluding ``mtp.*``, ``embed_tokens``, and ``lm_head`` so base
     multi-token draft heads remain intact for lossless shard merging via
     ``finetune/merge_lora_for_sash.py``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent

_STD_ATTN_PROJS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
_MLP_PROJS = frozenset({"gate_proj", "up_proj", "down_proj"})
_LINEAR_ATTN_PROJS = frozenset({"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"})
_MERGER_PROJS = frozenset({"linear_fc1", "linear_fc2"})


def _extract_user_parts(content) -> tuple[str, int]:
    """Return concatenated text and number of image placeholders in a user message."""
    if isinstance(content, str):
        return content, 0
    if not isinstance(content, list):
        return str(content or ""), 0
    texts: list[str] = []
    img_count = 0
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("image", "image_url"):
            img_count += 1
        elif btype == "text":
            texts.append(str(block.get("text") or ""))
    return "\n".join(t for t in texts if t), img_count


def render_turn_segments(messages: list[dict]) -> tuple[str, list[tuple[str, str]]]:
    """Render SFT messages into exact Lumine2 Qwen3.5 ChatML without any ``<think>`` prefix.

    Returns ``(full_text, segments)`` where ``segments`` lists ``(role_tag, text)``
    in exact order, enabling both prompt verification and token-span debugging.
    """
    if not messages or messages[0].get("role") != "system":
        raise ValueError("messages[0] must be a system message")

    segments: list[tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "system":
            sys_text = str(content or "")
            segments.append(("system", f"<|im_start|>system\n{sys_text}<|im_end|>\n"))
        elif role == "user":
            text_part, n_imgs = _extract_user_parts(content)
            vis = "<|vision_start|><|image_pad|><|vision_end|>" * n_imgs
            user_body = f"{vis}{text_part}" if text_part else vis
            segments.append(("user", f"<|im_start|>user\n{user_body}<|im_end|>\n"))
        elif role == "assistant":
            reply = str(content or "")
            if "<think>" in reply or "</think>" in reply:
                raise ValueError("Lumine2 SFT assistant replies must not contain Qwen <think> tags")
            segments.append(("assistant_header", "<|im_start|>assistant\n"))
            segments.append(("assistant_body", f"{reply}<|im_end|>\n"))
        else:
            raise ValueError(f"Unsupported chat role in SFT record: {role!r}")

    full_text = "".join(seg for _, seg in segments)
    return full_text, segments


def find_assistant_spans(
    token_ids: list[int],
    header_ids: list[int],
    im_end_id: int,
) -> list[tuple[int, int]]:
    """Locate ``[start, end_exclusive)`` token spans covering each assistant reply + ``<|im_end|>``."""
    if not header_ids:
        raise ValueError("header_ids must be non-empty")
    hlen = len(header_ids)
    n = len(token_ids)
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos <= n - hlen:
        if token_ids[pos : pos + hlen] == header_ids:
            body_start = pos + hlen
            end_pos = body_start
            found_end = False
            while end_pos < n:
                if token_ids[end_pos] == im_end_id:
                    spans.append((body_start, end_pos + 1))
                    pos = end_pos + 1
                    found_end = True
                    break
                end_pos += 1
            if not found_end:
                spans.append((body_start, n))
                break
        else:
            pos += 1
    return spans


def build_supervised_labels(
    input_ids: list[int],
    assistant_spans: list[tuple[int, int]],
    *,
    ignore_index: int = -100,
) -> list[int]:
    """Create strict Assistant-only Loss Masking labels aligned with ``input_ids``."""
    labels = [ignore_index] * len(input_ids)
    n = len(input_ids)
    for start, end in assistant_spans:
        lo = max(0, int(start))
        hi = min(n, int(end))
        for idx in range(lo, hi):
            labels[idx] = input_ids[idx]
    return labels


def discover_lora_target_modules(
    module_names: Iterable[str],
    *,
    include_linear_attn: bool = True,
    include_vision_merger: bool = False,
) -> list[str]:
    """Select exact linear module paths in Qwen3.5 trunk while strictly excluding ``mtp.*`` & embeddings."""
    allowed_leafs = set(_STD_ATTN_PROJS) | set(_MLP_PROJS)
    if include_linear_attn:
        allowed_leafs |= _LINEAR_ATTN_PROJS

    targets: list[str] = []
    for raw_name in module_names:
        name = str(raw_name).strip()
        if not name:
            continue
        if name.startswith("mtp.") or ".mtp." in name:
            continue
        if "embed_tokens" in name or "lm_head" in name or "pos_embed" in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if ".visual." in name or name.startswith("visual.") or name.startswith("model.visual."):
            if include_vision_merger and ".merger." in name and leaf in _MERGER_PROJS:
                targets.append(name)
            continue
        if leaf in allowed_leafs:
            targets.append(name)
    return sorted(set(targets))


def resolve_image_path(image_ref: str, data_root: Path) -> Path:
    """Resolve an image path relative to dataset folder, parent finetune dir, or repo root."""
    p = Path(image_ref)
    if p.is_absolute():
        if p.is_file():
            return p
        raise FileNotFoundError(f"Missing image file: {image_ref!r}")
    for base in (data_root, data_root.parent, REPO_ROOT):
        cand = base / p
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing image file {image_ref!r} under {data_root} or {REPO_ROOT}")


def _has_thought_turn(messages: list[dict]) -> bool:
    return any(
        m.get("role") == "assistant" and "<|thought_start|>" in str(m.get("content", ""))
        for m in messages
    )


def load_jsonl_records(
    jsonl_path: Path,
    *,
    max_frames_per_window: int = 0,
    require_thoughts: bool = False,
) -> list[dict]:
    """Load SFT JSONL windows, optionally sub-windowing long trajectories to fit GPU VRAM."""
    rows: list[dict] = []
    for raw in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        messages = rec.get("messages") or []
        if require_thoughts and int(rec.get("thought_turns", 0)) <= 0 and not _has_thought_turn(messages):
            continue

        if not messages or messages[0].get("role") != "system":
            continue
        pairs = messages[1:]
        if max_frames_per_window > 0 and (len(pairs) // 2) > max_frames_per_window:
            step = max_frames_per_window * 2
            for start in range(0, len(pairs), step):
                sub_pairs = pairs[start : start + step]
                if len(sub_pairs) < 2:
                    continue
                if require_thoughts and not _has_thought_turn(sub_pairs):
                    continue
                sub_rec = dict(rec)
                sub_rec["id"] = f"{rec.get('id', 'rec')}_chunk{start // step}"
                sub_rec["messages"] = [messages[0], *sub_pairs]
                rows.append(sub_rec)
        else:
            if require_thoughts and not _has_thought_turn(pairs):
                continue
            rows.append(rec)
    return rows


def compute_sparse_causal_lm_loss(model, batch_dev: dict):
    """Compute exact causal LM cross-entropy ONLY on supervised (label != -100) positions.

    Uses Qwen3.5's native ``logits_to_keep`` index slicing so ``lm_head`` and FP32
    softmax never materialize the full ``[1, seq_len, 248320]`` logits tensor.
    """
    import torch.nn.functional as F

    labels = batch_dev["labels"]
    if labels.shape[0] != 1:
        return model(**batch_dev).loss
    shift_labels = labels[0, 1:]
    keep_idx = (shift_labels != -100).nonzero(as_tuple=False).squeeze(-1)
    if keep_idx.numel() == 0:
        raise RuntimeError("Sample has 0 supervised tokens after causal shift")
    forward_inputs = {k: v for k, v in batch_dev.items() if k != "labels"}
    out = model(**forward_inputs, logits_to_keep=keep_idx)
    target_ids = shift_labels[keep_idx]
    return F.cross_entropy(out.logits[0].float(), target_ids)


@dataclass
class TrainConfig:
    model_path: str
    data_dir: Path
    output_dir: Path
    stage: str = "instant"
    quantization: str = "auto"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: float = 2.0
    reasoning_epochs: float | None = None
    grad_accum_steps: int = 8
    max_frames_per_window: int = 24
    warmup_ratio: float = 0.08
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    include_linear_attn: bool = True
    include_vision_merger: bool = False
    eval_every_steps: int = 25
    save_every_steps: int = 10
    save_copy_dir: Path | None = None
    resume_from: Path | None = None
    hf_repo_id: str | None = None
    hf_path_prefix: str = "adapters/gtavc_run1"
    hub_base_model: str = "LumineResearch/Lumine2"
    seed: int = 42


def _extract_ordered_image_refs(messages: list[dict]) -> list[str]:
    refs: list[str] = []
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in ("image", "image_url"):
                    refs.append(str(block.get("image") or block.get("image_url") or ""))
    return refs


def format_model_overview(
    *,
    model_config,
    quant: str,
    target_modules: list[str],
    cfg: TrainConfig,
    gpu_name: str,
    vram_alloc_gb: float,
    vram_reserved_gb: float,
    vram_total_gb: float,
    trainable_params_count: int,
    all_params_count: int,
    resumed: bool,
) -> str:
    """Build a concise, config-layout-safe summary block for training startup logs."""
    archs = getattr(model_config, "architectures", None) or []
    arch_str = ", ".join(str(a) for a in archs) if archs else type(model_config).__name__
    model_type = getattr(model_config, "model_type", None)
    if model_type:
        arch_str = f"{arch_str} (model_type={model_type})"

    text_cfg = getattr(model_config, "text_config", model_config)
    text_parts = []
    for label, attr in (
        ("layers", "num_hidden_layers"),
        ("hidden_size", "hidden_size"),
        ("vocab_size", "vocab_size"),
        ("max_pos", "max_position_embeddings"),
    ):
        val = getattr(text_cfg, attr, None)
        if val is not None:
            text_parts.append(f"{label}={val}")

    vis_cfg = getattr(model_config, "vision_config", None)
    vis_parts = []
    if vis_cfg is not None:
        depth = getattr(vis_cfg, "depth", None)
        if depth is None:
            depth = getattr(vis_cfg, "num_hidden_layers", None)
        if depth is not None:
            vis_parts.append(f"depth={depth}")
        vis_hidden = getattr(vis_cfg, "hidden_size", None)
        if vis_hidden is not None:
            vis_parts.append(f"hidden_size={vis_hidden}")

    pct = 100.0 * trainable_params_count / max(1, all_params_count)
    param_line = (
        f"trainable={trainable_params_count:,} ({trainable_params_count / 1e6:.2f}M) / "
        f"total={all_params_count:,} ({pct:.2f}%)"
    )
    if quant == "4bit":
        param_line += " [base 4-bit weights packed]"

    leaf_counts = Counter(name.rsplit(".", 1)[-1] for name in target_modules)
    breakdown = ", ".join(f"{k}={v}" for k, v in sorted(leaf_counts.items())) or "none"
    hf_dest = f"hf://{cfg.hf_repo_id}/{cfg.hf_path_prefix}" if cfg.hf_repo_id else "disabled"

    lines = [
        "[train_lora] === Model Overview ===",
        f"  Architecture         : {arch_str}",
    ]
    if text_parts:
        lines.append(f"  Text trunk           : {', '.join(text_parts)}")
    if vis_parts:
        lines.append(f"  Vision encoder       : {', '.join(vis_parts)}")
    lines.extend([
        f"  Parameters           : {param_line}",
        (
            f"  LoRA config          : r={cfg.lora_r}, alpha={cfg.lora_alpha}, dropout={cfg.lora_dropout}, "
            f"linear_attn={cfg.include_linear_attn}, vision_merger={cfg.include_vision_merger}, "
            f"targets={len(target_modules)}"
        ),
        f"  LoRA target breakdown: {breakdown}",
        "  Frozen/excluded      : mtp.*=excluded, embed_tokens/lm_head=excluded",
        (
            f"  Training & sync      : stage={cfg.stage}, quant={quant}, epochs={cfg.epochs}, "
            f"reasoning_epochs={cfg.reasoning_epochs}, grad_accum={cfg.grad_accum_steps}, "
            f"max_frames={cfg.max_frames_per_window}, lr={cfg.learning_rate:.1e}, "
            f"save_every={cfg.save_every_steps}, resumed={resumed}"
        ),
        f"  Checkpoints          : local={cfg.output_dir}, drive={cfg.save_copy_dir or 'disabled'}, hf={hf_dest}",
        (
            f"  GPU / VRAM (post-load): {gpu_name} | allocated={vram_alloc_gb:.2f}GB, "
            f"reserved={vram_reserved_gb:.2f}GB / total={vram_total_gb:.1f}GB"
        ),
        "[train_lora] ======================",
    ])
    return "\n".join(lines)


def _is_local_model_ref(ref: str, model_path: str) -> bool:
    val = str(ref or "").strip()
    if not val:
        return True
    if val.startswith(("/", "./", "../", "~")) or "\\" in val or ":" in val:
        return True
    if val == model_path and (
        model_path.startswith(("/", "./", "../", "~"))
        or "\\" in model_path
        or ":" in model_path
        or Path(model_path).exists()
    ):
        return True
    return False


def sanitize_adapter_metadata_for_hub(
    output_dir: Path,
    model_path: str,
    hub_base_model: str = "LumineResearch/Lumine2",
) -> None:
    """Replace local filesystem base_model paths in PEFT adapter metadata with a valid Hub repo ID."""
    canonical = (hub_base_model or "").strip()
    if not canonical:
        return

    cfg_path = Path(output_dir) / "adapter_config.json"
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_val = data.get("base_model_name_or_path")
        if base_val is None or _is_local_model_ref(str(base_val), model_path):
            data["base_model_name_or_path"] = canonical
            cfg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    readme_path = Path(output_dir) / "README.md"
    if readme_path.is_file():
        text = readme_path.read_text(encoding="utf-8")
        new_text = text

        def _replace_yaml_base(match: re.Match[str]) -> str:
            prefix, raw_val = match.group(1), match.group(2).strip()
            unquoted = raw_val.strip("'\"")
            if _is_local_model_ref(unquoted, model_path):
                return f"{prefix}{canonical}"
            return match.group(0)

        new_text = re.sub(
            r"(?m)^(base_model:\s*)(.+?)\s*$",
            _replace_yaml_base,
            new_text,
        )
        if model_path and _is_local_model_ref(model_path, model_path):
            new_text = new_text.replace(model_path, canonical)
        if new_text != text:
            readme_path.write_text(new_text, encoding="utf-8")


def run_training(cfg: TrainConfig) -> dict:
    """Execute LoRA/QLoRA fine-tuning and save PEFT adapter + summary metrics."""
    import torch
    from PIL import Image
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for train_lora.py")

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    quant = cfg.quantization.lower()
    if quant == "auto":
        quant = "4bit" if vram_gb < 36.0 else "bf16"
    print(f"[train_lora] GPU={torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB) quantization={quant}", flush=True)

    processor = AutoProcessor.from_pretrained(cfg.model_path, trust_remote_code=True)
    tokenizer = processor.tokenizer
    header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not header_ids or im_end_id is None or im_end_id < 0:
        raise RuntimeError("Failed to locate ChatML assistant delimiter tokens in tokenizer")

    load_kwargs: dict = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if quant == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    if not sys.stderr.isatty():
        try:
            from transformers.utils import logging as hf_logging

            hf_logging.disable_progress_bar()
        except Exception:
            pass
    t_load = time.monotonic()
    print(f"[train_lora] Loading base model from {cfg.model_path} (quantization={quant}) ...", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(cfg.model_path, **load_kwargs)
    print(f"[train_lora] Base model loaded in {time.monotonic() - t_load:.1f}s", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    if quant == "4bit":
        for name, p in model.named_parameters():
            if p.ndim == 1 and p.dtype in (torch.float16, torch.bfloat16):
                p.data = p.data.to(torch.float32)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.config.use_cache = False

    target_modules = discover_lora_target_modules(
        (name for name, _ in model.named_modules()),
        include_linear_attn=cfg.include_linear_attn,
        include_vision_merger=cfg.include_vision_merger,
    )
    if not target_modules:
        raise RuntimeError("No matching LoRA target modules discovered in loaded model")
    print(f"[train_lora] Discovered {len(target_modules)} LoRA target linear modules", flush=True)

    resumed = False
    resume_state: dict = {}
    stage_summaries: list[dict] = []
    if cfg.resume_from is not None and (cfg.resume_from / "adapter_config.json").is_file():
        print(f"[train_lora] Resuming LoRA weights from {cfg.resume_from}", flush=True)
        model = PeftModel.from_pretrained(model, str(cfg.resume_from), is_trainable=True)
        resumed = True
        state_path = cfg.resume_from / "train_state.json"
        if state_path.is_file():
            resume_state = json.loads(state_path.read_text(encoding="utf-8"))
        summary_path = cfg.resume_from / "train_summary.json"
        if summary_path.is_file():
            prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            done_set = set(resume_state.get("completed_stages") or [])
            stage_summaries = [
                s for s in prev_summary.get("stages", []) if s.get("stage") in done_set
            ]
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    sys.stdout.flush()
    if hasattr(model, "get_nb_trainable_parameters"):
        trainable_cnt, total_cnt = model.get_nb_trainable_parameters()
    else:
        trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_cnt = sum(p.numel() for p in model.parameters())
    print(
        format_model_overview(
            model_config=model.config,
            quant=quant,
            target_modules=target_modules,
            cfg=cfg,
            gpu_name=torch.cuda.get_device_name(0),
            vram_alloc_gb=torch.cuda.memory_allocated() / 1e9,
            vram_reserved_gb=torch.cuda.memory_reserved() / 1e9,
            vram_total_gb=vram_gb,
            trainable_params_count=int(trainable_cnt),
            all_params_count=int(total_cnt),
            resumed=resumed,
        ),
        flush=True,
    )

    def _collate_record(rec: dict) -> dict[str, torch.Tensor]:
        messages = rec["messages"]
        full_text, _ = render_turn_segments(messages)
        img_refs = _extract_ordered_image_refs(messages)
        pil_images = []
        for ref in img_refs:
            resolved = resolve_image_path(ref, cfg.data_dir)
            with Image.open(resolved) as im:
                pil_images.append(im.convert("RGB"))

        batch = processor(
            text=[full_text],
            images=pil_images if pil_images else None,
            return_tensors="pt",
        )
        ids_list = batch["input_ids"][0].tolist()
        spans = find_assistant_spans(ids_list, header_ids, im_end_id)
        if not spans:
            raise RuntimeError(f"No assistant spans found in tokenized sample {rec.get('id')}")
        labels = build_supervised_labels(ids_list, spans, ignore_index=-100)
        batch["labels"] = torch.tensor([labels], dtype=torch.long)
        return batch

    stages_to_run: list[tuple[str, Path, Path, bool]] = []
    if cfg.stage in ("instant", "both"):
        stages_to_run.append((
            "instant",
            cfg.data_dir / "train_instant.jsonl",
            cfg.data_dir / "val_instant.jsonl",
            False,
        ))
    if cfg.stage in ("reasoning", "both"):
        stages_to_run.append((
            "reasoning",
            cfg.data_dir / "train_reasoning.jsonl",
            cfg.data_dir / "val_reasoning.jsonl",
            cfg.stage == "both",
        ))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = None
    if quant == "4bit":
        try:
            from bitsandbytes.optim import PagedAdamW8bit

            optimizer = PagedAdamW8bit(
                trainable_params,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )
            print("[train_lora] Using PagedAdamW8bit optimizer", flush=True)
        except Exception as exc:
            print(f"[train_lora] PagedAdamW8bit unavailable ({exc}); falling back to AdamW", flush=True)
    if optimizer is None:
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

    def _resolve_hf_token() -> str | None:
        tok = (os.environ.get("HF_TOKEN") or "").strip()
        if tok:
            return tok
        tok_file = Path("/root/.hf_token")
        if tok_file.is_file():
            return tok_file.read_text(encoding="utf-8").strip() or None
        return None

    def _save_snapshot(status: str, stages_data: list[dict], state_dict: dict | None = None) -> dict:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(cfg.output_dir))
        sanitize_adapter_metadata_for_hub(cfg.output_dir, cfg.model_path, cfg.hub_base_model)
        summary_obj = {
            "status": status,
            "base_model": cfg.model_path,
            "quantization": quant,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "target_modules_count": len(target_modules),
            "stages": stages_data,
        }
        (cfg.output_dir / "train_summary.json").write_text(
            json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if state_dict is not None:
            (cfg.output_dir / "train_state.json").write_text(
                json.dumps(state_dict, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if cfg.save_copy_dir is not None:
            try:
                cfg.save_copy_dir.mkdir(parents=True, exist_ok=True)
                for fname in ("adapter_config.json", "adapter_model.safetensors", "train_summary.json", "train_state.json"):
                    src = cfg.output_dir / fname
                    if src.is_file():
                        shutil.copy2(src, cfg.save_copy_dir / fname)
            except Exception as copy_exc:
                print(f"[train_lora] Warning: failed copying checkpoint to {cfg.save_copy_dir}: {copy_exc}", flush=True)
        if cfg.hf_repo_id:
            try:
                from huggingface_hub import HfApi

                tok = _resolve_hf_token()
                HfApi(token=tok).upload_folder(
                    folder_path=str(cfg.output_dir),
                    path_in_repo=cfg.hf_path_prefix,
                    repo_id=cfg.hf_repo_id,
                    repo_type="model",
                    ignore_patterns=["README.md", "README.md.*"],
                    commit_message=f"gtavc lora {status}",
                )
                print(f"[train_lora] Synced -> hf://{cfg.hf_repo_id}/{cfg.hf_path_prefix} ({status})", flush=True)
            except Exception as hf_exc:
                print(f"[train_lora] Warning: HF upload failed ({hf_exc})", flush=True)
        return summary_obj

    completed_stages = list(resume_state.get("completed_stages") or []) if resumed else []
    resume_stage_name = resume_state.get("current_stage") if resumed else None
    resume_opt_step = int(resume_state.get("opt_step") or 0) if resumed else 0
    resume_micro_idx = int(resume_state.get("micro_idx") or 0) if resumed else 0
    device = next(model.parameters()).device

    for stage_name, train_path, val_path, require_thoughts in stages_to_run:
        if stage_name in completed_stages:
            print(f"[train_lora] Resuming: skipping completed stage={stage_name}", flush=True)
            continue
        if not train_path.is_file():
            print(f"[train_lora] Skipping stage={stage_name}: missing {train_path}")
            continue
        train_recs = load_jsonl_records(
            train_path,
            max_frames_per_window=cfg.max_frames_per_window,
            require_thoughts=require_thoughts,
        )
        if not train_recs:
            print(f"[train_lora] Skipping stage={stage_name}: 0 eligible training windows")
            continue
        val_recs = (
            load_jsonl_records(val_path, max_frames_per_window=cfg.max_frames_per_window)
            if val_path.is_file()
            else []
        )

        stage_epochs = (
            cfg.reasoning_epochs
            if (stage_name == "reasoning" and cfg.reasoning_epochs is not None)
            else cfg.epochs
        )
        total_micro_steps = max(1, int(math.ceil(len(train_recs) * stage_epochs)))
        total_opt_steps = max(1, math.ceil(total_micro_steps / max(1, cfg.grad_accum_steps)))
        warmup_steps = max(1, int(total_opt_steps * cfg.warmup_ratio))

        def _lr_multiplier(opt_step: int) -> float:
            if opt_step < warmup_steps:
                return float(opt_step + 1) / float(warmup_steps)
            progress = float(opt_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

        print(
            f"[train_lora] Stage={stage_name}: epochs={stage_epochs} train_windows={len(train_recs)} "
            f"val_windows={len(val_recs)} opt_steps={total_opt_steps}",
            flush=True,
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        opt_step = 0
        micro_idx = 0
        losses: list[float] = []
        t_stage_start = time.monotonic()

        epochs_int = int(math.floor(stage_epochs))
        rem_frac = stage_epochs - epochs_int
        indices_all: list[int] = []
        for ep in range(max(0, epochs_int)):
            order = list(range(len(train_recs)))
            random.Random(cfg.seed + ep).shuffle(order)
            indices_all.extend(order)
        if rem_frac > 0 or not indices_all:
            order = list(range(len(train_recs)))
            random.Random(cfg.seed + max(0, epochs_int)).shuffle(order)
            take_n = max(1, int(round(len(order) * (rem_frac if rem_frac > 0 else stage_epochs))))
            indices_all.extend(order[:take_n])

        total_planned_micro = len(indices_all)
        if resume_stage_name == stage_name and resume_micro_idx > 0:
            if resume_micro_idx < total_planned_micro:
                opt_step = resume_opt_step
                micro_idx = resume_micro_idx
                indices_all = indices_all[resume_micro_idx:]
                print(
                    f"[train_lora] Resuming stage={stage_name} from micro_idx={micro_idx}/{total_planned_micro} "
                    f"(opt_step={opt_step}/{total_opt_steps})",
                    flush=True,
                )
            resume_stage_name = None
            resume_opt_step = 0
            resume_micro_idx = 0

        for rec_i in indices_all:
            batch = _collate_record(train_recs[rec_i])
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw_loss_t = compute_sparse_causal_lm_loss(model, batch_dev)
                loss = raw_loss_t / cfg.grad_accum_steps
            loss.backward()
            raw_loss = float(raw_loss_t.detach().item())
            losses.append(raw_loss)
            micro_idx += 1
            if len(losses) == 1:
                print(
                    f"  [{stage_name}] first micro-step backward OK "
                    f"(loss={raw_loss:.4f}, elapsed={time.monotonic() - t_stage_start:.1f}s, "
                    f"VRAM={torch.cuda.memory_allocated() / 1e9:.2f}GB)",
                    flush=True,
                )

            if micro_idx % cfg.grad_accum_steps == 0 or micro_idx == total_planned_micro:
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                lr_now = cfg.learning_rate * _lr_multiplier(opt_step)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                elapsed = time.monotonic() - t_stage_start
                done_steps_now = max(1, len(losses) // max(1, cfg.grad_accum_steps))
                sec_per_step = elapsed / done_steps_now
                eta_min = sec_per_step * max(0, total_opt_steps - opt_step) / 60.0
                recent_avg = sum(losses[-cfg.grad_accum_steps :]) / min(len(losses), cfg.grad_accum_steps)
                vram_used = torch.cuda.memory_allocated() / 1e9
                print(
                    f"  [{stage_name}] step {opt_step}/{total_opt_steps} "
                    f"loss={recent_avg:.4f} lr={lr_now:.2e} "
                    f"elapsed={elapsed:.0f}s ({sec_per_step:.1f}s/step, eta={eta_min:.1f}m) VRAM={vram_used:.2f}GB",
                    flush=True,
                )
                if cfg.save_every_steps > 0 and opt_step % cfg.save_every_steps == 0 and opt_step < total_opt_steps:
                    partial_summary = [*stage_summaries, {
                        "stage": stage_name,
                        "status": "in_progress",
                        "train_windows": len(train_recs),
                        "opt_steps_done": opt_step,
                        "opt_steps_total": total_opt_steps,
                        "mean_train_loss": round(sum(losses) / max(1, len(losses)), 4),
                    }]
                    _save_snapshot(
                        "in_progress",
                        partial_summary,
                        state_dict={
                            "completed_stages": completed_stages,
                            "current_stage": stage_name,
                            "opt_step": opt_step,
                            "micro_idx": micro_idx,
                        },
                    )

        val_loss = None
        if val_recs:
            model.eval()
            v_losses: list[float] = []
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for vrec in val_recs[: min(20, len(val_recs))]:
                    vb = {k: v.to(device) for k, v in _collate_record(vrec).items()}
                    v_losses.append(float(compute_sparse_causal_lm_loss(model, vb).item()))
            if v_losses:
                val_loss = round(sum(v_losses) / len(v_losses), 4)
            model.train()

        stage_elapsed = round(time.monotonic() - t_stage_start, 1)
        stage_summaries.append({
            "stage": stage_name,
            "epochs": stage_epochs,
            "train_windows": len(train_recs),
            "val_windows": len(val_recs),
            "opt_steps": opt_step,
            "elapsed_sec": stage_elapsed,
            "mean_train_loss": round(sum(losses) / max(1, len(losses)), 4),
            "final_train_loss": round(losses[-1], 4) if losses else None,
            "val_loss": val_loss,
        })
        completed_stages.append(stage_name)
        _save_snapshot(
            f"stage_{stage_name}_done",
            stage_summaries,
            state_dict={
                "completed_stages": completed_stages,
                "current_stage": None,
                "opt_step": 0,
                "micro_idx": 0,
            },
        )
        print(f"[train_lora] Stage={stage_name} done in {stage_elapsed}s -> val_loss={val_loss}", flush=True)

    if not stage_summaries:
        raise RuntimeError(f"No training stages executed under {cfg.data_dir}")

    summary = _save_snapshot(
        "completed",
        stage_summaries,
        state_dict={
            "completed_stages": completed_stages,
            "current_stage": None,
            "opt_step": 0,
            "micro_idx": 0,
        },
    )
    print(f"[train_lora] Saved LoRA adapter -> {cfg.output_dir}", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Lumine2 (Qwen3.5-9B) with LoRA/QLoRA.")
    parser.add_argument("--model-path", required=True, help="Local LumineResearch/Lumine2 model folder")
    parser.add_argument("--data-dir", required=True, help="Dataset directory containing train_*.jsonl")
    parser.add_argument("--output-dir", required=True, help="Output folder for PEFT LoRA adapter")
    parser.add_argument("--stage", choices=("instant", "reasoning", "both"), default="both")
    parser.add_argument("--quantization", choices=("auto", "4bit", "bf16"), default="auto")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--reasoning-epochs", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-frames-per-window", type=int, default=24)
    parser.add_argument("--save-every-steps", type=int, default=10)
    parser.add_argument("--save-copy-dir", default=None, help="Optional backup dir (e.g. Drive) updated on each save")
    parser.add_argument("--resume-from", default=None, help="Optional PEFT adapter dir to resume from")
    parser.add_argument("--hf-repo-id", default=None, help="Optional private HF repo to mirror checkpoints")
    parser.add_argument("--hf-path-prefix", default="adapters/gtavc_run1")
    parser.add_argument("--hub-base-model", default="LumineResearch/Lumine2", help="Canonical Hugging Face model ID recorded in adapter metadata/card")
    parser.add_argument("--include-vision-merger", action="store_true")
    parser.add_argument("--no-linear-attn", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = TrainConfig(
        model_path=args.model_path,
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        stage=args.stage,
        quantization=args.quantization,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.lr,
        epochs=args.epochs,
        reasoning_epochs=args.reasoning_epochs,
        grad_accum_steps=args.grad_accum,
        max_frames_per_window=args.max_frames_per_window,
        save_every_steps=args.save_every_steps,
        save_copy_dir=Path(args.save_copy_dir) if args.save_copy_dir else None,
        resume_from=Path(args.resume_from) if args.resume_from else None,
        hf_repo_id=args.hf_repo_id,
        hf_path_prefix=args.hf_path_prefix,
        hub_base_model=args.hub_base_model,
        include_linear_attn=not args.no_linear_attn,
        include_vision_merger=args.include_vision_merger,
        seed=args.seed,
    )
    run_training(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
