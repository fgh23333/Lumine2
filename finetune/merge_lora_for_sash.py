"""Shard-level lossless LoRA merger preserving Lumine2 ``mtp.*`` draft heads and ``model.visual.*``.

``sash.engine.load_weights()`` requires all 15 ``mtp.*`` speculative draft tensors
and ``model.visual.*`` vision encoder weights to coexist alongside the Qwen3.5 trunk
in BF16/F16/F32 safetensors shards. Hugging Face ``save_pretrained()`` strips
``mtp.*`` weights; this tool instead patches matching tensors directly across each
base safetensors shard in FP32 and copies every remaining tensor verbatim.

Works both with ``torch`` + ``safetensors`` (GPU/Colab) and with a built-in pure NumPy
safetensors codec (supporting BF16/F16/F32) for zero-dependency CPU verification.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import struct
from typing import Any

import numpy as np

REQUIRED_MTP_KEYS: tuple[str, ...] = (
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.fc.weight",
    "mtp.layers.0.input_layernorm.weight",
    "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.mlp.gate_proj.weight",
    "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight",
    "mtp.norm.weight",
)

REQUIRED_CORE_KEYS: tuple[str, ...] = (
    "model.language_model.embed_tokens.weight",
    "model.language_model.norm.weight",
)

REQUIRED_VISION_KEYS: tuple[str, ...] = (
    "model.visual.patch_embed.proj.weight",
    "model.visual.pos_embed.weight",
    "model.visual.merger.linear_fc1.weight",
    "model.visual.merger.linear_fc2.weight",
)

_NON_WEIGHT_COPY_EXTS = frozenset({".json", ".txt", ".jinja", ".model", ".py", ".tiktoken"})


@dataclass
class RawTensor:
    dtype: str
    shape: tuple[int, ...]
    raw_bytes: bytes


def _bf16_bytes_to_f32(raw_bytes: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def raw_tensor_to_f32(t: RawTensor) -> np.ndarray:
    if t.dtype == "BF16":
        return _bf16_bytes_to_f32(t.raw_bytes, t.shape)
    if t.dtype == "F16":
        return np.frombuffer(t.raw_bytes, dtype="<f2").reshape(t.shape).astype(np.float32)
    if t.dtype == "F32":
        return np.frombuffer(t.raw_bytes, dtype="<f4").reshape(t.shape).copy()
    raise ValueError(f"Unsupported float tensor dtype {t.dtype!r} for LoRA math")


def f32_to_raw_tensor(arr: np.ndarray, target_dtype: str) -> RawTensor:
    shape = tuple(int(d) for d in arr.shape)
    if target_dtype == "BF16":
        return RawTensor("BF16", shape, _f32_to_bf16_bytes(arr))
    if target_dtype == "F16":
        return RawTensor("F16", shape, np.ascontiguousarray(arr, dtype="<f2").tobytes())
    if target_dtype == "F32":
        return RawTensor("F32", shape, np.ascontiguousarray(arr, dtype="<f4").tobytes())
    raise ValueError(f"Unsupported target float dtype {target_dtype!r}")


def read_safetensors_numpy(path: Path) -> tuple[dict[str, RawTensor], dict[str, Any]]:
    """Read a safetensors file without external dependencies, preserving exact bytes."""
    data = Path(path).read_bytes()
    if len(data) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    header_len = struct.unpack("<Q", data[:8])[0]
    header_end = 8 + header_len
    if header_end > len(data):
        raise ValueError(f"Corrupt safetensors header length in {path}")
    header = json.loads(data[8:header_end].decode("utf-8"))
    metadata = header.get("__metadata__") or {}
    tensors: dict[str, RawTensor] = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = data[header_end + start : header_end + end]
        tensors[key] = RawTensor(
            dtype=str(info["dtype"]),
            shape=tuple(int(d) for d in info["shape"]),
            raw_bytes=raw,
        )
    return tensors, metadata


def write_safetensors_numpy(
    path: Path,
    tensors: dict[str, RawTensor],
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write a safetensors file from ``RawTensor`` entries."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        t = tensors[key]
        raw = t.raw_bytes
        end = offset + len(raw)
        header[key] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fout:
        fout.write(struct.pack("<Q", len(header_bytes)))
        fout.write(header_bytes)
        for chunk in chunks:
            fout.write(chunk)


def _load_safetensors_dict(path: Path) -> tuple[dict[str, RawTensor], dict[str, Any]]:
    return read_safetensors_numpy(path)


def _normalize_adapter_target_key(raw_prefix: str) -> str:
    """Convert PEFT prefix (without .lora_A/.lora_B...) to base checkpoint ``*.weight`` key."""
    key = raw_prefix
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    elif key.startswith("base_model."):
        key = key[len("base_model.") :]
    return f"{key}.weight"


def _pattern_lookup(pattern: dict[str, Any] | None, module_prefix: str, default: float) -> float:
    if not pattern:
        return default
    if module_prefix in pattern:
        return float(pattern[module_prefix])
    for pat_key, val in pattern.items():
        if module_prefix.endswith(pat_key) or pat_key in module_prefix:
            return float(val)
    return default


def extract_lora_pairs(
    adapter_tensors: dict[str, RawTensor],
    adapter_config: dict[str, Any],
) -> dict[str, tuple[np.ndarray, np.ndarray, float]]:
    """Pair ``lora_A`` and ``lora_B`` tensors and compute effective scaling per target weight."""
    default_r = float(adapter_config.get("r", 16))
    default_alpha = float(adapter_config.get("lora_alpha", default_r))
    use_rslora = bool(adapter_config.get("use_rslora", False))
    rank_pattern = adapter_config.get("rank_pattern") or {}
    alpha_pattern = adapter_config.get("alpha_pattern") or {}

    grouped: dict[str, dict[str, RawTensor]] = {}
    for key, tensor in adapter_tensors.items():
        if ".lora_A." in key:
            prefix = key.split(".lora_A.", 1)[0]
            grouped.setdefault(prefix, {})["A"] = tensor
        elif ".lora_B." in key:
            prefix = key.split(".lora_B.", 1)[0]
            grouped.setdefault(prefix, {})["B"] = tensor

    if not grouped:
        raise ValueError("No lora_A / lora_B tensors found in adapter_model.safetensors")

    pairs: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for raw_prefix, entry in grouped.items():
        if "A" not in entry or "B" not in entry:
            raise ValueError(f"Incomplete LoRA pair for {raw_prefix!r}: {sorted(entry)}")
        target_key = _normalize_adapter_target_key(raw_prefix)
        clean_mod = raw_prefix.removeprefix("base_model.model.").removeprefix("base_model.")
        a_f32 = raw_tensor_to_f32(entry["A"])
        b_f32 = raw_tensor_to_f32(entry["B"])
        r_val = float(a_f32.shape[0]) if a_f32.ndim == 2 else _pattern_lookup(rank_pattern, clean_mod, default_r)
        alpha_val = _pattern_lookup(alpha_pattern, clean_mod, default_alpha)
        scale = alpha_val / (math.sqrt(r_val) if use_rslora else max(1.0, r_val))
        pairs[target_key] = (a_f32, b_f32, scale)
    return pairs


def _apply_lora_to_raw(base_t: RawTensor, a_f32: np.ndarray, b_f32: np.ndarray, scale: float) -> RawTensor:
    base_f32 = raw_tensor_to_f32(base_t)
    delta = (b_f32 @ a_f32) * np.float32(scale)
    if base_f32.shape != delta.shape:
        raise ValueError(
            f"Shape mismatch merging LoRA delta {delta.shape} into base weight {base_f32.shape}"
        )
    merged = base_f32 + delta
    return f32_to_raw_tensor(merged, base_t.dtype)


def _apply_lora_torch(base_tensor, a_np: np.ndarray, b_np: np.ndarray, scale: float):
    import torch

    orig_dtype = base_tensor.dtype
    device = base_tensor.device
    a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float32)
    b_t = torch.from_numpy(b_np).to(device=device, dtype=torch.float32)
    merged = base_tensor.to(torch.float32) + (b_t @ a_t) * float(scale)
    return merged.to(orig_dtype)


def merge_lora_shards(
    base_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Merge PEFT LoRA adapter into base safetensors shards while preserving ``mtp.*`` & ``model.visual.*``."""
    base_path = Path(base_dir)
    adapter_path = Path(adapter_dir)
    out_path = Path(output_dir)

    if not (base_path / "config.json").is_file():
        raise FileNotFoundError(f"Base model config.json not found in {base_path}")
    cfg_path = adapter_path / "adapter_config.json"
    weights_path = adapter_path / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {adapter_path}")

    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    adapter_tensors, _ = _load_safetensors_dict(weights_path)
    lora_pairs = extract_lora_pairs(adapter_tensors, adapter_cfg)

    shards = sorted(base_path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards found in {base_path}")

    try:
        import torch  # noqa: F401
        from safetensors import safe_open
        from safetensors.torch import save_file as st_save_file

        use_torch_st = True
    except ImportError:
        use_torch_st = False

    out_path.mkdir(parents=True, exist_ok=True)
    matched_targets: set[str] = set()
    preserved_mtp: set[str] = set()
    preserved_visual: set[str] = set()
    total_tensors = 0

    for shard in shards:
        dest_shard = out_path / shard.name
        if use_torch_st:
            import torch

            merged_dict: dict[str, Any] = {}
            with safe_open(shard, framework="pt", device="cpu") as handle:
                shard_meta = handle.metadata() or {}
                for key in handle.keys():
                    tensor = handle.get_tensor(key)
                    total_tensors += 1
                    if key.startswith("mtp."):
                        preserved_mtp.add(key)
                    if key.startswith("model.visual."):
                        preserved_visual.add(key)
                    if key in lora_pairs:
                        a_np, b_np, scale = lora_pairs[key]
                        if torch.cuda.is_available():
                            tensor = _apply_lora_torch(tensor.cuda(), a_np, b_np, scale).cpu()
                        else:
                            tensor = _apply_lora_torch(tensor, a_np, b_np, scale)
                        matched_targets.add(key)
                    merged_dict[key] = tensor
            st_save_file(merged_dict, str(dest_shard), metadata=shard_meta or None)
        else:
            shard_tensors, shard_meta = read_safetensors_numpy(shard)
            merged_raw: dict[str, RawTensor] = {}
            for key, raw_t in shard_tensors.items():
                total_tensors += 1
                if key.startswith("mtp."):
                    preserved_mtp.add(key)
                if key.startswith("model.visual."):
                    preserved_visual.add(key)
                if key in lora_pairs:
                    a_np, b_np, scale = lora_pairs[key]
                    merged_raw[key] = _apply_lora_to_raw(raw_t, a_np, b_np, scale)
                    matched_targets.add(key)
                else:
                    merged_raw[key] = raw_t
            write_safetensors_numpy(dest_shard, merged_raw, metadata=shard_meta)

    unmatched = sorted(set(lora_pairs.keys()) - matched_targets)
    if unmatched:
        raise RuntimeError(
            f"Refusing incomplete merge: {len(unmatched)} LoRA target key(s) did not match "
            f"any tensor in base shards: {unmatched[:10]}"
        )

    copied_files: list[str] = []
    for item in base_path.iterdir():
        if not item.is_file():
            continue
        if item.suffix == ".safetensors":
            continue
        if item.suffix.lower() in _NON_WEIGHT_COPY_EXTS or item.name in ("LICENSE", "README.md"):
            shutil.copy2(item, out_path / item.name)
            copied_files.append(item.name)

    report = verify_sash_checkpoint(out_path)
    report.update({
        "backend": "safetensors_torch" if use_torch_st else "numpy_fallback",
        "shards_merged": len(shards),
        "total_tensors": total_tensors,
        "lora_targets_merged": len(matched_targets),
        "preserved_mtp_tensors": len(preserved_mtp),
        "preserved_visual_tensors": len(preserved_visual),
        "copied_files": sorted(copied_files),
    })
    (out_path / "merge_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[merge_lora_for_sash] Merged {len(matched_targets)} LoRA weights across "
        f"{len(shards)} shard(s) ({report['backend']}) -> {out_path} | "
        f"mtp={len(preserved_mtp)} visual={len(preserved_visual)}"
    )
    return report


def verify_sash_checkpoint(checkpoint_dir: Path) -> dict[str, Any]:
    """Verify a checkpoint directory satisfies all ``sash.engine.load_weights`` requirements."""
    ckpt = Path(checkpoint_dir)
    cfg_file = ckpt / "config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Missing config.json in {ckpt}")
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    shards = sorted(ckpt.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors shards in {ckpt}")

    all_keys: set[str] = set()
    for shard in shards:
        tensors, _ = read_safetensors_numpy(shard)
        all_keys.update(tensors.keys())

    missing_core = [k for k in REQUIRED_CORE_KEYS if k not in all_keys]
    missing_mtp = [k for k in REQUIRED_MTP_KEYS if k not in all_keys]
    has_visual = any(k.startswith("model.visual.") for k in all_keys) or ("vision_config" in cfg)
    missing_visual = [k for k in REQUIRED_VISION_KEYS if k not in all_keys] if has_visual else []

    errors: list[str] = []
    if missing_core:
        errors.append(f"missing core weights: {missing_core}")
    if missing_mtp:
        errors.append(f"missing mtp draft weights: {missing_mtp}")
    if missing_visual:
        errors.append(f"missing vision weights: {missing_visual}")
    if errors:
        raise RuntimeError(f"Invalid sash checkpoint {ckpt}: " + "; ".join(errors))

    return {
        "ok": True,
        "checkpoint_dir": str(ckpt),
        "shard_count": len(shards),
        "total_keys": len(all_keys),
        "mtp_keys_present": len([k for k in REQUIRED_MTP_KEYS if k in all_keys]),
        "has_visual": has_visual,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Lumine2 PEFT LoRA adapter into base safetensors shards preserving mtp.* weights."
    )
    parser.add_argument("--base-model", required=True, help="Directory with base BF16 Lumine2 safetensors")
    parser.add_argument("--adapter-dir", required=True, help="Directory with adapter_config.json & adapter_model.safetensors")
    parser.add_argument("--output-dir", required=True, help="Output merged checkpoint directory for sash.server")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    merge_lora_shards(Path(args.base_model), Path(args.adapter_dir), Path(args.output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
