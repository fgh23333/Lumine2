"""Clean raw gameplay recordings and build Lumine2 Instant + Reasoning SFT JSONL datasets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT_ROOT = REPO_ROOT / "client"
SERVER_ROOT = REPO_ROOT / "server"
for _path in (str(CLIENT_ROOT), str(SERVER_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from lumine2_client.model.action_protocol import OBS_FPS, parse_output  # noqa: E402
from sash.protocol.reasoning_history import check_thought_format  # noqa: E402

_MOUSE_BUTTONS = frozenset({"lmb", "rmb", "mmb", "lb", "rb", "mb"})
_MENU_KEYS = frozenset({"up", "down", "left", "right", "enter", "esc"})
_CAMERA_KEYS = frozenset({"f", "h", "t", "g", "r"})
_MOVE_KEYS = frozenset({"w", "a", "s", "d"})


def resolve_input_mode(
    *,
    input_mode: str = "auto",
    game: str = "dynasty_warriors_5_cn",
    allow_mouse_flag: bool = False,
    metas: list[dict] | None = None,
    config_path: Path | None = None,
) -> str:
    """Determine whether to validate/build in 'pure_keyboard' or 'keyboard_mouse' mode."""
    mode = (input_mode or "auto").strip().lower()
    if mode in ("pure_keyboard", "keyboard_mouse"):
        return mode
    if allow_mouse_flag:
        return "keyboard_mouse"
    if metas:
        if any(m.get("allow_mouse") is True for m in metas):
            return "keyboard_mouse"
        if all(m.get("allow_mouse") is False for m in metas if "allow_mouse" in m) and any(
            "allow_mouse" in m for m in metas
        ):
            return "pure_keyboard"
    cfg_file = config_path or (CLIENT_ROOT / "config.json")
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        gcfg = (cfg.get("games") or {}).get(game, {})
        if "keyboard_only" in gcfg:
            return "pure_keyboard" if gcfg["keyboard_only"] else "keyboard_mouse"
    return "pure_keyboard" if game == "dynasty_warriors_5_cn" else "keyboard_mouse"


def assemble_system_prompt(
    *,
    game: str = "dynasty_warriors_5_cn",
    mode: str = "instant",
    instruction: str,
    history_rounds: int = 15,
    prompts_dir: Path | None = None,
) -> str:
    """Assemble Lumine2 game + mode system prompt exactly matching runtime prompts."""
    if mode not in ("instant", "reasoning"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    root = prompts_dir or (CLIENT_ROOT / "prompts")
    game_text = (root / "games" / f"{game}.txt").read_text(encoding="utf-8").strip()
    mode_suffix = ".en.txt" if game.endswith("_en") else ".txt"
    mode_text = (root / "modes" / f"{mode}{mode_suffix}").read_text(encoding="utf-8").strip()
    full = f"{game_text}\n\n{mode_text}"
    return (
        full.replace("<instruction>", instruction)
        .replace("<history_rounds>", str(history_rounds))
    )


def validate_action(
    action_str: str,
    *,
    pure_keyboard: bool = True,
) -> list[tuple[tuple[int, int, int], list[str]]]:
    """Validate legal Lumine2 action syntax and optionally enforce zero mouse input."""
    thought, parsed = parse_output(action_str)
    if thought:
        raise ValueError("Raw action_str must not already include a thought block")
    if pure_keyboard:
        for (dx, dy, wheel), keys in parsed:
            if dx != 0 or dy != 0 or wheel != 0:
                raise ValueError(f"Non-zero mouse movement found in pure-keyboard action: {(dx, dy, wheel)}")
            for key in keys:
                if key.casefold() in _MOUSE_BUTTONS:
                    raise ValueError(f"Mouse button {key!r} is disallowed in pure-keyboard action")
    return parsed


def validate_pure_keyboard_action(action_str: str) -> list[tuple[tuple[int, int, int], list[str]]]:
    """Validate that an action string is legal Lumine2 syntax and contains zero mouse input."""
    return validate_action(action_str, pure_keyboard=True)


def trim_idle_runs(rows: list[dict], *, max_consecutive_idle: int = 5) -> tuple[list[dict], int]:
    """Collapse idle streaks longer than max_consecutive_idle steps while keeping short pauses."""
    if max_consecutive_idle < 0:
        raise ValueError("max_consecutive_idle must be >= 0")
    kept: list[dict] = []
    idle_streak = 0
    dropped = 0
    for row in rows:
        slices = row.get("slices")
        is_idle = row.get("is_idle")
        if is_idle is None and isinstance(slices, list):
            is_idle = not any(slices)
        if is_idle and not row.get("bookmark"):
            idle_streak += 1
            if idle_streak > max_consecutive_idle:
                dropped += 1
                continue
        else:
            idle_streak = 0
        kept.append(row)
    return kept, dropped


def _step_canonical_key_set(parsed_action: list[tuple[tuple[int, int, int], list[str]]]) -> set[str]:
    return {k.casefold() for _, ks in parsed_action for k in ks}


def _slice_key_counts(parsed_action: list[tuple[tuple[int, int, int], list[str]]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for _, ks in parsed_action:
        counts.update(ks)
    return counts


def detect_keyframes(
    rows: list[dict],
    *,
    min_keyframe_gap: int = 15,
    game: str = "dynasty_warriors_5_cn",
) -> list[dict]:
    """Detect high-value tactical turning points for thought annotation."""
    keyframes: list[dict] = []
    last_kf_idx = -min_keyframe_gap
    prev_keys: set[str] = set()
    prev_idle = True
    prev_reverse_heavy = False
    is_dw5 = game == "dynasty_warriors_5_cn"

    for idx, row in enumerate(rows):
        parsed = row["_parsed"]
        curr_keys = _step_canonical_key_set(parsed)
        abs_dx = sum(abs(dx) for (dx, _, _), _ in parsed)
        abs_dy = sum(abs(dy) for (_, dy, _), _ in parsed)
        has_mouse = (abs_dx > 0) or (abs_dy > 0) or any(wh != 0 for (_, _, wh), _ in parsed)
        is_idle = (not curr_keys) and (not has_mouse)
        is_bookmark = bool(row.get("bookmark"))
        s_slices = sum(1 for _, ks in parsed if any(k.casefold() == "s" for k in ks))
        reverse_heavy = s_slices >= 3

        triggers: list[str] = []
        if is_bookmark:
            triggers.append("user_bookmark")
        if prev_idle and not is_idle:
            triggers.append("idle_to_active")

        if is_dw5:
            if "l" in curr_keys and "l" not in prev_keys:
                triggers.append("musou_start")
            if "shift" in curr_keys and ("i" in curr_keys or "j" in curr_keys) and not (
                "shift" in prev_keys and ("i" in prev_keys or "j" in prev_keys)
            ):
                triggers.append("grapple_start")
            if "n" in curr_keys and "n" not in prev_keys:
                triggers.append("special_skill")
            if "m" in curr_keys and "m" not in prev_keys:
                triggers.append("jump_or_mount")
            if ("f" in curr_keys or "h" in curr_keys) and not ("f" in prev_keys or "h" in prev_keys):
                triggers.append("camera_adjust")
            if ("enter" in curr_keys or "esc" in curr_keys) and not (
                "enter" in prev_keys or "esc" in prev_keys
            ):
                triggers.append("menu_confirm_or_back")
        else:
            if ("f" in curr_keys or "enter" in curr_keys) and not ("f" in prev_keys or "enter" in prev_keys):
                triggers.append("board_or_exit_vehicle")
            if ("lmb" in curr_keys or "rmb" in curr_keys) and not (
                "lmb" in prev_keys or "rmb" in prev_keys
            ):
                triggers.append("combat_fire_or_aim")
            if ("q" in curr_keys or "e" in curr_keys) and not ("q" in prev_keys or "e" in prev_keys):
                triggers.append("weapon_switch")
            if "space" in curr_keys and "space" not in prev_keys:
                triggers.append("handbrake_or_jump")
            if reverse_heavy and not prev_reverse_heavy:
                triggers.append("reverse_or_unstuck")
            if abs_dx >= 80:
                triggers.append("large_camera_turn")
            if "esc" in curr_keys and "esc" not in prev_keys:
                triggers.append("menu_toggle")

        prev_keys = curr_keys
        prev_idle = is_idle
        prev_reverse_heavy = reverse_heavy

        if not triggers:
            continue
        if not is_bookmark and (idx - last_kf_idx) < min_keyframe_gap:
            continue

        last_kf_idx = idx
        start_ctx = max(0, idx - 5)
        end_ctx = min(len(rows), idx + 6)
        context_summary = []
        for c_idx in range(start_ctx, end_ctx):
            c_parsed = rows[c_idx]["_parsed"]
            c_keys = sorted(_step_canonical_key_set(c_parsed))
            c_dx = sum(dx for (dx, _, _), _ in c_parsed)
            c_tag = "+".join(c_keys) or ("mouse" if c_dx else "idle")
            if c_dx and c_keys:
                c_tag = f"{c_tag}(dx={c_dx})"
            elif c_dx:
                c_tag = f"mouse(dx={c_dx})"
            marker = "*" if c_idx == idx else ""
            context_summary.append(f"{marker}s{rows[c_idx]['step']}:{c_tag}")

        keyframes.append({
            "id": f"{row['session']}_s{row['step']:06d}",
            "session": row["session"],
            "step": row["step"],
            "t_ms": row.get("t_ms"),
            "frame_path": row["frame_path"],
            "trigger": "+".join(triggers),
            "current_action": row["action_string"],
            "recent_actions": " | ".join(context_summary),
            "thought": "",
        })
    return keyframes


def _format_image_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def load_session(
    session_dir: Path,
    *,
    max_consecutive_idle: int = 5,
    pure_keyboard: bool | None = None,
) -> tuple[dict, list[dict], dict]:
    """Load, validate, and idle-trim one recorded session directory."""
    steps_path = session_dir / "steps.jsonl"
    if not steps_path.is_file():
        raise FileNotFoundError(f"Missing steps.jsonl in {session_dir}")

    meta = {}
    meta_path = session_dir / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    session_id = meta.get("session_id") or session_dir.name
    if pure_keyboard is None:
        pure_keyboard = not bool(meta.get("allow_mouse", False))

    raw_rows: list[dict] = []
    invalid_dropped = 0
    for line in steps_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        frame_rel = row.get("frame_rel")
        if not frame_rel:
            invalid_dropped += 1
            continue
        frame_abs = session_dir / frame_rel
        if not frame_abs.is_file():
            invalid_dropped += 1
            continue
        action_str = row.get("action_string", "")
        try:
            parsed = validate_action(action_str, pure_keyboard=pure_keyboard)
        except ValueError:
            invalid_dropped += 1
            continue
        enriched = dict(row)
        enriched["session"] = session_id
        enriched["frame_path"] = _format_image_path(frame_abs)
        enriched["_parsed"] = parsed
        raw_rows.append(enriched)

    kept_rows, idle_dropped = trim_idle_runs(raw_rows, max_consecutive_idle=max_consecutive_idle)
    summary = {
        "session": session_id,
        "raw_steps": len(raw_rows) + invalid_dropped,
        "kept_steps": len(kept_rows),
        "idle_dropped": idle_dropped,
        "invalid_dropped": invalid_dropped,
        "instruction": meta.get("instruction") or "推进战场目标，击败沿途敌兵与敌将，攻占敌方据点并达成胜利条件",
    }
    return summary, kept_rows, meta


def load_thoughts_map(thoughts_file: Path | None) -> tuple[dict[tuple[str, int], str], dict[str, str]]:
    """Load non-empty human/teacher thoughts keyed by (session, step) and frame_path."""
    by_step: dict[tuple[str, int], str] = {}
    by_frame: dict[str, str] = {}
    if thoughts_file is None:
        return by_step, by_frame
    for line in thoughts_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        text = str(item.get("thought") or "").strip()
        if not text:
            continue
        # Strip accidental wrappers if an annotator pasted tags directly.
        text = re.sub(r"^\s*<\|thought_start\|>", "", text)
        text = re.sub(r"<\|thought_end\|>\s*$", "", text).strip()
        if not text:
            continue
        if "<|thought_start|>" in text or "<|thought_end|>" in text:
            raise ValueError(f"Malformed nested thought marker in {item!r}")
        if item.get("session") is not None and item.get("step") is not None:
            by_step[(str(item["session"]), int(item["step"]))] = text
        if item.get("frame_path"):
            by_frame[str(item["frame_path"])] = text
    return by_step, by_frame


def format_assistant_reply(row: dict, thought: str | None) -> str:
    """Build assistant message content, validating closed thought + pure-keyboard action."""
    action_str = row["action_string"]
    if thought:
        reply = f"<|thought_start|>{thought}<|thought_end|>{action_str}"
        fmt = check_thought_format(reply)
        if not fmt or not fmt["accepted"]:
            raise ValueError(f"Invalid thought format for step {row.get('step')}: {fmt}")
        return reply
    return action_str


def build_window_records(
    rows: list[dict],
    *,
    session_id: str,
    system_prompt: str,
    mode: str,
    window_frames: int,
    stride: int,
    thoughts_by_step: dict[tuple[str, int], str] | None = None,
    thoughts_by_frame: dict[str, str] | None = None,
) -> tuple[list[dict], int]:
    """Slice a session into overlapping Qwen-VL / Lumine2 multi-turn SFT examples."""
    if not rows:
        return [], 0
    if window_frames < 1 or window_frames > 120:
        raise ValueError("window_frames must be between 1 and 120")
    if stride < 1:
        raise ValueError("stride must be >= 1")

    by_step = thoughts_by_step or {}
    by_frame = thoughts_by_frame or {}
    starts = list(range(0, len(rows), stride))
    if len(rows) > window_frames and (starts[-1] + window_frames) < len(rows):
        starts.append(len(rows) - window_frames)

    seen_ranges: set[tuple[int, int]] = set()
    records: list[dict] = []
    thought_injected = 0

    for start in starts:
        end = min(len(rows), start + window_frames)
        if (start, end) in seen_ranges:
            continue
        seen_ranges.add((start, end))
        chunk = rows[start:end]
        if not chunk:
            continue

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        images: list[str] = []
        chunk_thoughts = 0

        for row in chunk:
            frame_path = row["frame_path"]
            images.append(frame_path)
            thought = None
            if mode == "reasoning":
                thought = by_step.get((row["session"], int(row["step"]))) or by_frame.get(frame_path)
                if thought:
                    chunk_thoughts += 1
                    thought_injected += 1
            messages.append({
                "role": "user",
                "content": [{"type": "image", "image": frame_path}],
            })
            messages.append({
                "role": "assistant",
                "content": format_assistant_reply(row, thought),
            })

        records.append({
            "id": f"{session_id}_{mode}_{chunk[0]['step']:06d}_{chunk[-1]['step']:06d}",
            "session": session_id,
            "mode": mode,
            "num_frames": len(chunk),
            "thought_turns": chunk_thoughts,
            "messages": messages,
            "images": images,
        })
    return records, thought_injected


def compute_stats(
    rows: list[dict],
    *,
    session_summaries: list[dict],
    train_instant_count: int,
    val_instant_count: int,
    train_reasoning_count: int,
    val_reasoning_count: int,
    thought_turns_total: int,
    game: str = "dynasty_warriors_5_cn",
    input_mode: str = "pure_keyboard",
) -> dict:
    """Compute detailed key/mouse distribution, skill-bucket coverage, and collection warnings."""
    key_counts: Counter[str] = Counter()
    total_slices = 0
    buckets: Counter[str] = Counter()
    is_dw5 = game == "dynasty_warriors_5_cn"

    for row in rows:
        parsed = row["_parsed"]
        step_keys = _step_canonical_key_set(parsed)
        i_slices = sum(1 for _, ks in parsed if any(k.casefold() == "i" for k in ks))
        l_slices = sum(1 for _, ks in parsed if any(k.casefold() == "l" for k in ks))
        has_mouse_move = any(dx != 0 or dy != 0 or wh != 0 for (dx, dy, wh), _ in parsed)

        for _, ks in parsed:
            total_slices += 1
            key_counts.update(ks)

        if has_mouse_move:
            buckets["mouse_turn_steps"] += 1

        if is_dw5:
            if step_keys & _MOVE_KEYS:
                buckets["movement_WASD_steps"] += 1
            if step_keys & _CAMERA_KEYS:
                buckets["camera_FHTGR_steps"] += 1
            if "j" in step_keys:
                buckets["renbu_J_steps"] += 1
            if 1 <= i_slices <= 2:
                buckets["short_charge_I_steps"] += 1
            if i_slices >= 3:
                buckets["long_charge_I_steps"] += 1
            if l_slices >= 3:
                buckets["sustained_musou_L_steps"] += 1
            if "shift" in step_keys and not (step_keys & {"i", "j"}):
                buckets["guard_or_snap_Shift_steps"] += 1
            if "shift" in step_keys and (step_keys & {"i", "j"}):
                buckets["grapple_ShiftIJ_steps"] += 1
            if "o" in step_keys:
                buckets["evade_O_steps"] += 1
            if "m" in step_keys:
                buckets["jump_mount_M_steps"] += 1
            if "n" in step_keys:
                buckets["special_N_steps"] += 1
            if "/" in step_keys:
                buckets["horse_call_slash_steps"] += 1
            if step_keys & _MENU_KEYS:
                buckets["menu_nav_steps"] += 1
        else:
            if "f" in step_keys:
                buckets["board_vehicle_F_steps"] += 1
            if "enter" in step_keys:
                buckets["enter_key_steps"] += 1
            if "w" in step_keys:
                buckets["drive_or_run_W_steps"] += 1
            if step_keys & {"a", "d"}:
                buckets["steer_AD_steps"] += 1
            if "s" in step_keys:
                buckets["brake_reverse_S_steps"] += 1
            if "shift" in step_keys:
                buckets["sprint_Shift_steps"] += 1
            if "space" in step_keys:
                buckets["jump_handbrake_Space_steps"] += 1
            if step_keys & {"lmb", "rmb"}:
                buckets["combat_LBRB_steps"] += 1
            if step_keys & _MENU_KEYS:
                buckets["menu_nav_steps"] += 1

    total_steps = len(rows)
    total_raw = sum(s["raw_steps"] for s in session_summaries)
    idle_dropped = sum(s["idle_dropped"] for s in session_summaries)
    invalid_dropped = sum(s["invalid_dropped"] for s in session_summaries)

    warnings: list[str] = []
    if is_dw5:
        if total_steps < 3000:
            warnings.append(f"总有效步数仅 {total_steps} 步（约 {total_steps/OBS_FPS/60:.1f} 分钟），建议至少采集 18,000 步（60 分钟）以上。")
        recommended_mins = (
            ("camera_FHTGR_steps", "纯键盘视角调整 (F/H/T/G/R)", max(20, int(total_steps * 0.03))),
            ("long_charge_I_steps", "长按蓄力破防/破门 (I)", max(10, int(total_steps * 0.01))),
            ("sustained_musou_L_steps", "长按无双乱舞 (L)", max(10, int(total_steps * 0.01))),
            ("grapple_ShiftIJ_steps", "杀阵攻击 (Shift+J / Shift+I)", max(5, int(total_steps * 0.005))),
            ("evade_O_steps", "翻滚回避 (O)", max(10, int(total_steps * 0.01))),
        )
    else:
        if total_steps < 3000:
            warnings.append(f"总有效步数仅 {total_steps} 步（约 {total_steps/OBS_FPS/60:.1f} 分钟），建议采集 4,500–9,000 步（15–30 分钟）以稳定学会抢车与驾驶。")
        recommended_mins = (
            ("board_vehicle_F_steps", "上车/抢车/下车 (F)", max(10, int(total_steps * 0.015))),
            ("drive_or_run_W_steps", "前进/加速 (W)", max(30, int(total_steps * 0.25))),
            ("steer_AD_steps", "左右转向 (A/D)", max(20, int(total_steps * 0.10))),
            ("brake_reverse_S_steps", "刹车/倒车脱困 (S)", max(10, int(total_steps * 0.03))),
            ("mouse_turn_steps", "鼠标视角微调 (dx/dy)", max(20, int(total_steps * 0.10))),
        )

    for key, label, minimum in recommended_mins:
        if buckets[key] < minimum:
            warnings.append(f"{label} 偏少（当前 {buckets[key]} 步，建议 >= {minimum} 步）。")
    if thought_turns_total == 0:
        warnings.append("尚未注入任何 <thought> 标注：train_reasoning.jsonl 当前为纯动作占位，建议先导出关键帧填写思考。")

    total_key_hits = sum(key_counts.values())
    pct = {
        k: round(100.0 * v / max(1, total_key_hits), 2)
        for k, v in key_counts.most_common()
    }

    return {
        "game": game,
        "input_mode": input_mode,
        "sessions_count": len(session_summaries),
        "sessions": session_summaries,
        "total_raw_steps": total_raw,
        "kept_steps": total_steps,
        "duration_minutes": round(total_steps / OBS_FPS / 60.0, 2),
        "idle_dropped": idle_dropped,
        "invalid_dropped": invalid_dropped,
        "total_slices": total_slices,
        "train_instant_windows": train_instant_count,
        "val_instant_windows": val_instant_count,
        "train_reasoning_windows": train_reasoning_count,
        "val_reasoning_windows": val_reasoning_count,
        "thought_turns_injected": thought_turns_total,
        "key_slice_counts": dict(key_counts.most_common()),
        "key_slice_percentages": pct,
        "skill_buckets": dict(buckets),
        "warnings": warnings,
    }


def discover_session_dirs(raw_root: Path, raw_dirs: list[str] | None) -> list[Path]:
    """Return sorted list of session directories containing steps.jsonl."""
    if raw_dirs:
        dirs = [Path(d) for d in raw_dirs]
    else:
        if not raw_root.exists():
            raise FileNotFoundError(f"Raw root does not exist: {raw_root}")
        dirs = sorted(p for p in raw_root.iterdir() if p.is_dir() and (p / "steps.jsonl").is_file())
    if not dirs:
        raise FileNotFoundError(f"No session directories with steps.jsonl found in {raw_root}")
    return dirs


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_existing_image(img_raw: str, target_dir: Path) -> Path | None:
    p = Path(img_raw)
    if p.is_absolute():
        return p if p.is_file() else None
    for base in (target_dir, REPO_ROOT):
        cand = base / p
        if cand.is_file():
            return cand
    return None


def export_dataset_bundle(dataset_dir: Path, bundle_zip_path: Path) -> Path:
    """Package built JSONL splits, stats, and referenced frames into a portable zip for Colab."""
    src_dir = Path(dataset_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {src_dir}")

    jsonl_names = ("train_instant.jsonl", "val_instant.jsonl", "train_reasoning.jsonl", "val_reasoning.jsonl")
    present_jsonls = [src_dir / name for name in jsonl_names if (src_dir / name).is_file()]
    if not present_jsonls:
        raise FileNotFoundError(f"No SFT JSONL files found in {src_dir}")

    out_zip = Path(bundle_zip_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    added_images: dict[Path, str] = {}

    def _bundle_rel_for(img_raw: str, session_hint: str) -> tuple[Path, str]:
        resolved = _resolve_existing_image(img_raw, src_dir)
        if resolved is None:
            raise FileNotFoundError(f"Cannot pack missing image {img_raw!r}")
        resolved = resolved.resolve()
        if resolved not in added_images:
            safe_sess = re.sub(r"[^A-Za-z0-9._-]+", "_", session_hint or "session")
            added_images[resolved] = f"frames/{safe_sess}/{resolved.name}"
        return resolved, added_images[resolved]

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in present_jsonls:
            rewritten_lines: list[str] = []
            for raw_line in fpath.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                rec = json.loads(raw_line)
                sess = str(rec.get("session") or "session")
                new_images: list[str] = []
                for msg in rec.get("messages", []):
                    if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                        for block in msg["content"]:
                            if isinstance(block, dict) and block.get("type") == "image":
                                _, arc_rel = _bundle_rel_for(str(block.get("image") or ""), sess)
                                block["image"] = arc_rel
                                new_images.append(arc_rel)
                if "images" in rec:
                    rec["images"] = new_images
                rewritten_lines.append(json.dumps(rec, ensure_ascii=False))
            zf.writestr(fpath.name, ("\n".join(rewritten_lines) + ("\n" if rewritten_lines else "")).encode("utf-8"))

        stats_path = src_dir / "dataset_stats.json"
        if stats_path.is_file():
            zf.write(stats_path, "dataset_stats.json")

        for resolved_img, arc_rel in sorted(added_images.items(), key=lambda kv: kv[1]):
            zf.write(resolved_img, arc_rel)

    print(
        f"[build_sft_dataset] Packed {len(present_jsonls)} JSONL files + "
        f"{len(added_images)} frames -> {out_zip} ({out_zip.stat().st_size / (1024*1024):.2f} MB)"
    )
    return out_zip


def run_build(args: argparse.Namespace) -> dict:
    """Execute keyframe export and/or full SFT dataset generation."""
    session_dirs = discover_session_dirs(Path(args.raw_root), args.raw_dirs)
    raw_metas = []
    for sdir in session_dirs:
        mpath = sdir / "meta.json"
        if mpath.is_file():
            raw_metas.append(json.loads(mpath.read_text(encoding="utf-8")))

    input_mode = resolve_input_mode(
        input_mode=getattr(args, "input_mode", "auto"),
        game=args.game,
        allow_mouse_flag=bool(getattr(args, "allow_mouse", False)),
        metas=raw_metas,
    )
    pure_keyboard = (input_mode == "pure_keyboard")

    loaded: list[tuple[dict, list[dict]]] = []
    all_rows: list[dict] = []

    for sdir in session_dirs:
        summary, rows, _ = load_session(
            sdir,
            max_consecutive_idle=args.max_consecutive_idle,
            pure_keyboard=pure_keyboard,
        )
        if not rows:
            continue
        loaded.append((summary, rows))
        all_rows.extend(rows)

    if not all_rows:
        raise RuntimeError("No valid recorded steps found across selected sessions")

    if args.export_keyframes:
        keyframes = detect_keyframes(
            all_rows, min_keyframe_gap=args.min_keyframe_gap, game=args.game
        )
        kf_path = Path(args.export_keyframes)
        _write_jsonl(kf_path, keyframes)
        print(f"[build_sft_dataset] Exported {len(keyframes)} keyframes -> {kf_path}")

    thoughts_by_step, thoughts_by_frame = load_thoughts_map(
        Path(args.thoughts_file) if args.thoughts_file else None
    )

    # Split cleanly without leaking adjacent frames across train and val.
    train_chunks: list[tuple[dict, list[dict]]] = []
    val_chunks: list[tuple[dict, list[dict]]] = []
    if len(loaded) >= 2 and args.val_ratio > 0:
        n_val = max(1, min(len(loaded) - 1, round(len(loaded) * args.val_ratio)))
        train_chunks = loaded[:-n_val]
        val_chunks = loaded[-n_val:]
    elif len(loaded) == 1 and args.val_ratio > 0 and len(loaded[0][1]) >= 10:
        summary, rows = loaded[0]
        split_at = max(1, min(len(rows) - 1, int(len(rows) * (1.0 - args.val_ratio))))
        train_chunks = [(summary, rows[:split_at])]
        val_chunks = [(summary, rows[split_at:])]
    else:
        train_chunks = loaded

    train_inst: list[dict] = []
    val_inst: list[dict] = []
    train_reas: list[dict] = []
    val_reas: list[dict] = []
    thought_turns_total = 0

    for target_list_inst, target_list_reas, chunks in (
        (train_inst, train_reas, train_chunks),
        (val_inst, val_reas, val_chunks),
    ):
        for summary, rows in chunks:
            inst_prompt = assemble_system_prompt(
                game=args.game,
                mode="instant",
                instruction=args.instruction or summary["instruction"],
                history_rounds=args.history_rounds,
            )
            reas_prompt = assemble_system_prompt(
                game=args.game,
                mode="reasoning",
                instruction=args.instruction or summary["instruction"],
                history_rounds=args.history_rounds,
            )
            inst_recs, _ = build_window_records(
                rows,
                session_id=summary["session"],
                system_prompt=inst_prompt,
                mode="instant",
                window_frames=args.window_frames,
                stride=args.stride,
            )
            reas_recs, n_thoughts = build_window_records(
                rows,
                session_id=summary["session"],
                system_prompt=reas_prompt,
                mode="reasoning",
                window_frames=args.window_frames,
                stride=args.stride,
                thoughts_by_step=thoughts_by_step,
                thoughts_by_frame=thoughts_by_frame,
            )
            target_list_inst.extend(inst_recs)
            target_list_reas.extend(reas_recs)
            thought_turns_total += n_thoughts

    out_dir = Path(args.out_dir)
    _write_jsonl(out_dir / "train_instant.jsonl", train_inst)
    _write_jsonl(out_dir / "val_instant.jsonl", val_inst)
    _write_jsonl(out_dir / "train_reasoning.jsonl", train_reas)
    _write_jsonl(out_dir / "val_reasoning.jsonl", val_reas)

    stats = compute_stats(
        all_rows,
        session_summaries=[s for s, _ in loaded],
        train_instant_count=len(train_inst),
        val_instant_count=len(val_inst),
        train_reasoning_count=len(train_reas),
        val_reasoning_count=len(val_reas),
        thought_turns_total=thought_turns_total,
        game=args.game,
        input_mode=input_mode,
    )
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[build_sft_dataset] Built dataset in {out_dir} (game={args.game}, mode={input_mode}): "
        f"kept_steps={stats['kept_steps']} ({stats['duration_minutes']} min), "
        f"instant={len(train_inst)}/{len(val_inst)}, "
        f"reasoning={len(train_reas)}/{len(val_reas)}, thoughts={thought_turns_total}"
    )
    for w in stats["warnings"]:
        print(f"  [WARN] {w}")

    if getattr(args, "export_bundle", None):
        export_dataset_bundle(out_dir, Path(args.export_bundle))
    return stats


def verify_dataset_dir(dataset_dir: Path, *, pure_keyboard: bool = True) -> dict:
    """Validate built SFT JSONL files, image existence, action syntax, and thought tags."""
    target_dir = Path(dataset_dir)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {target_dir}")

    files = [
        target_dir / name
        for name in ("train_instant.jsonl", "val_instant.jsonl", "train_reasoning.jsonl", "val_reasoning.jsonl")
        if (target_dir / name).is_file()
    ]
    if not files:
        raise FileNotFoundError(f"No SFT JSONL files found in {target_dir}")

    errors: list[str] = []
    windows = 0
    turns = 0
    thought_turns = 0

    for fpath in files:
        for line_no, raw_line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw_line.strip():
                continue
            windows += 1
            loc = f"{fpath.name}:{line_no}"
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                errors.append(f"{loc}: invalid JSON ({exc})")
                continue

            messages = rec.get("messages")
            if not isinstance(messages, list) or len(messages) < 3:
                errors.append(f"{loc}: messages must contain system + >=1 user/assistant pair")
                continue
            if messages[0].get("role") != "system" or not isinstance(messages[0].get("content"), str):
                errors.append(f"{loc}: messages[0] must be a string system message")
                continue

            pairs = messages[1:]
            if len(pairs) % 2 != 0:
                errors.append(f"{loc}: user/assistant messages must appear in pairs")
                continue

            for idx in range(0, len(pairs), 2):
                user_msg, asst_msg = pairs[idx], pairs[idx + 1]
                if user_msg.get("role") != "user" or asst_msg.get("role") != "assistant":
                    errors.append(f"{loc} turn {idx // 2}: expected user then assistant")
                    continue
                content_blocks = user_msg.get("content")
                if not isinstance(content_blocks, list):
                    errors.append(f"{loc} turn {idx // 2}: user content must be a list of blocks")
                    continue
                for block in content_blocks:
                    if isinstance(block, dict) and block.get("type") == "image":
                        img_raw = block.get("image") or ""
                        if _resolve_existing_image(str(img_raw), target_dir) is None:
                            errors.append(f"{loc} turn {idx // 2}: missing image file {img_raw!r}")

                reply = asst_msg.get("content", "")
                turns += 1
                fmt = check_thought_format(reply)
                if fmt is not None:
                    if not fmt["accepted"]:
                        errors.append(f"{loc} turn {idx // 2}: malformed thought ({fmt})")
                    else:
                        thought_turns += 1

                try:
                    if pure_keyboard:
                        _, remainder_parsed = parse_output(reply)
                        for (dx, dy, wheel), keys in remainder_parsed:
                            if dx != 0 or dy != 0 or wheel != 0:
                                raise ValueError(f"Non-zero mouse motion {(dx, dy, wheel)}")
                            for k in keys:
                                if k.casefold() in _MOUSE_BUTTONS:
                                    raise ValueError(f"Disallowed mouse button {k!r}")
                    else:
                        parse_output(reply)
                except ValueError as exc:
                    errors.append(f"{loc} turn {idx // 2}: invalid action ({exc})")

    return {
        "ok": len(errors) == 0,
        "dataset_dir": str(target_dir),
        "files_checked": [f.name for f in files],
        "windows": windows,
        "turns": turns,
        "thought_turns": thought_turns,
        "errors": errors,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Lumine2 Instant + Adaptive Thinking SFT JSONL datasets from DW5 recordings."
    )
    parser.add_argument("--raw-root", default=str(REPO_ROOT / "finetune" / "raw"), help="Root folder containing sessions")
    parser.add_argument("--raw-dirs", nargs="*", default=None, help="Explicit list of session folders")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "finetune" / "dataset"), help="Output directory")
    parser.add_argument("--game", default="dynasty_warriors_5_cn", help="Game prompt name under client/prompts/games")
    parser.add_argument("--instruction", default=None, help="Override instruction in system prompt")
    parser.add_argument("--history-rounds", type=int, default=15, help="Server reasoning_history_rounds (default: 15)")
    parser.add_argument("--window-frames", type=int, default=60, help="Frames per SFT sample (default: 60, max: 120)")
    parser.add_argument("--stride", type=int, default=30, help="Sliding window stride in frames (default: 30)")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio (default: 0.1)")
    parser.add_argument("--max-consecutive-idle", type=int, default=5, help="Max consecutive idle steps kept (default: 5)")
    parser.add_argument("--min-keyframe-gap", type=int, default=15, help="Min steps between auto keyframes (default: 15)")
    parser.add_argument("--export-keyframes", default=None, help="Optional JSONL path to export keyframes for thought labeling")
    parser.add_argument("--thoughts-file", default=None, help="Optional JSONL with filled thoughts to inject into reasoning SFT")
    parser.add_argument("--verify-dataset", default=None, help="Validate an existing built dataset folder and exit")
    parser.add_argument("--allow-mouse", action="store_true", help="With --verify-dataset or build, allow non-zero mouse fields")
    parser.add_argument(
        "--input-mode",
        choices=("auto", "pure_keyboard", "keyboard_mouse"),
        default="auto",
        help="Action validation mode (default: auto from meta.json / config.json)",
    )
    parser.add_argument("--export-bundle", default=None, help="Optional zip path bundling JSONL + frames for Colab")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.verify_dataset:
        stats_file = Path(args.verify_dataset) / "dataset_stats.json"
        inferred_mouse = False
        if stats_file.is_file():
            inferred_mouse = json.loads(stats_file.read_text(encoding="utf-8")).get("input_mode") == "keyboard_mouse"
        pure_kb = not (args.allow_mouse or (args.input_mode == "keyboard_mouse") or (args.input_mode == "auto" and inferred_mouse))
        report = verify_dataset_dir(Path(args.verify_dataset), pure_keyboard=pure_kb)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1
    run_build(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
