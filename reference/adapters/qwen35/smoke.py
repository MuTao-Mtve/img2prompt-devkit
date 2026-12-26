"""Manual smoke test for the self-contained qwen35 adapter (Qwen3.5-2B).

The model lives inside the adapter directory (``adapters/qwen35/Qwen3.5-2B``) and
is discovered through the same adapter registry / llm routing used by the app.
Use the model environment (the lightweight .venv has no torch):

    .\\.venv-qwen\\Scripts\\python.exe adapters\\qwen35\\smoke.py
    .\\.venv-qwen\\Scripts\\python.exe adapters\\qwen35\\smoke.py --inspect-only
    .\\.venv-qwen\\Scripts\\python.exe adapters\\qwen35\\smoke.py --verify --max-tokens 32

Pass --verify to enable the full SHA-256 manifest check before loading.
Adapter state goes to a throwaway temp directory (or ``--state-dir``), so the
user's config/state is not touched. Loading the 2B model may allocate several GB of VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="qwen35")
    parser.add_argument("--image", default=str(ROOT / "测试图" / "ComfyUI_00084_.png"))
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--max-edge", type=int, default=1024)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--state-dir", default=None,
                        help="可选：复用指定状态目录；默认临时目录")
    parser.add_argument("--keep-state", action="store_true")
    args = parser.parse_args()

    temporary_state = False
    if args.state_dir:
        state_root = Path(args.state_dir).expanduser().resolve()
        state_root.mkdir(parents=True, exist_ok=True)
    else:
        state_root = Path(tempfile.mkdtemp(prefix="i2p-qwen35-smoke-"))
        temporary_state = True
    os.environ["I2P_ADAPTER_STATE_DIR"] = str(state_root)
    os.environ.setdefault("I2P_ADAPTER_DIR", str(ROOT / "adapters"))
    if args.verify:
        os.environ["I2P_VERIFY_MODEL"] = "1"

    from app import adapters, analyze, llm

    started = time.time()
    result = 1
    try:
        adapters.reset()
        scanned = adapters.scan()
        print("[scan] adapters:", [(a.get("id"), a.get("error"), a.get("models_count"))
                                   for a in scanned.get("adapters", [])])
        entries = [m for m in scanned.get("models", []) if m.get("adapter") == args.adapter]
        print("[scan] adapter models:", [{k: m.get(k) for k in
                                          ("model", "base_url", "workspace_default", "description")}
                                         for m in entries])
        if not entries:
            print("qwen35 adapter did not list Qwen3.5-2B; is "
                  "adapters/qwen35/Qwen3.5-2B/ complete?")
            return 1
        entry = entries[0]
        base, model_id = entry["base_url"], entry["model"]
        print("[capabilities]", json.dumps(adapters.capabilities(base, model_id),
                                           ensure_ascii=False))
        if args.inspect_only:
            print("[inspect-only] ok; scan/capabilities work without loading torch")
            result = 0
            return 0

        image_path = Path(args.image)
        raw = image_path.read_bytes()
        data_url, (width, height), _small = analyze.prepare_image(raw, args.max_edge)
        print(f"[image] {image_path.name}: {width}x{height}, data-url chars={len(data_url)}")
        print("[load] loading through adapter registry (this can take a while)…")
        load_started = time.time()
        loaded = adapters.load(base, model_id)
        print(f"[load] {time.time() - load_started:.1f}s -> "
              f"{json.dumps({k: str(v)[:80] for k, v in (loaded or {}).items()}, ensure_ascii=False)}")
        text = llm.chat_vision(
            base_url=base,
            api_key="",
            model=model_id,
            system=analyze.SYSTEM_PROMPT,
            user_text="请分析这张图片，按要求的 JSON 格式输出。",
            image_data_url=data_url,
            timeout=args.timeout,
            provider="local",
            options={"temperature": 0.2, "max_tokens": args.max_tokens},
        )
        print(f"[chat] {len(text)} chars in {time.time() - started:.1f}s total")
        print(text[:700])
        if not text.strip():
            print("empty response")
            return 1
        print("[ok] qwen35 adapter load + chat succeeded")
        result = 0
    except Exception as exc:
        print("[error]", type(exc).__name__, str(exc))
    finally:
        try:
            adapters.unload_all()
        except Exception:
            pass
        if temporary_state and not args.keep_state:
            shutil.rmtree(state_root, ignore_errors=True)
        # 避免把模型加载状态留给后续工具；仅清理进程内管理器缓存。
        try:
            adapters.reset()
        except Exception:
            pass
    return result


if __name__ == "__main__":
    raise SystemExit(main())
