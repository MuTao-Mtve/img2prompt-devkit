#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""Create or verify the SHA-256 manifest of the adapter-bundled Qwen3.5-2B model.

The model directory and its manifest live next to this script inside the qwen35
adapter (``adapters/qwen35/Qwen3.5-2B`` and ``Qwen3.5-2B.sha256.json``).

Usage (run from the project root with the model runtime):

    .\.venv-qwen\Scripts\python.exe adapters\qwen35\verify_model_hashes.py --write
    .\.venv-qwen\Scripts\python.exe adapters\qwen35\verify_model_hashes.py
    .\.venv-qwen\Scripts\python.exe adapters\qwen35\verify_model_hashes.py --json

The manifest lives next to the model directory inside the adapter so the whole
adapter folder is self-contained and can be moved as a unit. Exit code is 0
when all files match, 1 otherwise.
"""

import argparse
import hashlib
import json
import os
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER_DIR = Path(__file__).resolve().parent
MODEL_DIR = ADAPTER_DIR / "Qwen3.5-2B"
MANIFEST = ADAPTER_DIR / "Qwen3.5-2B.sha256.json"
ALGORITHM = "sha256"
CHUNK = 1024 * 1024


def _is_reparse(path):
    if os.path.islink(path):
        return True
    attrs = getattr(os.stat(path, follow_symlinks=False), "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def _digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _files():
    if not MODEL_DIR.is_dir():
        raise SystemExit("model directory not found: %s" % MODEL_DIR)
    found = []
    for path in sorted(MODEL_DIR.rglob("*")):
        if not path.is_file():
            continue
        if _is_reparse(path):
            raise SystemExit("refusing to hash reparse point: %s" % path)
        found.append(path)
    if not found:
        raise SystemExit("model directory is empty: %s" % MODEL_DIR)
    return found


def build_manifest(verbose=True):
    files = {}
    for path in _files():
        relative = path.relative_to(MODEL_DIR).as_posix()
        size = path.stat().st_size
        if verbose:
            print("hashing %s (%d bytes)" % (relative, size), file=sys.stderr, flush=True)
        files[relative] = {"size": size, ALGORITHM: _digest(path)}
    data = {
        "algorithm": ALGORITHM,
        "model_dir": MODEL_DIR.name,
        "files": files,
    }
    MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return data


def verify(verbose=True):
    if not MANIFEST.is_file():
        return False, ["缺少模型哈希清单：%s" % MANIFEST]
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected = data["files"]
    except Exception as exc:
        return False, ["模型哈希清单无法读取：%s" % exc]
    problems = []
    actual_files = {}
    for path in _files():
        actual_files[path.relative_to(MODEL_DIR).as_posix()] = path
    for relative in sorted(set(expected) | set(actual_files)):
        item = expected.get(relative)
        path = actual_files.get(relative)
        if item is None:
            problems.append("清单里没有这个文件：%s" % relative)
            continue
        if path is None:
            problems.append("缺少文件：%s" % relative)
            continue
        size = path.stat().st_size
        if size != item.get("size"):
            problems.append("大小不一致：%s（应为 %s，实际 %s）" % (relative, item.get("size"), size))
            continue
        if verbose:
            print("verifying %s" % relative, file=sys.stderr, flush=True)
        digest = _digest(path)
        if digest != item.get(ALGORITHM):
            problems.append("SHA-256 不一致：%s" % relative)
    return not problems, problems


def main():
    parser = argparse.ArgumentParser(description="生成或校验 Qwen3.5-2B 的 SHA-256 清单")
    parser.add_argument("--write", action="store_true", help="重新生成 Qwen3.5-2B.sha256.json")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    args = parser.parse_args()
    if args.write:
        data = build_manifest()
        if args.json:
            print(json.dumps({"ok": True, "manifest": str(MANIFEST),
                              "files": len(data["files"])}, ensure_ascii=False))
        else:
            print("已写入 %s（%d 个文件）" % (MANIFEST, len(data["files"])))
        return 0
    ok, problems = verify()
    if args.json:
        print(json.dumps({"ok": ok, "problems": problems}, ensure_ascii=False, indent=2))
    elif ok:
        print("模型哈希校验通过：%s" % MANIFEST)
    else:
        print("模型哈希校验失败，共 %d 项：" % len(problems))
        for problem in problems:
            print("  - " + problem)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
