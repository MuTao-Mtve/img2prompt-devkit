# -*- coding: utf-8 -*-
"""hf_vision 真机手动 smoke：登记真实模型目录 -> 加载 -> 单张图片 chat -> 卸载。

这是可选的开发者验证脚本，**不进入 unittest 默认流程**，且必须显式设置
``I2P_HF_SMOKE=1`` 才会真正运行；请用安装了 torch/transformers 的模型运行环境
（.venv-qwen）执行。状态写到临时目录，不会污染应用的真实模型登记。

示例（在仓库根目录）::

    $env:I2P_HF_SMOKE = "1"
    .\\.venv-qwen\\Scripts\\python.exe adapters\\hf_vision\\smoke.py `
        --model "adapters\\qwen35\\Qwen3.5-2B" --image "测试图\\ComfyUI_00084_.png" `
        --max-tokens 64 --temperature 0 --timeout 180

可选 ``--device cpu|cuda`` / ``--dtype float32|float16|bfloat16`` 会转成对应环境变量。
"""

import argparse
import base64
import importlib.util
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
ADAPTER_PATH = Path(__file__).resolve().with_name("adapter.py")

SYSTEM_PROMPT = "你是一个图片反推提示词助手。请用中文简洁、准确地描述图片内容。"
USER_PROMPT = "请用两三句话描述这张图片的主要内容、风格与氛围。"


def _load_adapter_class():
    spec = importlib.util.spec_from_file_location("hf_vision_smoke_adapter", ADAPTER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Adapter


def _image_data_url(path):
    data = path.read_bytes()
    if not data:
        raise SystemExit("图片文件为空：%s" % path)
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def main(argv=None):
    if os.environ.get("I2P_HF_SMOKE") != "1":
        print("这是手动 smoke 脚本，默认不运行。请显式设置 I2P_HF_SMOKE=1，并用 .venv-qwen 的 python 执行。")
        print(r"示例: $env:I2P_HF_SMOKE='1'; .\.venv-qwen\Scripts\python.exe adapters\hf_vision\smoke.py --model adapters\qwen35\Qwen3.5-2B --image 测试图\ComfyUI_00084_.png")
        return 2

    parser = argparse.ArgumentParser(description="hf_vision 真机手动 smoke（需要 .venv-qwen）")
    parser.add_argument("--model", default=str(ROOT / "adapters" / "qwen35" / "Qwen3.5-2B"), help="本地 Hugging Face 视觉模型目录")
    parser.add_argument("--image", default=str(ROOT / "测试图" / "ComfyUI_00084_.png"), help="测试图片路径")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default=None)
    parser.add_argument("--state-dir", default=None, help="可选：复用指定状态目录；默认临时目录")
    args = parser.parse_args(argv)

    if args.device:
        os.environ["I2P_ADAPTER_DEVICE"] = args.device
    if args.dtype:
        os.environ["I2P_ADAPTER_DTYPE"] = args.dtype

    model_dir = Path(args.model).expanduser().resolve()
    image_path = Path(args.image).expanduser().resolve()
    if not model_dir.is_dir():
        raise SystemExit("模型目录不存在：%s" % model_dir)
    if not image_path.is_file():
        raise SystemExit("测试图片不存在：%s" % image_path)
    if importlib.util.find_spec("torch") is None:
        raise SystemExit("当前 Python 没有 torch；请使用 .venv-qwen 的 python 运行本脚本。")

    adapter_cls = _load_adapter_class()
    temporary = None
    if args.state_dir:
        state_dir = Path(args.state_dir).expanduser().resolve()
        state_dir.mkdir(parents=True, exist_ok=True)
    else:
        temporary = tempfile.TemporaryDirectory(prefix="i2p-hf-smoke-")
        state_dir = Path(temporary.name)

    try:
        context = SimpleNamespace(
            id="hf_vision", state_dir=state_dir, workspace_dir=ROOT, python=sys.executable
        )
        adapter = adapter_cls(context)
        started = time.time()
        record = adapter.register_model(str(model_dir))
        print("[1/4] 登记成功 id=%s name=%s architecture=%s size_mb=%s (%.2fs)" % (
            record["id"], record["name"], record["architecture"], record["size_mb"], time.time() - started
        ))

        started = time.time()
        loaded = adapter.load_model(record["id"])
        print("[2/4] 加载成功 device=%s dtype=%s transformers=%s (%.1fs)" % (
            loaded["device"], loaded["dtype"], loaded.get("transformers_version", "?"), time.time() - started
        ))

        image_url = _image_data_url(image_path)
        started = time.time()
        reply = adapter.chat(
            record["id"],
            {
                "system": SYSTEM_PROMPT,
                "user_text": USER_PROMPT,
                "image_data_url": image_url,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "timeout": args.timeout,
            },
        )
        elapsed = time.time() - started
        print("[3/4] 推理成功（%.1fs，%d 字符）:" % (elapsed, len(reply)))
        print("------ 模型回复开始 ------")
        print(reply)
        print("------ 模型回复结束 ------")
        if not isinstance(reply, str) or not reply.strip():
            raise SystemExit("smoke 失败：chat 没有返回非空文本。")

        adapter.unload()
        print("[4/4] 卸载成功；smoke 通过。")
        return 0
    finally:
        if temporary is not None:
            temporary.cleanup()


if __name__ == "__main__":
    sys.exit(main())
