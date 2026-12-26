# -*- coding: utf-8 -*-
"""qwen35 外挂适配器：把适配器目录内的 Qwen3.5-2B 模型按协议交给核心调用。

从原 ``app/bundled_qwen.py`` 抽离并完全自包含：模型目录固定为
``context.adapter_dir / "Qwen3.5-2B"``（缺省回退到本文件所在目录），哈希清单
``Qwen3.5-2B.sha256.json`` 与模型目录同级；不读取 ``context.workspace_dir``
定位模型。加载、设备/dtype 选择、推理、120 秒上限、4096 输出上限、thinking
禁用、``I2P_VERIFY_MODEL`` 可选哈希校验、空输出/``<think>`` 清理等行为保持原样。

重依赖（torch / transformers / PIL）全部在方法内部惰性 import；模块导入、
``Adapter(context)``、``list_models()`` 与 ``unload()`` 不会加载 torch。
"""

import base64
import binascii
import gc
import io
import json
import math
import os
import re
import sys
import threading
from pathlib import Path

ADAPTER_ID = "qwen35"
VERSION = "0.1.0"
MODEL = "Qwen3.5-2B"
MODEL_DIR_NAME = "Qwen3.5-2B"
MANIFEST_NAME = "Qwen3.5-2B.sha256.json"
MODEL_NAME = "Qwen3.5-2B"
MODEL_DESCRIPTION = "Qwen3.5-2B 外挂适配器模型 · 本机运行"
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"

# 本地 2B 模型的硬性预算：单次输出最多 4096 token、最多 120 秒。
# 这是防止旧配置/异常参数把一次反推拖到数分钟的兜底（manifest 的
# capabilities.max_tokens_max 也声明为 4096，由核心 generation 先校验）。
MAX_OUTPUT_TOKENS = 4096
LOCAL_MAX_TIME_SECONDS = 120
DEFAULT_MAX_TOKENS = 1200
DEFAULT_TEMPERATURE = 0.4


def _brief(value, limit=300):
    """把异常压成一行短文本，避免超长/带堆栈的内容直接外泄。"""
    try:
        text = str(value).strip()
    except Exception:
        text = ""
    if not text:
        text = value.__class__.__name__
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit] + "…"
    return text


def _finite_number(value):
    """把 int/float（排除 bool）转成有限 float；其它/溢出返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _available(model_dir):
    """检查配置、处理器、分词器及索引中每个权重分片的实际长度。

    只看元数据/文件头，不 import 推理依赖，也不读取完整权重。
    """
    model_dir = Path(model_dir)
    try:
        for name in ("chat_template.jinja", "preprocessor_config.json",
                     "video_preprocessor_config.json", "tokenizer_config.json",
                     "tokenizer.json"):
            if not (model_dir / name).is_file() or not (model_dir / name).stat().st_size:
                return False
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if config["model_type"] != "qwen3_5" or "vision_config" not in config:
            return False
        index = json.loads((model_dir / "model.safetensors.index.json").read_text(
            encoding="utf-8"))
        total = 0
        for name in set(index["weight_map"].values()):
            if Path(name).name != name or not name.endswith(".safetensors"):
                return False
            shard = model_dir / name
            with shard.open("rb") as handle:
                header_size = int.from_bytes(handle.read(8), "little")
                if header_size < 2 or handle.read(1) != b"{":
                    return False
            payload_size = shard.stat().st_size - 8 - header_size
            if payload_size <= 0:
                return False
            total += payload_size
        return total > 0 and total == index["metadata"]["total_size"]
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return False


def _verify_integrity(model_dir, manifest_path):
    """惰性调用通用的 app.model_integrity.verify_directory，返回 (ok, problems)。"""
    try:
        from app import model_integrity
    except Exception:
        # 极端情况下（sys.path 里没有仓库根）把仓库根加到 sys.path 再试一次。
        # 适配器在 adapters/qwen35/ 下，模型目录的祖先是仓库根，本文件向上两级也是。
        for root in (Path(__file__).resolve().parents[2],
                     Path(model_dir).resolve().parents[2]):
            root_text = str(root)
            if root_text not in sys.path:
                sys.path.insert(0, root_text)
        from app import model_integrity
    return model_integrity.verify_directory(model_dir, manifest_path)


def _check_model_id(model_id):
    """本适配器只提供一个固定模型；未知/空 id 给中文错误。"""
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id 必须是非空字符串。")
    if model_id.strip() != MODEL:
        raise ValueError("未知模型：%s。此适配器只提供 %s。" % (model_id, MODEL))
    return MODEL


def _validate_chat_request(request):
    """校验 chat 的 request；返回归一化后的字段，失败抛中文 ValueError。"""
    if not isinstance(request, dict):
        raise ValueError("请求格式错误：chat 的 request 必须是字典。")
    system = request.get("system", "")
    if system is None:
        system = ""
    if not isinstance(system, str):
        raise ValueError("请求格式错误：system 必须是字符串。")
    user_text = request.get("user_text")
    if not isinstance(user_text, str):
        raise ValueError("请求格式错误：缺少 user_text（必须是字符串）。")
    image_data_url = request.get("image_data_url")
    if not isinstance(image_data_url, str) or not image_data_url.strip():
        raise ValueError(
            "请求格式错误：缺少图片数据 image_data_url（data:image/...;base64,...）。")

    max_tokens = request.get("max_tokens", DEFAULT_MAX_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("请求格式错误：max_tokens 必须是正整数。")
    # 旧内置 Qwen 的行为：无论调用方给多大，单次最多生成 4096 token。
    max_tokens = min(max_tokens, MAX_OUTPUT_TOKENS)

    temperature = request.get("temperature", DEFAULT_TEMPERATURE)
    temperature_number = _finite_number(temperature)
    if temperature_number is None or not 0.0 <= temperature_number <= 2.0:
        raise ValueError("请求格式错误：temperature 必须是 0–2 之间的数值。")
    temperature = temperature_number

    timeout = request.get("timeout", LOCAL_MAX_TIME_SECONDS)
    if timeout is None:
        timeout = LOCAL_MAX_TIME_SECONDS
    timeout_number = _finite_number(timeout)
    if timeout_number is None or timeout_number <= 0:
        raise ValueError("请求格式错误：timeout 必须是正数（秒）。")
    # 即使调用方把全局 timeout 设得很大，本地生成也最多 120 秒。
    timeout_seconds = max(1, min(int(timeout_number), LOCAL_MAX_TIME_SECONDS))
    return system, user_text, image_data_url, max_tokens, temperature, timeout_seconds


def _decode_image(data_url):
    """把 data:image/...;base64,... 解码成 RGB PIL 图片（PIL 惰性 import）。"""
    from PIL import Image

    if not isinstance(data_url, str):
        raise ValueError("本地 Qwen 需要 base64 图片数据。")
    header, separator, encoded = data_url.partition(",")
    if not separator or not re.fullmatch(r"data:image/[\w.+-]+;base64", header, re.I):
        raise ValueError("本地 Qwen 需要 base64 图片数据。")
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
            return image.convert("RGB")
    except (ValueError, binascii.Error, OSError) as exc:
        raise ValueError("无法解码传给本地 Qwen 的图片。") from exc


def _clean_reply(text, thinking=False):
    """清理思考标签并拒绝空输出；返回最终纯文本。"""
    if thinking:
        # 模板已经写入开标签。模型未写出闭标签时，说明 token 预算用在了思考上。
        _, closed, text = (text or "").partition("</think>")
        if not closed:
            raise RuntimeError("模型未在输出上限内完成思考。请提高最大输出 token 数，或关闭思考。")
    text = re.sub(r"<think>.*?(?:</think>|$)", "", text or "", flags=re.S).strip()
    if not text:
        raise RuntimeError("本地 Qwen 返回了空内容，请提高最大输出 token 数。")
    return text


def _resolve_device_dtype(torch):
    """沿用原内置 Qwen 的选择：无 CUDA 用 CPU+float32；CUDA 优先 bfloat16。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return device, dtype


class Adapter:
    """Qwen3.5-2B 外挂适配器（protocol 1）。

    方法：list_models / load_model / chat / unload。模型目录固定为
    ``context.adapter_dir / "Qwen3.5-2B"``，哈希清单同目录；``context.workspace_dir``
    仅作为上下文属性保留，不参与模型定位。不接收登记目录（manifest 不设 accepts）。
    """

    def __init__(self, context):
        self.context = context
        self.id = str(getattr(context, "id", ADAPTER_ID) or ADAPTER_ID)
        adapter_dir = getattr(context, "adapter_dir", None)
        if adapter_dir is None:
            adapter_dir = Path(__file__).resolve().parent
        self.adapter_dir = Path(adapter_dir)
        self.model_dir = self.adapter_dir / MODEL_DIR_NAME
        self.manifest_path = self.adapter_dir / MANIFEST_NAME
        # 旧 context 仍带 workspace_dir：保留属性供调用方查看，但模型/清单一律不从这里解析。
        workspace = getattr(context, "workspace_dir", None)
        self.workspace_dir = (Path(workspace) if workspace is not None
                              else Path(__file__).resolve().parents[2])
        state_dir = getattr(context, "state_dir", None)
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.python = getattr(context, "python", None)
        self._lock = threading.RLock()
        self._loaded = None

    # ---- 协议：列表 --------------------------------------------------------
    def list_models(self):
        """只在模型目录基本可用时返回固定的 Qwen3.5-2B 描述；不加载 torch。"""
        try:
            usable = _available(self.model_dir)
        except Exception:
            usable = False
        if not usable:
            return []
        return [{
            "id": MODEL,
            "name": MODEL_NAME,
            "description": MODEL_DESCRIPTION,
            "architecture": ARCHITECTURE,
            "workspace_default": True,
        }]

    # ---- 加载 / 卸载 -------------------------------------------------------
    def _verify(self):
        return _verify_integrity(self.model_dir, self.manifest_path)

    def _load(self):
        """真正导入重依赖并把模型放到设备上；失败抛中文 RuntimeError。

        单独成方法便于测试 monkeypatch；正常情况下由 _ensure_loaded_locked 调用。
        返回 {"torch", "processor", "model", "device", "dtype"}。
        """
        # local_files_only covers the checkpoint; optional Transformers kernels also consult the Hub.
        # Configure offline resolution before huggingface_hub first reads its environment.
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            import torch
            from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "无法加载本地 Qwen 推理依赖，请使用项目的模型运行环境。(%s)" % _brief(exc)
            ) from exc

        device, dtype = _resolve_device_dtype(torch)
        try:
            processor = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_dir, dtype=dtype, local_files_only=True,
            ).to(device).eval()
        except Exception as exc:
            raise RuntimeError("加载本地 Qwen3.5-2B 模型失败：%s" % _brief(exc)) from exc
        return {"torch": torch, "processor": processor, "model": model,
                "device": device, "dtype": dtype}

    def _ensure_loaded_locked(self):
        """已加载同一模型则复用；否则检查目录可用后加载。调用方须持锁。"""
        loaded = self._loaded
        if loaded is not None and loaded.get("model_id") == MODEL:
            return loaded
        if not _available(self.model_dir):
            raise RuntimeError("适配器目录内 Qwen3.5-2B 模型文件缺失或不完整。")
        # 校验必须覆盖所有加载入口（包括 chat 自动加载），不能只在 load_model 中做。
        if os.environ.get("I2P_VERIFY_MODEL") == "1":
            ok, problems = self._verify()
            if not ok:
                raise RuntimeError("适配器目录内模型哈希校验失败：" + "；".join(problems[:3]))
        raw = self._load()
        if not isinstance(raw, dict):
            raise RuntimeError("加载本地 Qwen3.5-2B 模型失败：加载器未返回模型信息。")
        result = {
            "model_id": MODEL,
            "torch": raw.get("torch"),
            "processor": raw.get("processor"),
            "model": raw.get("model"),
            "device": raw.get("device"),
            "dtype": raw.get("dtype"),
        }
        if result["torch"] is None or result["processor"] is None or result["model"] is None:
            raise RuntimeError("加载本地 Qwen3.5-2B 模型失败：缺少 torch / processor / model。")
        self._loaded = result
        return result

    def load_model(self, model_id):
        """加载并保持 Qwen3.5-2B；I2P_VERIFY_MODEL=1 时先按清单校验哈希。"""
        _check_model_id(model_id)
        with self._lock:
            loaded = self._ensure_loaded_locked()
            return dict(loaded)

    def unload(self):
        """释放模型、处理器与 CUDA 缓存；幂等，不抛异常。"""
        with self._lock:
            loaded = self._loaded
            self._loaded = None
            torch = loaded.get("torch") if isinstance(loaded, dict) else None
            if isinstance(loaded, dict):
                for key in ("model", "processor"):
                    loaded.pop(key, None)
                loaded.clear()
            gc.collect()
            if torch is not None:
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        return None

    # ---- 推理 --------------------------------------------------------------
    def chat(self, model_id, request):
        """单张图片 + 文本对话；返回去掉 <think> 的纯文本，失败抛中文异常。"""
        _check_model_id(model_id)
        system, user_text, image_data_url, max_tokens, temperature, timeout_seconds = (
            _validate_chat_request(request)
        )
        image = _decode_image(image_data_url)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
        ]
        try:
            with self._lock:
                loaded = self._ensure_loaded_locked()
                torch = loaded.get("torch")
                processor = loaded.get("processor")
                model = loaded.get("model")
                if torch is None or processor is None or model is None:
                    raise RuntimeError("模型加载状态异常：缺少推理对象，请重新加载模型。")
                prompt = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(
                    model.device)
                tokenizer = processor.tokenizer
                # config.json 的 EOS 是 endoftext；对话模板以 im_end 结束每一轮。
                eos = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]
                kwargs = {
                    "max_new_tokens": max_tokens,
                    "do_sample": temperature > 0,
                    "eos_token_id": eos,
                    "pad_token_id": eos[0],
                    # 即使调用方把全局 timeout 设得很大，本地生成也最多 120 秒。
                    "max_time": timeout_seconds,
                }
                if temperature > 0:
                    kwargs["temperature"] = temperature
                with torch.inference_mode():
                    generated = model.generate(**inputs, **kwargs)
                continuation = generated[0, inputs["input_ids"].shape[1]:]
                text = tokenizer.decode(continuation, skip_special_tokens=True)
        finally:
            close = getattr(image, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        # 该模型的 thinking 在 manifest capabilities 里禁用；这里仍保留清理/兜底。
        return _clean_reply(text, thinking=False)
