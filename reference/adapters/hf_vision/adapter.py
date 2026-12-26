# -*- coding: utf-8 -*-
"""hf_vision：本地 Hugging Face 视觉语言模型适配器（外挂适配器协议 v1）。

入口文件由 ``app/adapters.py`` 通过 importlib 直接加载。导入本模块时只依赖
标准库，绝不能 import torch / transformers / Pillow：没有推理依赖的环境也必须
能快速完成 scan、list_models 与 register_model。重依赖只在 load_model() 与
chat() 内部惰性导入。

注册只登记「本地 Hugging Face 完整模型目录」（config.json + 根目录权重 +
tokenizer/processor 文件），不复制、不下载、不改动模型文件。
"""

from __future__ import annotations

import base64
import binascii
import gc
import hashlib
import io
import json
import math
import ntpath
import os
import re
import tempfile
import threading
import time
from pathlib import Path

PROTOCOL = 1
ADAPTER_ID = "hf_vision"
VERSION = "0.1.0"

STATE_FILENAME = "models.json"
_STATE_SCHEMA = 1
_STATE_ADAPTER = "hf_vision"

# 生成参数上限：与内置 Qwen 的 4096 token / 120 秒兜底思路一致，适配器再放宽到 600 秒。
DEFAULT_MAX_TOKENS = 1200
MAX_NEW_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.4
DEFAULT_TIMEOUT_SECONDS = 120
MAX_TIMEOUT_SECONDS = 600

# 任务约定的核心支持集合（Transformers 5.24.1 的 AutoModelForImageTextToText 原生映射）。
CORE_MODEL_TYPES = (
    "qwen2_5_vl",
    "qwen3_vl",
    "qwen3_vl_moe",
    "qwen3_5",
    "qwen3_5_moe",
    "gemma3",
    "gemma3n",
    "llama4",
    "llava",
    "llava_next",
    "llava_next_video",
    "llava_onevision",
    "video_llava",
    "vipllava",
)

# 同一套「AutoProcessor + AutoModelForImageTextToText + messages」通用调用路径
# 也能加载的常见对话式视觉模型（同样来自 Transformers 5.24.1 的映射）。
# 这些没有逐一真机实测，文档中与核心支持集合分开说明。
EXTRA_MODEL_TYPES = (
    "qwen2_vl",
    "gemma4",
    "gemma4_unified",
    "smolvlm",
    "mllama",
    "idefics2",
    "idefics3",
    "mistral3",
    "internvl",
)

SUPPORTED_MODEL_TYPES = frozenset(CORE_MODEL_TYPES + EXTRA_MODEL_TYPES)

# config.json 没有 architectures 时用来兜底显示架构名（与 5.24.1 映射一致）。
_ARCHITECTURES = {
    "qwen2_5_vl": "Qwen2_5_VLForConditionalGeneration",
    "qwen3_vl": "Qwen3VLForConditionalGeneration",
    "qwen3_vl_moe": "Qwen3VLMoeForConditionalGeneration",
    "qwen3_5": "Qwen3_5ForConditionalGeneration",
    "qwen3_5_moe": "Qwen3_5MoeForConditionalGeneration",
    "gemma3": "Gemma3ForConditionalGeneration",
    "gemma3n": "Gemma3nForConditionalGeneration",
    "llama4": "Llama4ForConditionalGeneration",
    "llava": "LlavaForConditionalGeneration",
    "llava_next": "LlavaNextForConditionalGeneration",
    "llava_next_video": "LlavaNextVideoForConditionalGeneration",
    "llava_onevision": "LlavaOnevisionForConditionalGeneration",
    "video_llava": "VideoLlavaForConditionalGeneration",
    "vipllava": "VipLlavaForConditionalGeneration",
    "qwen2_vl": "Qwen2VLForConditionalGeneration",
    "gemma4": "Gemma4ForConditionalGeneration",
    "gemma4_unified": "Gemma4UnifiedForConditionalGeneration",
    "smolvlm": "SmolVLMForConditionalGeneration",
    "mllama": "MllamaForConditionalGeneration",
    "idefics2": "Idefics2ForConditionalGeneration",
    "idefics3": "Idefics3ForConditionalGeneration",
    "mistral3": "Mistral3ForConditionalGeneration",
    "internvl": "InternVLForConditionalGeneration",
}

# 明确的纯文本模型类型：给出比「未知类型」更具体的中文提示。
_TEXT_ONLY_MODEL_TYPES = frozenset({
    "llama", "qwen2", "qwen3", "qwen3_moe", "qwen3_next", "gemma", "gemma2",
    "mistral", "mixtral", "gpt2", "gpt_neox", "gptj", "gpt_oss", "bert",
    "roberta", "distilbert", "electra", "deberta-v2", "xlnet", "albert", "t5",
    "flan-t5", "bart", "mbart", "pegasus", "phi", "phi3", "phi4", "opt", "bloom",
    "falcon", "mamba", "mamba2", "rwkv", "starcoder2", "codegen", "olmo",
    "olmo2", "olmo3", "stablelm", "cohere", "deepseek_v3", "glm4", "internlm2",
    "internlm3", "baichuan", "chatglm", "exaone", "seed_oss",
})

# 扩散/图像生成类型：即使某些新版本 transformers 也把它映射进 ImageTextToText
# （例如 diffusion_gemma），这里仍然明确拒绝，避免被误当成对话模型加载。
_DIFFUSION_MODEL_TYPES = frozenset({
    "diffusion_gemma", "stable-diffusion", "stable_diffusion",
    "stable-diffusion-xl", "stable-diffusion-3", "sdxl", "sd3", "flux",
    "flux-schnell", "flux-dev", "unet", "vae", "controlnet", "pixart",
    "lumina2", "cogvideox", "wan", "hunyuanvideo", "text-to-image",
})
_DIFFUSION_TOKEN_RE = re.compile(
    r"(?:^|[-_/])(?:diffusion|unet|vae|flux|sdxl|controlnet|dit|diffusers)(?:$|[-_/])"
)
_DIFFUSION_ARCH_RE = re.compile(
    r"(?:StableDiffusion|DiffusionGemma|UNet2D|AutoencoderKL|Flux|ControlNet|DiTModel|DiTPipeline)",
    re.IGNORECASE,
)

_TOKENIZER_MARKERS = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
)
_PROCESSOR_MARKERS = ("preprocessor_config.json", "processor_config.json")

# 根目录里这些 *.bin 不是模型权重（训练残留），不应被当作权重计数。
_NON_WEIGHT_BIN_PREFIXES = (
    "training_args", "optimizer", "scheduler", "rng_state", "trainer_state",
    "scaler",
)

_CONFIG_FILENAME = "config.json"
_CONFIG_MAX_BYTES = 8 * 1024 * 1024
_MAX_ID_SLUG = 64
_DATA_URL_RE = re.compile(r"data:image/[A-Za-z0-9.+-]+;base64", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def _brief(value, limit=300):
    """把异常/文本压成一行中文可读的短说明（不展开 traceback）。"""
    try:
        text = str(value)
    except Exception:
        text = type(value).__name__
    text = " ".join(text.split())
    if not text:
        text = type(value).__name__
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _finite_number(value):
    """返回有限 float；布尔/非数值/NaN/inf 返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _require_model_id(model_id):
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id 必须是非空字符串。")
    return model_id.strip()


def _path_key(path):
    """用于去重/哈希的路径标识；Windows 下大小写与斜杠不敏感。"""
    return os.path.normcase(os.path.normpath(str(path)))


def _path_digest(path):
    return hashlib.sha256(_path_key(path).encode("utf-8")).hexdigest()


def _slugify(value):
    """把目录名转成可读的 ASCII 模型 ID 片段；无法生成时返回空串。

    ``Qwen2.5-VL-3B`` -> ``qwen2.5-vl-3b``；下划线/空格/连续符号折叠为单个
    短横；非 ASCII 名称（如纯中文目录）返回空串，由调用方改用短 hash 兜底。
    """
    text = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    text = re.sub(r"[^a-z0-9.-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = text.strip("-.")
    if len(text) > _MAX_ID_SLUG:
        text = text[:_MAX_ID_SLUG].rstrip("-.")
    return text


def _derive_model_id(directory):
    """目录名 slug；slug 为空（纯中文等）时用 ``model-<短 hash>``。"""
    slug = _slugify(directory.name)
    if slug:
        return slug
    return "model-" + _path_digest(directory)[:8]


def _allocate_model_id(base, directory, existing_ids):
    """同名目录（不同路径）冲突时追加短 hash，保证 ID 唯一且可重复。"""
    if base not in existing_ids:
        return base
    digest = _path_digest(directory)
    for length in (8, 12, 16):
        candidate = "%s-%s" % (base, digest[:length])
        if candidate not in existing_ids:
            return candidate
    counter = 2
    while True:
        candidate = "%s-%s-%d" % (base, digest[:8], counter)
        if candidate not in existing_ids:
            return candidate
        counter += 1


def _is_local_absolute_path(raw):
    """路径是否为「本机绝对路径」：拒绝相对路径、UNC、Windows 设备路径。"""
    if not isinstance(raw, str):
        return False
    raw = raw.strip()
    if not raw or "\x00" in raw:
        return False
    if raw.startswith("\\\\") or raw.startswith("//"):
        return False
    if os.name == "nt":
        win = raw.replace("/", "\\")
        drive, rest = ntpath.splitdrive(win)
        return bool(drive) and not drive.startswith("\\\\") and rest.startswith("\\")
    return raw.startswith("/") and not raw.startswith("//")


def _normalize_model_dir(path):
    """校验并规范化用户给的模型目录路径；非法输入抛中文 ValueError。"""
    if isinstance(path, os.PathLike):
        try:
            path = os.fspath(path)
        except TypeError as exc:
            raise ValueError("模型目录路径无效。") from exc
    if isinstance(path, bytes):
        raise ValueError("模型目录路径必须是文本字符串。")
    if not isinstance(path, str):
        raise ValueError("模型目录路径必须是字符串。")
    raw = path.strip()
    if not raw:
        raise ValueError("模型目录路径不能为空。")
    if "\x00" in raw:
        raise ValueError("模型目录路径包含非法空字符。")
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise ValueError(
            "不支持 UNC 网络路径或 Windows 设备路径；请使用本机磁盘上的绝对路径"
            "（例如 D:\\models\\Qwen3.5-2B）。"
        )
    if os.name == "nt":
        win = raw.replace("/", "\\")
        drive, rest = ntpath.splitdrive(win)
        if not drive or drive.startswith("\\\\") or not rest.startswith("\\"):
            raise ValueError(
                "模型目录必须是本机磁盘上的绝对路径（例如 D:\\models\\Qwen3.5-2B），"
                "不能是相对路径、UNC 路径或设备路径。"
            )
        canonical = Path(ntpath.normpath(win))
    else:
        if not raw.startswith("/") or not os.path.isabs(raw):
            raise ValueError(
                "模型目录必须是绝对路径（例如 /models/Qwen3.5-2B）：%s" % raw
            )
        canonical = Path(os.path.normpath(raw))
    if canonical.parent == canonical:
        raise ValueError("不能登记磁盘根目录，请选择具体的模型文件夹。")
    try:
        exists = canonical.exists()
    except OSError as exc:
        raise ValueError("无法访问模型目录：%s（%s）" % (canonical, _brief(exc))) from exc
    if not exists:
        raise ValueError("模型目录不存在：%s" % canonical)
    try:
        is_dir = canonical.is_dir()
    except OSError as exc:
        raise ValueError("无法访问模型目录：%s（%s）" % (canonical, _brief(exc))) from exc
    if not is_dir:
        raise ValueError("模型路径不是目录：%s" % canonical)
    return canonical


# ---------------------------------------------------------------------------
# 模型目录探测（注册用，纯标准库）
# ---------------------------------------------------------------------------
def _read_config(config_path):
    try:
        stat = config_path.stat()
    except OSError as exc:
        raise ValueError("无法读取 config.json：%s" % _brief(exc)) from exc
    if stat.st_size <= 0:
        raise ValueError("config.json 为空，不是有效的模型配置。")
    if stat.st_size > _CONFIG_MAX_BYTES:
        raise ValueError(
            "config.json 过大（%.1f MB），不像是 Hugging Face 模型配置。"
            % (stat.st_size / (1024 * 1024))
        )
    try:
        text = config_path.read_text(encoding="utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("config.json 不是 UTF-8 文本：%s" % _brief(exc)) from exc
    except OSError as exc:
        raise ValueError("无法读取 config.json：%s" % _brief(exc)) from exc
    try:
        data = json.loads(text)
    except (ValueError, TypeError) as exc:
        raise ValueError("config.json 不是合法 JSON：%s" % _brief(exc)) from exc
    if not isinstance(data, dict):
        raise ValueError("config.json 顶层必须是 JSON 对象。")
    return data


def _looks_like_diffusion(model_type, config):
    """根据 model_type / architectures / diffusers 字段判断是否扩散模型。"""
    candidates = []
    if isinstance(model_type, str):
        candidates.append(model_type)
    for key in ("_class_name", "model_type", "pipeline_tag"):
        value = config.get(key)
        if isinstance(value, str):
            candidates.append(value)
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        candidates.extend(item for item in architectures if isinstance(item, str))
    for value in candidates:
        low = value.strip().lower()
        if low in _DIFFUSION_MODEL_TYPES:
            return True
        if _DIFFUSION_TOKEN_RE.search(low.replace(" ", "-")):
            return True
        if _DIFFUSION_ARCH_RE.search(value):
            return True
    if isinstance(config.get("unet"), dict) or isinstance(config.get("vae"), dict):
        return True
    if isinstance(config.get("_diffusers_version"), str):
        return True
    return False


def _looks_like_text_only(model_type, config):
    """根据 model_type 或 architectures 判断是否纯文本模型。"""
    low = (model_type or "").strip().lower()
    if low in _TEXT_ONLY_MODEL_TYPES or low.endswith("_text"):
        return True
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        names = [item for item in architectures if isinstance(item, str)]
        if names and all(
            name.endswith(("ForCausalLM", "ForSequenceClassification", "ForTokenClassification"))
            for name in names
        ):
            return True
    return False


def _architecture_name(model_type, config):
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        for item in architectures:
            if isinstance(item, str) and item.strip():
                return item.strip()
    return _ARCHITECTURES.get(model_type, model_type)


def _directory_size_mb(directory):
    """整个模型目录的大小（MB，保留 1 位小数）；只读元数据，不读文件内容。"""
    total = 0
    try:
        for root, _dirs, filenames in os.walk(str(directory), followlinks=False):
            for filename in filenames:
                try:
                    total += os.path.getsize(os.path.join(root, filename))
                except OSError:
                    continue
    except OSError as exc:
        raise ValueError("无法统计模型目录大小：%s" % _brief(exc)) from exc
    return round(total / (1024 * 1024), 1)


def _nonempty(by_name, markers):
    """markers 中是否有非空文件；返回该 Path 或 None。"""
    for marker in markers:
        entry = by_name.get(marker)
        if entry is None:
            continue
        try:
            if entry.stat().st_size > 0:
                return entry
        except OSError:
            continue
    return None


def _inspect_model_dir(directory):
    """校验一个本地 HF 视觉模型目录并返回描述（不含 id / registered_at）。

    失败一律抛中文 ValueError，尽量指出缺的是哪类文件或为什么不支持。
    """
    try:
        entries = [entry for entry in directory.iterdir() if entry.is_file()]
    except OSError as exc:
        raise ValueError("无法读取模型目录内容：%s" % _brief(exc)) from exc
    by_name = {entry.name.lower(): entry for entry in entries}
    names = set(by_name)

    # --- LoRA / PEFT：不是完整模型，先于「缺少 config.json」给出具体提示 ---
    if "adapter_config.json" in names:
        raise ValueError(
            "这是 LoRA/PEFT 适配器目录（发现 adapter_config.json），不是完整的视觉模型目录；"
            "请先合并适配器，再登记合并后的 Hugging Face 模型目录。"
        )

    # --- config.json ---
    config_path = by_name.get(_CONFIG_FILENAME)
    if config_path is None:
        if "model_index.json" in names:
            raise ValueError(
                "这是 diffusers 扩散模型目录（发现 model_index.json），本适配器只支持 "
                "Hugging Face Transformers 视觉对话模型。"
            )
        if any(name.endswith(".gguf") for name in names):
            raise ValueError(
                "检测到 GGUF 模型文件，但本适配器只支持 Hugging Face Transformers 完整模型目录"
                "（config.json + *.safetensors/*.bin 权重），不支持 GGUF/llama.cpp 量化文件。"
            )
        raise ValueError(
            "缺少 config.json：模型目录必须是完整的 Hugging Face 模型目录"
            "（包含 config.json、权重、tokenizer 与 processor 配置）。"
        )
    config = _read_config(config_path)

    if config.get("peft_type") or isinstance(config.get("adapter_config"), dict):
        raise ValueError(
            "这是 LoRA/PEFT 适配器配置（peft_type），不是完整的视觉模型目录；"
            "请登记合并后的完整 Hugging Face 模型目录。"
        )

    # --- model_type / 架构白名单（基于 Transformers 5.24.1 的映射静态校验） ---
    raw_type = config.get("model_type")
    if not isinstance(raw_type, str) or not raw_type.strip():
        if _looks_like_diffusion("", config):
            raise ValueError(
                "这是扩散模型配置（缺少视觉对话模型字段），本适配器只支持 Hugging Face "
                "Transformers 视觉对话模型（如 qwen3_5、qwen2_5_vl、gemma3、llava）。"
            )
        raise ValueError(
            "config.json 缺少有效的 model_type 字段，无法判断模型架构；"
            "请确认这是完整的 Hugging Face 视觉模型目录。"
        )
    model_type = raw_type.strip().lower()

    if model_type not in SUPPORTED_MODEL_TYPES:
        if _looks_like_diffusion(model_type, config):
            raise ValueError(
                "不支持的扩散/图像生成模型（model_type=%s）。本适配器只支持 Hugging Face "
                "Transformers 视觉对话模型，例如 qwen3_5、qwen2_5_vl、qwen3_vl、gemma3、"
                "llama4、llava。" % model_type
            )
        if _looks_like_text_only(model_type, config):
            raise ValueError(
                "「%s」是纯文本模型类型，不含图片输入能力；请选择支持视觉输入的模型目录"
                "（例如 qwen3_5、qwen2_5_vl、gemma3、llava）。" % model_type
            )
        raise ValueError(
            "不支持的模型类型：%s。仅支持 Transformers 5.24.1 的 "
            "AutoModelForImageTextToText 可原生加载的视觉对话模型（例如 qwen2_5_vl、"
            "qwen3_vl、qwen3_5、gemma3、llama4、llava）；扩散模型、纯文本模型与 "
            "LoRA 适配器均不支持。" % model_type
        )

    # --- 权重：根目录的非空 *.safetensors / *.bin（含分片） ---
    weight_files = []
    empty_weights = []
    adapter_weights = []
    for entry in entries:
        low = entry.name.lower()
        if not (low.endswith(".safetensors") or low.endswith(".bin")):
            continue
        if low.startswith("adapter_model."):
            adapter_weights.append(entry.name)
            continue
        if any(low.startswith(prefix) for prefix in _NON_WEIGHT_BIN_PREFIXES):
            continue
        try:
            size = entry.stat().st_size
        except OSError:
            size = 0
        if size > 0:
            weight_files.append(entry)
        else:
            empty_weights.append(entry.name)
    if not weight_files:
        if empty_weights:
            raise ValueError(
                "模型权重文件为空：%s。请重新下载完整的模型权重。"
                % "、".join(sorted(empty_weights)[:3])
            )
        if adapter_weights:
            raise ValueError(
                "检测到 LoRA/PEFT 适配器权重（%s），不是完整的模型权重；"
                "请登记合并后的完整视觉模型目录。" % sorted(adapter_weights)[0]
            )
        if any(name.endswith(".gguf") for name in names):
            raise ValueError(
                "检测到 GGUF 模型文件，但本适配器只支持 Hugging Face Transformers 完整模型目录"
                "（config.json + 根目录 *.safetensors/*.bin 权重），不支持 GGUF/llama.cpp 量化文件。"
            )
        raise ValueError(
            "缺少模型权重：模型根目录未找到非空的 *.safetensors 或 *.bin 文件"
            "（如 model.safetensors、pytorch_model.bin 或分片文件）。"
        )

    # --- 分片索引一致性：有 index 就逐个确认被引用的分片存在且非空 ---
    for entry in sorted(entries, key=lambda item: item.name.lower()):
        low = entry.name.lower()
        if not (low.endswith(".safetensors.index.json") or low.endswith(".bin.index.json")):
            continue
        try:
            index_data = json.loads(entry.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError(
                "权重索引文件 %s 无法解析：%s；模型目录可能未下载完整。"
                % (entry.name, _brief(exc))
            ) from exc
        weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(
                "权重索引文件 %s 缺少有效的 weight_map，无法确认分片是否完整。"
                % entry.name
            )
        shards = []
        for value in weight_map.values():
            if isinstance(value, str) and value not in shards:
                shards.append(value)
        for shard in shards:
            shard_low = shard.lower()
            bad_name = (
                not shard
                or Path(shard).name != shard
                or "/" in shard
                or "\\" in shard
                or shard in (".", "..")
                or not (shard_low.endswith(".safetensors") or shard_low.endswith(".bin"))
            )
            if bad_name:
                raise ValueError(
                    "权重索引文件 %s 包含非法分片名：%r。" % (entry.name, shard)
                )
            shard_entry = by_name.get(shard_low)
            if shard_entry is None:
                raise ValueError(
                    "权重分片缺失：%s（由 %s 引用）。模型目录可能未下载完整，"
                    "请重新下载全部权重。" % (shard, entry.name)
                )
            try:
                shard_size = shard_entry.stat().st_size
            except OSError:
                shard_size = 0
            if shard_size <= 0:
                raise ValueError(
                    "权重分片为空：%s（由 %s 引用）。请重新下载完整的模型权重。"
                    % (shard, entry.name)
                )

    # --- tokenizer / processor 基本文件 ---
    if _nonempty(by_name, _TOKENIZER_MARKERS) is None:
        raise ValueError(
            "缺少 tokenizer 文件：模型目录中未找到非空的 tokenizer.json、tokenizer_config.json、"
            "tokenizer.model、spiece.model、sentencepiece.bpe.model 或 vocab.json。"
            "请确认下载的是完整的 Hugging Face 模型目录。"
        )
    if _nonempty(by_name, _PROCESSOR_MARKERS) is None:
        raise ValueError(
            "缺少 processor 配置文件：模型目录中未找到非空的 preprocessor_config.json "
            "或 processor_config.json（AutoProcessor 需要）。"
        )

    architecture = _architecture_name(model_type, config)
    size_mb = _directory_size_mb(directory)
    name = directory.name.strip() or directory.name
    description = "%s 本地视觉语言模型（model_type: %s），离线加载并进行图片对话。" % (
        architecture,
        model_type,
    )
    return {
        "name": name,
        "description": description,
        "architecture": architecture,
        "size_mb": size_mb,
        "model_type": model_type,
        "path": str(directory),
    }


# ---------------------------------------------------------------------------
# 状态文件（models.json）的读取/清洗/原子写入
# ---------------------------------------------------------------------------
def _clean_record(item):
    """把 models.json 里的一条记录清洗成可用的 dict；不合法返回 None。"""
    if not isinstance(item, dict):
        return None
    model_id = item.get("id")
    path = item.get("path")
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    if not _is_local_absolute_path(path):
        return None
    model_id = model_id.strip()
    path = os.path.normpath(path.strip())
    # 状态文件被手工改坏时也不能让「磁盘根目录」混进列表（注册入口本身已拒绝根目录）。
    if Path(path).parent == Path(path):
        return None
    name = item.get("name")
    if not isinstance(name, str) or not name.strip():
        name = Path(path).name or model_id
    architecture = item.get("architecture")
    if not isinstance(architecture, str):
        architecture = ""
    model_type = item.get("model_type")
    if not isinstance(model_type, str):
        model_type = ""
    description = item.get("description")
    if not isinstance(description, str):
        description = ""
    registered_at = item.get("registered_at")
    if not isinstance(registered_at, str):
        registered_at = ""
    size_number = _finite_number(item.get("size_mb"))
    size_mb = round(size_number, 1) if size_number is not None and size_number >= 0 else 0.0
    return {
        "id": model_id,
        "name": name.strip(),
        "description": description.strip(),
        "architecture": architecture.strip(),
        "size_mb": size_mb,
        "model_type": model_type.strip().lower(),
        "path": path,
        "registered_at": registered_at,
    }


def _quarantine_state(path):
    """把损坏的 models.json 改名备份（不删除、不覆盖旧备份）；失败则忽略。"""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = path.with_name("%s.corrupt-%s" % (path.name, stamp))
    counter = 1
    while backup.exists():
        backup = path.with_name("%s.corrupt-%s-%d" % (path.name, stamp, counter))
        counter += 1
    try:
        os.replace(str(path), str(backup))
        return backup
    except OSError:
        return None


# ---------------------------------------------------------------------------
# 推理期辅助：消息、输入、生成参数、解码
# ---------------------------------------------------------------------------
def _is_qwen(model_type):
    return str(model_type or "").strip().lower().startswith("qwen")


def _fallback_prompt(system, user_text):
    """chat template 不可用时的最小 <image> 文本模板（效果因模型而异）。"""
    parts = []
    if isinstance(system, str) and system.strip():
        parts.append(system.strip())
    parts.append("<image>\n" + user_text)
    return "\n\n".join(parts)


def _build_model_inputs(loaded, system, user_text, image):
    """构造 processor 输入并搬到模型设备；失败抛中文 RuntimeError。"""
    processor = loaded.get("processor")
    if processor is None:
        raise RuntimeError("模型加载状态异常：缺少 processor，请重新加载模型。")
    model_type = loaded.get("model_type") or ""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text}]},
    ]

    candidates = []
    template_error = ""
    if hasattr(processor, "apply_chat_template"):
        base_kwargs = {"tokenize": False, "add_generation_prompt": True}
        attempts = []
        if _is_qwen(model_type):
            # 与内置 Qwen 一致：Qwen 系列尽量关闭思考；模板/旧版不接受该参数时省略再试。
            attempts.append(dict(base_kwargs, enable_thinking=False))
            attempts.append(dict(base_kwargs))
        else:
            attempts.append(dict(base_kwargs))
        for kwargs in attempts:
            try:
                prompt = processor.apply_chat_template(messages, **kwargs)
            except Exception as exc:
                template_error = _brief(exc)
                continue
            if isinstance(prompt, str) and prompt.strip():
                candidates.append((prompt, "chat_template"))
                break
            template_error = "apply_chat_template 返回了空内容"
    else:
        template_error = "processor 没有 apply_chat_template"

    fallback = _fallback_prompt(system, user_text)
    if not any(prompt == fallback for prompt, _label in candidates):
        candidates.append((fallback, "<image> 文本模板"))

    inputs = None
    errors = []
    for prompt, label in candidates:
        try:
            candidate = processor(text=[prompt], images=[image], return_tensors="pt")
        except Exception as exc:
            errors.append("%s：%s" % (label, _brief(exc)))
            continue
        if candidate is None or not hasattr(candidate, "get") or candidate.get("input_ids") is None:
            errors.append("%s：processor 未返回 input_ids" % label)
            continue
        inputs = candidate
        break
    if inputs is None:
        detail = "；".join(errors) or "未知错误"
        if template_error and "chat_template" not in "；".join(errors):
            detail = "chat template 不可用（%s）；%s" % (template_error, detail)
        raise RuntimeError(
            "无法为模型构造对话输入：%s。请确认该模型目录的 processor 与 chat template 完整，"
            "且与 transformers 5.24.1 兼容。" % detail
        )

    input_ids = inputs.get("input_ids")
    if not hasattr(input_ids, "shape") or len(getattr(input_ids, "shape", ())) != 2:
        raise RuntimeError("无法为模型构造对话输入：processor 返回的 input_ids 形状不符合预期。")

    device = loaded.get("device") or "cpu"
    try:
        if hasattr(inputs, "to"):
            inputs = inputs.to(device)
        else:
            moved = {}
            for key, value in inputs.items():
                moved[key] = value.to(device) if hasattr(value, "to") else value
            inputs = moved
    except Exception as exc:
        raise _translate_generation_error(exc) from exc
    final_ids = inputs.get("input_ids")
    if not hasattr(final_ids, "shape") or len(getattr(final_ids, "shape", ())) != 2:
        raise RuntimeError("无法为模型构造对话输入：移动输入到设备后缺少有效的 input_ids。")
    return inputs


def _generation_kwargs(loaded, max_tokens, temperature, timeout_seconds):
    """组装 model.generate 的参数。"""
    processor = loaded.get("processor")
    tokenizer = loaded.get("tokenizer") or getattr(processor, "tokenizer", None)
    kwargs = {
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0,
        "max_time": timeout_seconds,
    }
    if temperature > 0:
        kwargs["temperature"] = float(temperature)

    if _is_qwen(loaded.get("model_type")):
        # 与内置 Qwen 相同的处理：对话模板以 <|im_end|> 结束，而 config 的 EOS 是
        # <|endoftext|>，两者都作为结束符；pad 用 tokenizer 自己的 pad（通常即 endoftext）。
        eos_ids = []
        eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and eos >= 0:
            eos_ids.append(eos)
        try:
            endoftext = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        except Exception:
            endoftext = None
        if isinstance(endoftext, int) and endoftext >= 0 and endoftext not in eos_ids:
            eos_ids.append(endoftext)
        if eos_ids:
            kwargs["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        pad = getattr(tokenizer, "pad_token_id", None)
        if not isinstance(pad, int) or pad < 0:
            pad = eos_ids[0] if eos_ids else None
        if isinstance(pad, int) and pad >= 0:
            kwargs["pad_token_id"] = pad
    else:
        # 其他模型不覆盖 eos_token_id（交给各自 generation_config），只在缺失时补 pad。
        pad = getattr(tokenizer, "pad_token_id", None)
        if not isinstance(pad, int) or pad < 0:
            eos = getattr(tokenizer, "eos_token_id", None)
            pad = eos if isinstance(eos, int) and eos >= 0 else None
        if isinstance(pad, int) and pad >= 0:
            kwargs["pad_token_id"] = pad
    return kwargs


def _translate_generation_error(exc):
    """把推理异常转成简短中文 RuntimeError。"""
    reason = _brief(exc)
    low = reason.lower()
    if (
        isinstance(exc, MemoryError)
        or type(exc).__name__ == "OutOfMemoryError"
        or "out of memory" in low
    ):
        message = (
            "推理失败：显存或内存不足。可降低 max_tokens 或图片尺寸、关闭其他占用显存的程序，"
            "或设置 I2P_ADAPTER_DEVICE=cpu 后重试（较慢）。"
        )
        if reason:
            message += "原始信息：%s" % reason
        return RuntimeError(message)
    return RuntimeError(
        "模型推理失败：%s。请确认图片与所选模型兼容，并检查模型目录、对话模板与 transformers 版本。"
        % reason
    )


def _translate_load_error(exc, device):
    """把加载异常转成简短中文 RuntimeError。"""
    reason = _brief(exc)
    low = reason.lower()
    if (
        isinstance(exc, MemoryError)
        or type(exc).__name__ == "OutOfMemoryError"
        or "out of memory" in low
    ):
        hint = (
            "可设置 I2P_ADAPTER_DEVICE=cpu 后重试（较慢）"
            if device == "cuda"
            else "可关闭其他占用内存的程序后重试"
        )
        return RuntimeError(
            "加载模型失败：显存或内存不足。请关闭其他占用显存/内存的程序；8GB 显存建议使用 "
            "2B–4B 的 bfloat16 模型，%s。原始信息：%s" % (hint, reason)
        )
    if "trust_remote_code" in low or "requires you to execute" in low or "custom code" in low:
        return RuntimeError(
            "加载模型失败：该模型需要自定义远程代码（trust_remote_code），本适配器出于安全"
            "考虑已禁用，无法加载。请换用 transformers 原生支持的视觉模型（如 qwen3_5、"
            "qwen2_5_vl、gemma3、llava）。原始信息：%s" % reason
        )
    if isinstance(exc, ImportError):
        return RuntimeError(
            "加载模型失败：缺少依赖或模块（%s）。请使用已安装 requirements.txt 的模型运行环境"
            "（如 .venv-qwen）。" % reason
        )
    return RuntimeError(
        "加载模型失败：%s。请确认模型目录完整、权重与 transformers 5.24.1 兼容，"
        "且模型属于受支持的视觉对话架构。" % reason
    )


def _decode_generated(loaded, token_ids):
    """优先用 tokenizer.decode，其次 processor.decode / batch_decode。"""
    processor = loaded.get("processor")
    tokenizer = loaded.get("tokenizer") or getattr(processor, "tokenizer", None)
    text = None
    if tokenizer is not None and hasattr(tokenizer, "decode"):
        try:
            text = tokenizer.decode(token_ids, skip_special_tokens=True)
        except TypeError:
            try:
                text = tokenizer.decode(token_ids)
            except Exception as exc:
                raise RuntimeError("无法解码模型输出：%s" % _brief(exc)) from exc
        except Exception as exc:
            raise RuntimeError("无法解码模型输出：%s" % _brief(exc)) from exc
    if text is None and processor is not None and hasattr(processor, "decode"):
        try:
            text = processor.decode(token_ids, skip_special_tokens=True)
        except TypeError:
            text = processor.decode(token_ids)
        except Exception as exc:
            raise RuntimeError("无法解码模型输出：%s" % _brief(exc)) from exc
    if text is None and processor is not None and hasattr(processor, "batch_decode"):
        try:
            texts = processor.batch_decode([token_ids], skip_special_tokens=True)
            if texts:
                text = texts[0]
        except Exception as exc:
            raise RuntimeError("无法解码模型输出：%s" % _brief(exc)) from exc
    if not isinstance(text, str):
        raise RuntimeError("无法解码模型输出：processor/tokenizer 缺少可用的 decode 方法。")
    return text


def _clean_reply(raw):
    """过滤 <think> 块/未闭合思考，去除首尾空白；空文本抛中文 RuntimeError。"""
    text = raw if isinstance(raw, str) else ""
    cleaned = _THINK_RE.sub("", text)
    # 模板若在 prompt 里已经写入 <think> 开标签，续写里只会看到 </think>：
    # 这时 </think> 之前的内容都是思考，只保留最后一个 </think> 之后的回答。
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[1]
    cleaned = cleaned.strip()
    if not cleaned:
        if text.strip():
            raise RuntimeError(
                "模型只返回了思考内容或空内容（已过滤 <think>）。请提高 max_tokens、"
                "关闭思考，或检查模型与对话模板是否匹配。"
            )
        raise RuntimeError("模型返回了空内容，请提高 max_tokens 或检查模型与对话模板是否匹配。")
    return cleaned


def _decode_image(data_url):
    """解码 data:image/...;base64 图片并转成 RGB PIL.Image；失败抛中文 ValueError。"""
    try:
        from PIL import Image
    except Exception as exc:
        raise RuntimeError(
            "缺少 Pillow 依赖，无法解码图片；请使用已安装 Pillow 的模型运行环境（如 .venv-qwen）。"
        ) from exc
    if not isinstance(data_url, str) or not data_url.strip():
        raise ValueError(
            "缺少图片数据：image_data_url 必须是 data:image/...;base64,... 形式的图片。"
        )
    header, separator, encoded = data_url.partition(",")
    header = header.strip()
    if not separator or not _DATA_URL_RE.fullmatch(header):
        raise ValueError(
            "图片数据格式无效：image_data_url 必须是 data:image/...;base64,... 形式的 "
            "base64 图片（不支持远程图片 URL 或本地文件路径）。"
        )
    payload = "".join(encoded.split())
    if not payload:
        raise ValueError("图片数据为空：data URL 中没有 base64 内容。")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("无法解码图片数据：base64 内容无效。") from exc
    if not raw:
        raise ValueError("图片数据为空：decoded 内容长度为 0。")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB")
    except Exception as exc:
        raise ValueError(
            "无法解析图片：图片数据不是有效的图像，或其格式不受支持（%s）。" % _brief(exc)
        ) from exc


def _validate_chat_request(request):
    """校验 chat 的 request；返回归一化后的字段。失败抛中文 ValueError。"""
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
            "请求格式错误：缺少图片数据 image_data_url（data:image/...;base64,...）。"
        )

    max_tokens = request.get("max_tokens", DEFAULT_MAX_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("请求格式错误：max_tokens 必须是正整数。")
    max_tokens = min(max_tokens, MAX_NEW_TOKENS)

    temperature = _finite_number(request.get("temperature", DEFAULT_TEMPERATURE))
    if temperature is None or not (0.0 <= temperature <= 2.0):
        raise ValueError("请求格式错误：temperature 必须是 0–2 之间的数值。")

    timeout = request.get("timeout", DEFAULT_TIMEOUT_SECONDS)
    if timeout is None:
        timeout = DEFAULT_TIMEOUT_SECONDS
    timeout_number = _finite_number(timeout)
    if timeout_number is None or timeout_number <= 0:
        raise ValueError("请求格式错误：timeout 必须是正数（秒）。")
    timeout_seconds = max(1, min(int(timeout_number), MAX_TIMEOUT_SECONDS))
    return system, user_text, image_data_url, max_tokens, temperature, timeout_seconds


def _resolve_device_dtype(torch):
    """按环境变量/硬件选择 device 与 dtype；返回 (device, dtype_name, torch_dtype)。"""
    forced_device = os.environ.get("I2P_ADAPTER_DEVICE", "").strip().lower()
    if forced_device and forced_device not in ("cpu", "cuda"):
        raise ValueError(
            "环境变量 I2P_ADAPTER_DEVICE 只支持 cpu 或 cuda（当前：%s）。" % forced_device
        )
    if forced_device == "cuda":
        try:
            available = bool(torch.cuda.is_available())
        except Exception:
            available = False
        if not available:
            raise RuntimeError(
                "已设置 I2P_ADAPTER_DEVICE=cuda，但当前环境没有可用的 CUDA GPU；"
                "请安装 CUDA 版 torch，或改设 I2P_ADAPTER_DEVICE=cpu。"
            )
        device = "cuda"
    elif forced_device == "cpu":
        device = "cpu"
    else:
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"

    forced_dtype = os.environ.get("I2P_ADAPTER_DTYPE", "").strip().lower()
    if forced_dtype and forced_dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError(
            "环境变量 I2P_ADAPTER_DTYPE 只支持 float32、float16 或 bfloat16（当前：%s）。"
            % forced_dtype
        )
    if forced_dtype:
        dtype_name = forced_dtype
    elif device == "cuda":
        try:
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16_supported = False
        dtype_name = "bfloat16" if bf16_supported else "float16"
    else:
        dtype_name = "float32"
    return device, dtype_name, getattr(torch, dtype_name)


# ---------------------------------------------------------------------------
# 适配器入口
# ---------------------------------------------------------------------------
class Adapter:
    """hf_vision 外挂适配器。

    ``context`` 需带 ``id`` / ``state_dir`` / ``workspace_dir`` / ``python``；
    状态持久化在 ``state_dir/models.json``。load/chat/unload 用可重入锁串行，
    list_models/register 只受独立的状态锁保护，因此扫描不会被正在进行的推理阻塞。
    """

    def __init__(self, context):
        self.id = str(getattr(context, "id", ADAPTER_ID) or ADAPTER_ID)
        self.version = VERSION
        state_dir = getattr(context, "state_dir", None)
        if state_dir is None:
            raise ValueError("适配器上下文缺少 state_dir。")
        self.state_dir = Path(state_dir)
        workspace = getattr(context, "workspace_dir", None)
        self.workspace_dir = (
            Path(workspace) if workspace is not None else Path(__file__).resolve().parents[2]
        )
        self.python = getattr(context, "python", None)
        self.state_file = self.state_dir / STATE_FILENAME
        self._state_lock = threading.RLock()
        self._model_lock = threading.RLock()
        self._loaded = None
        self._torch = None
        self._models = []
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                "无法创建适配器状态目录：%s（%s）" % (self.state_dir, _brief(exc))
            ) from exc
        with self._state_lock:
            self._models = self._read_state()

    # ---- 状态文件 ---------------------------------------------------------
    def _read_state(self):
        """读 models.json；损坏文件改名备份并当作空列表，永不因格式问题崩溃。"""
        path = self.state_file
        try:
            if not path.exists():
                return []
            raw = path.read_text(encoding="utf-8-sig")
        except UnicodeError as exc:
            _quarantine_state(path)
            return []
        except OSError as exc:
            raise RuntimeError(
                "无法读取模型登记文件 %s：%s" % (path, _brief(exc))
            ) from exc
        if not raw.strip():
            return []
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            _quarantine_state(path)
            return []
        records = data.get("models") if isinstance(data, dict) else data
        if not isinstance(records, list):
            _quarantine_state(path)
            return []
        cleaned = []
        seen_ids = set()
        seen_paths = set()
        for item in records:
            record = _clean_record(item)
            if record is None:
                continue
            key = _path_key(record["path"])
            if record["id"] in seen_ids or key in seen_paths:
                continue
            seen_ids.add(record["id"])
            seen_paths.add(key)
            cleaned.append(record)
        return cleaned

    def _write_state(self, records):
        """原子写 models.json：同目录临时文件 + fsync + os.replace。"""
        payload = {"schema": _STATE_SCHEMA, "adapter": _STATE_ADAPTER, "models": records}
        tmp_path = None
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix="models.", suffix=".tmp", dir=str(self.state_dir)
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                    json.dump(payload, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(str(tmp_path), str(self.state_file))
            except BaseException:
                if tmp_path is not None:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                raise
        except OSError as exc:
            raise RuntimeError("无法保存模型登记文件：%s" % _brief(exc)) from exc

    def _find_record_locked(self, model_id):
        for record in self._models:
            if record["id"] == model_id:
                return record
        return None

    # ---- 协议方法：列表 / 注册 ---------------------------------------------
    def list_models(self):
        """返回已登记且目录仍存在的模型（快，不 import torch，不做重扫描）。"""
        with self._state_lock:
            result = []
            for record in self._models:
                try:
                    if not Path(record["path"]).is_dir():
                        continue
                except OSError:
                    continue
                result.append(dict(record))
            return result

    def register_model(self, path):
        """校验并登记一个本地 Hugging Face 视觉模型目录；同路径重复调用幂等。"""
        directory = _normalize_model_dir(path)
        info = _inspect_model_dir(directory)
        key = _path_key(directory)
        with self._state_lock:
            existing = None
            for record in self._models:
                if _path_key(record["path"]) == key:
                    existing = record
                    break
            if existing is not None:
                changed = False
                merged = dict(existing)
                for field in ("name", "description", "architecture", "size_mb", "model_type", "path"):
                    if merged.get(field) != info[field]:
                        merged[field] = info[field]
                        changed = True
                if changed:
                    updated = [merged if record is existing else record for record in self._models]
                    self._write_state(updated)
                    self._models = updated
                return dict(merged)

            existing_ids = {record["id"] for record in self._models}
            base = _derive_model_id(directory)
            model_id = _allocate_model_id(base, directory, existing_ids)
            record = {
                "id": model_id,
                "name": info["name"],
                "description": info["description"],
                "architecture": info["architecture"],
                "size_mb": info["size_mb"],
                "model_type": info["model_type"],
                "path": info["path"],
                "registered_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            updated = list(self._models) + [record]
            self._write_state(updated)
            self._models = updated
            return dict(record)

    # ---- 协议方法：加载 / 卸载 ---------------------------------------------
    def _release_model_locked(self):
        """释放已加载模型与缓存（调用方须持有 _model_lock）。"""
        loaded = self._loaded
        self._loaded = None
        if isinstance(loaded, dict):
            for key in ("model", "processor", "tokenizer"):
                loaded.pop(key, None)
            loaded.clear()
        gc.collect()
        torch = self._torch
        self._torch = None
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _ensure_loaded_locked(self, model_id):
        loaded = self._loaded
        if loaded is not None and loaded.get("model_id") == model_id:
            return loaded
        self.load_model(model_id)  # RLock 可重入
        loaded = self._loaded
        if loaded is None:
            raise RuntimeError("模型加载失败：未能取得模型实例。")
        return loaded

    def load_model(self, model_id):
        """加载并缓存模型；返回 {model, processor, tokenizer, device, dtype, ...}。"""
        model_id = _require_model_id(model_id)
        with self._model_lock:
            cached = self._loaded
            if cached is not None and cached.get("model_id") == model_id:
                return dict(cached)
            with self._state_lock:
                record = self._find_record_locked(model_id)
            if record is None:
                raise ValueError(
                    "未登记模型：%s。请先调用 register_model 登记本地模型目录"
                    "（可先用 list_models 查看已登记模型）。" % model_id
                )
            directory = Path(record["path"])
            try:
                exists = directory.is_dir()
            except OSError:
                exists = False
            if not exists:
                raise ValueError(
                    "模型目录已不存在：%s。请重新登记，或恢复目录后重试。" % directory
                )
            # 登记后目录可能被改动/删除文件：加载前重新校验，给出具体缺失原因。
            info = _inspect_model_dir(directory)
            model_type = info["model_type"]
            if model_type not in SUPPORTED_MODEL_TYPES:
                raise ValueError(
                    "不支持的模型类型：%s。请登记 Transformers 5.24.1 的 "
                    "AutoModelForImageTextToText 可加载的视觉对话模型。" % model_type
                )

            # 先释放旧模型，再导入重依赖并加载新模型。
            self._release_model_locked()
            # 必须在导入 huggingface_hub/transformers 之前设置离线开关。
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            try:
                import torch
                import transformers
                import PIL  # noqa: F401  # 确认 Pillow 可用，chat 解码图片需要
            except Exception as exc:
                raise RuntimeError(
                    "加载模型失败：缺少推理依赖（torch、transformers、Pillow），"
                    "请使用已安装 requirements.txt 的模型运行环境（如 .venv-qwen）。原因：%s"
                    % _brief(exc)
                ) from exc
            self._torch = torch
            try:
                from transformers import AutoModelForImageTextToText, AutoProcessor
            except ImportError as exc:
                self._release_model_locked()
                raise RuntimeError(
                    "加载模型失败：当前 transformers（%s）缺少 AutoModelForImageTextToText "
                    "或 AutoProcessor，请安装 requirements.txt 指定的 transformers 5.24.1"
                    "（或更新版本）。原因：%s"
                    % (getattr(transformers, "__version__", "未知版本"), _brief(exc))
                ) from exc

            # 双保险：当前 transformers 的 AutoModelForImageTextToText 映射必须认得该类型。
            try:
                mapping = None
                try:
                    from transformers.models.auto.modeling_auto import (
                        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES as mapping,
                    )
                except Exception:
                    mapping = None
                if mapping is not None and model_type not in mapping:
                    raise RuntimeError(
                        "当前 transformers %s 的 AutoModelForImageTextToText 不支持模型类型"
                        "「%s」。请安装 requirements.txt 指定的 transformers 5.24.1（或更新版本）"
                        "后重试。" % (getattr(transformers, "__version__", "未知版本"), model_type)
                    )
                device, dtype_name, torch_dtype = _resolve_device_dtype(torch)
            except Exception:
                self._release_model_locked()
                raise

            processor = None
            model = None
            try:
                # 只读本地目录：离线、禁用远程代码执行，不使用任何 hub 下载/记忆缓存。
                processor = AutoProcessor.from_pretrained(
                    str(directory), local_files_only=True, trust_remote_code=False
                )
                model = AutoModelForImageTextToText.from_pretrained(
                    str(directory),
                    dtype=torch_dtype,
                    local_files_only=True,
                    trust_remote_code=False,
                )
                model = model.to(device).eval()
            except Exception as exc:
                processor = None
                model = None
                self._release_model_locked()
                raise _translate_load_error(exc, device) from exc

            tokenizer = getattr(processor, "tokenizer", None)
            loaded = {
                "model": model,
                "processor": processor,
                "tokenizer": tokenizer,
                "device": device,
                "dtype": dtype_name,
                "model_id": model_id,
                "path": str(directory),
                "name": info["name"],
                "architecture": info["architecture"],
                "model_type": model_type,
                "torch_version": getattr(torch, "__version__", ""),
                "transformers_version": getattr(transformers, "__version__", ""),
                "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            self._loaded = loaded
            return dict(loaded)

    def unload(self):
        """卸载当前模型并释放 CUDA 缓存；幂等，不抛异常。"""
        with self._model_lock:
            try:
                self._release_model_locked()
            except Exception:
                self._loaded = None
        return None

    # ---- 协议方法：推理 -----------------------------------------------------
    def chat(self, model_id, request):
        """单张图片 + 文本对话；返回去掉 <think> 的纯文本，失败抛中文异常。"""
        model_id = _require_model_id(model_id)
        system, user_text, image_data_url, max_tokens, temperature, timeout_seconds = (
            _validate_chat_request(request)
        )
        # 先解码/校验图片，再加载可能很重的模型：坏请求不触发无谓的加载。
        image = _decode_image(image_data_url)
        inputs = None
        generated = None
        try:
            with self._model_lock:
                loaded = self._ensure_loaded_locked(model_id)
                torch = self._torch
                if torch is None:
                    raise RuntimeError("模型加载状态异常：缺少 torch 引用，请重新加载模型。")
                inputs = _build_model_inputs(loaded, system, user_text, image)
                input_length = int(inputs["input_ids"].shape[1])
                gen_kwargs = _generation_kwargs(loaded, max_tokens, temperature, timeout_seconds)
                try:
                    with torch.inference_mode():
                        generated = loaded["model"].generate(**inputs, **gen_kwargs)
                except TypeError as exc:
                    # 兼容不支持 max_time 的旧版 transformers：去掉后重试一次（失去超时保护）。
                    if "max_time" in str(exc) and "max_time" in gen_kwargs:
                        gen_kwargs.pop("max_time", None)
                        try:
                            with torch.inference_mode():
                                generated = loaded["model"].generate(**inputs, **gen_kwargs)
                        except Exception as retry_exc:
                            raise _translate_generation_error(retry_exc) from retry_exc
                    else:
                        raise _translate_generation_error(exc) from exc
                except Exception as exc:
                    raise _translate_generation_error(exc) from exc

                if generated is None:
                    raise RuntimeError("模型推理失败：模型没有返回结果。")
                if not hasattr(generated, "shape"):
                    sequences = getattr(generated, "sequences", None)
                    if sequences is not None:
                        generated = sequences
                    else:
                        raise RuntimeError("模型推理失败：模型返回了无法识别的结果类型。")
                try:
                    if len(generated.shape) < 2 or int(generated.shape[1]) < input_length:
                        raise RuntimeError("模型推理失败：生成结果比输入更短，无法切出续写。")
                    continuation = generated[0, input_length:]
                    if hasattr(continuation, "detach"):
                        continuation = continuation.detach()
                    if hasattr(continuation, "to"):
                        continuation = continuation.to("cpu")
                    token_ids = continuation.tolist() if hasattr(continuation, "tolist") else list(continuation)
                except RuntimeError:
                    raise
                except Exception as exc:
                    raise RuntimeError("模型推理失败：无法从生成结果中切出续写（%s）。" % _brief(exc)) from exc
                raw_text = _decode_generated(loaded, token_ids)
                return _clean_reply(raw_text)
        finally:
            inputs = None
            generated = None
            image = None
            gc.collect()
            torch_mod = self._torch
            if torch_mod is not None:
                try:
                    if torch_mod.cuda.is_available():
                        torch_mod.cuda.empty_cache()
                except Exception:
                    pass
