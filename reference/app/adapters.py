# -*- coding: utf-8 -*-
"""外挂适配器运行时：通用、不内置任何具体模型架构。

扫描 ``adapters/<id>/adapter.json``，按文件路径动态加载 ``adapter.py`` 里的
``Adapter`` 类，把外挂模型的「列目录 / 注册目录 / 加载 / 推理 / 卸载」统一成
核心可调用的接口。核心只依赖下面的协议，不感知适配器内部用什么框架。

协议（protocol = 1）：
* 目录：默认仓库根目录下的 ``adapters/``，可用 ``I2P_ADAPTER_DIR`` 覆盖；
* 状态：默认 ``%LOCALAPPDATA%/img2prompt/adapters``（非 Windows 为
  ``~/.img2prompt/adapters``），可用 ``I2P_ADAPTER_STATE_DIR`` 覆盖；
* manifest：``protocol`` / ``id`` / ``name`` / ``version`` / ``description`` /
  ``entry``（默认 ``adapter.py``，必须留在适配器目录内）/ ``accepts``；
* 入口文件必须暴露 ``class Adapter``，构造参数 ``context`` 带 ``id``、
  ``state_dir``、``workspace_dir``、``python`` 属性；实例提供
  ``list_models()``、``load_model(model_id)``、``chat(model_id, request)``，
  可选 ``register_model(path)`` 与 ``unload()``。

约定：
* 适配器抛出的异常一律收口成 :class:`AdapterError`，只带简短中文说明，
  不把 traceback 或内部路径回传给界面；
* 单个适配器损坏（manifest 不合法、入口导入/实例化失败、list_models 抛错）
  只记在该适配器的 ``error`` 字段里，不影响其它适配器与整个扫描；
* 已实例化的适配器在后续扫描中复用同一个实例，不重新 import，避免丢状态；
* 管理器用锁串行化适配器调用；同一时间最多由一个适配器持有模型。
"""

import importlib.util
import json
import math
import os
import re
import sys
import threading
import types
from itertools import count
from pathlib import Path

__all__ = [
    "AdapterError",
    "DEFAULT_CAPABILITIES",
    "base_id",
    "scan",
    "register",
    "load",
    "chat",
    "models_for",
    "capabilities",
    "legacy_rules",
    "unload_all",
    "reset",
]

# 适配器 id：小写字母开头，总长 2-32，可含数字、下划线、连字符。
_ADAPTER_ID = re.compile(r"[a-z][a-z0-9_-]{1,31}")

# 仓库根目录（app/ 的上一级）。适配器默认放在 <root>/adapters，workspace_dir 也指向这里。
_WORKSPACE_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_ADAPTER_DIR = _WORKSPACE_DIR / "adapters"

# 适配器全局限流用的可重入锁：scan/load/chat/register 都串行执行。
_LOCK = threading.RLock()
# 每次导入用唯一模块名，reset 后重新扫描也能拿到全新的模块对象。
_MODULE_SEQ = count(1)
# 错误/提示文本上限，避免把超长异常直接塞给界面。
_MAX_ERROR_CHARS = 500
# adapter.chat 请求里的缺省值（与 llm.chat_vision 的默认值保持一致）。
_DEFAULT_MAX_TOKENS = 1200
_DEFAULT_TEMPERATURE = 0.4
_DEFAULT_TIMEOUT = 240
# manifest 未声明（或声明非法）capabilities 时的缺省生成能力。
DEFAULT_CAPABILITIES = {
    "thinking": [],
    "temperature": True,
    "temperature_max": 2,
    "max_tokens": True,
    "max_tokens_max": 32768,
}
# 单个模型允许的最大输出 token 上限（与 generation.MAX_OUTPUT_TOKENS 一致）。
_MAX_TOKENS_MAX = 32768
# manifest 的 temperature_max 只接受有限非负数；过大的值回退缺省。
_MAX_TEMPERATURE_MAX = 100
# manifest 的 legacy.drop_options 只允许删除这些生成参数。
_LEGACY_DROP_OPTIONS = ("thinking", "temperature", "max_tokens")


class AdapterError(RuntimeError):
    """外挂适配器调用失败（消息可直接展示给用户，不带堆栈）。"""


class _SetupError(Exception):
    """内部用：适配器目录/入口初始化失败（扫描时转成 error 字段）。"""


class _Record:
    """一个已实例化的适配器。"""

    __slots__ = ("id", "directory", "name", "version", "description", "accepts",
                 "capabilities", "entry_path", "instance", "module_name")

    def __init__(self, adapter_id, directory, name, version, description, accepts,
                 capabilities, entry_path, instance, module_name):
        self.id = adapter_id
        self.directory = directory
        self.name = name
        self.version = version
        self.description = description
        self.accepts = accepts
        self.capabilities = capabilities
        self.entry_path = entry_path
        self.instance = instance
        self.module_name = module_name


# 当前已实例化的适配器：id -> _Record。scan 时复用，reset 时清空。
_instances = {}
# 最近一次 scan 记录的错误（按 id / 目录名），用于 load 时给出更具体的原因。
_last_errors = {}
# 可能持有模型的 adapter id（load 过，或 chat 时适配器可能已自动加载）。
# 切换适配器 / unload_all 时只对这些 adapter 调用 unload()，避免无谓的重复卸载。
_needs_unload = set()


# ---------------------------------------------------------------------------
# 路径与环境
# ---------------------------------------------------------------------------
def _adapter_root():
    """返回适配器根目录（每次读取环境变量，测试可动态覆盖）。"""
    override = os.environ.get("I2P_ADAPTER_DIR")
    if override and override.strip():
        return Path(override).expanduser()
    return _DEFAULT_ADAPTER_DIR


def _state_root():
    """返回适配器状态根目录（每个适配器再分 id 子目录）。"""
    override = os.environ.get("I2P_ADAPTER_STATE_DIR")
    if override and override.strip():
        return Path(override).expanduser()
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local and local.strip():
            return Path(local) / "img2prompt" / "adapters"
        return Path.home() / ".img2prompt" / "adapters"
    return Path.home() / ".img2prompt" / "adapters"


def _detail(exc):
    """把异常压成一行可读文本（截断，绝不展开 traceback）。"""
    try:
        text = str(exc).strip()
    except Exception:
        text = ""
    if not text:
        text = exc.__class__.__name__
    text = " ".join(text.split())
    if len(text) > _MAX_ERROR_CHARS:
        text = text[:_MAX_ERROR_CHARS] + "…"
    return text


def base_id(base_url):
    """仅当 ``base_url`` 是 ``adapter://<合法 id>`` 时返回 id，否则返回 None。

    尾部 ``/`` 会被剥掉；带路径、查询串或非法 id 一律视为不是适配器地址。
    """
    if not isinstance(base_url, str):
        return None
    text = base_url.strip()
    if not text.startswith("adapter://"):
        return None
    candidate = text[len("adapter://"):].rstrip("/")
    if not _ADAPTER_ID.fullmatch(candidate):
        return None
    return candidate


# ---------------------------------------------------------------------------
# manifest 与入口校验
# ---------------------------------------------------------------------------
def _read_manifest(directory):
    """读 adapter.json；目录里没有 manifest 返回 None（不是适配器目录）。"""
    path = directory / "adapter.json"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _SetupError("无法读取 adapter.json：%s" % _detail(exc)) from exc
    except UnicodeError as exc:
        raise _SetupError("adapter.json 不是 UTF-8 文本：%s" % _detail(exc)) from exc
    try:
        data = json.loads(text)
    except (ValueError, UnicodeError) as exc:
        raise _SetupError("adapter.json 不是合法 JSON：%s" % _detail(exc)) from exc
    if not isinstance(data, dict):
        raise _SetupError("adapter.json 顶层必须是 JSON 对象。")
    return data


def _copy_capabilities(caps):
    """返回 capabilities 的独立副本，避免调用方改到管理器内部状态。"""
    caps = caps if isinstance(caps, dict) else {}
    return {
        "thinking": list(caps.get("thinking") or []),
        "temperature": caps.get("temperature", True) is True,
        "temperature_max": caps.get("temperature_max", 2),
        "max_tokens": caps.get("max_tokens", True) is True,
        "max_tokens_max": caps.get("max_tokens_max", _MAX_TOKENS_MAX),
    }


def _clean_capabilities(raw):
    """清洗 manifest 的可选 capabilities（白名单 + 类型/范围清洗，缺省 merge）。

    只认 thinking / temperature / temperature_max / max_tokens / max_tokens_max；
    非法字段回退缺省值，不影响适配器加载。
    """
    clean = _copy_capabilities(DEFAULT_CAPABILITIES)
    if not isinstance(raw, dict):
        return clean
    thinking = raw.get("thinking")
    if isinstance(thinking, list):
        values = []
        seen = set()
        for item in thinking:
            if not isinstance(item, str):
                continue
            value = item.strip()
            if not value or len(value) > 32 or value in seen:
                continue
            seen.add(value)
            values.append(value)
            if len(values) >= 16:
                break
        clean["thinking"] = values
    for key in ("temperature", "max_tokens"):
        if isinstance(raw.get(key), bool):
            clean[key] = raw[key]
    value = raw.get("temperature_max")
    try:
        number = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    except (TypeError, ValueError, OverflowError):
        number = None
    if number is not None and math.isfinite(number) and 0 <= number <= _MAX_TEMPERATURE_MAX:
        clean["temperature_max"] = int(number) if number.is_integer() else number
    value = raw.get("max_tokens_max")
    try:
        number = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    except (TypeError, ValueError, OverflowError):
        number = None
    if number is not None and math.isfinite(number) and number >= 1:
        clean["max_tokens_max"] = min(int(number), _MAX_TOKENS_MAX)
    return clean


def _clean_legacy(raw):
    """清洗 manifest 的可选 ``legacy`` 迁移规则；没有有效 base_urls 时返回 None。

    规则只声明「旧 base_url → 本适配器」的通用迁移，核心不内置任何具体地址：
    ``base_urls`` 字符串列表（去空白/尾 `/`、去重）、``model`` 可选字符串、
    ``drop_options``（thinking/temperature/max_tokens 的子集）、
    ``max_tokens_max`` / ``max_tokens_reset`` 正整数。非法字段忽略。
    """
    if not isinstance(raw, dict):
        return None
    bases = []
    seen = set()
    raw_bases = raw.get("base_urls")
    if isinstance(raw_bases, list):
        for item in raw_bases:
            if not isinstance(item, str):
                continue
            value = item.strip().rstrip("/")
            if not value or len(value) > 512 or "\x00" in value or value in seen:
                continue
            seen.add(value)
            bases.append(value)
            if len(bases) >= 16:
                break
    if not bases:
        return None
    model = raw.get("model")
    model = model.strip() if isinstance(model, str) and model.strip() else ""
    drops = []
    raw_drops = raw.get("drop_options")
    if isinstance(raw_drops, list):
        for item in raw_drops:
            if not isinstance(item, str):
                continue
            name = item.strip()
            if name in _LEGACY_DROP_OPTIONS and name not in drops:
                drops.append(name)
    limit = raw.get("max_tokens_max")
    if type(limit) is not int or limit < 1:
        limit = None
    elif limit > _MAX_TOKENS_MAX:
        limit = _MAX_TOKENS_MAX
    reset = raw.get("max_tokens_reset")
    if type(reset) is not int or reset < 1:
        reset = None
    elif reset > _MAX_TOKENS_MAX:
        reset = _MAX_TOKENS_MAX
    return {
        "base_urls": bases,
        "model": model,
        "drop_options": drops,
        "max_tokens_max": limit,
        "max_tokens_reset": reset,
    }


def _copy_legacy_rule(rule):
    """返回一条迁移规则的独立副本（供 config 迁移使用，不暴露内部缓存）。"""
    return {
        "adapter_id": rule["adapter_id"],
        "base_urls": list(rule["base_urls"]),
        "model": rule["model"],
        "drop_options": list(rule["drop_options"]),
        "max_tokens_max": rule["max_tokens_max"],
        "max_tokens_reset": rule["max_tokens_reset"],
    }


def _parse_manifest(data, directory):
    """校验 manifest；返回归一化后的字段（含解析好的入口绝对路径）。"""
    protocol = data.get("protocol")
    if type(protocol) is not int or protocol != 1:
        raise _SetupError("adapter.json 的 protocol 必须为 1。")

    adapter_id = data.get("id")
    if not isinstance(adapter_id, str) or not _ADAPTER_ID.fullmatch(adapter_id):
        raise _SetupError(
            "adapter.json 的 id 不合法：需以小写字母开头，由 2-32 位小写字母、数字、_ 或 - 组成。")

    name = data.get("name")
    name = name.strip() if isinstance(name, str) and name.strip() else adapter_id
    version = data.get("version")
    version = version.strip() if isinstance(version, str) else ""
    description = data.get("description")
    description = description.strip() if isinstance(description, str) else ""

    accepts = data.get("accepts", "")
    if accepts is None:
        accepts = ""
    if not isinstance(accepts, str):
        raise _SetupError("adapter.json 的 accepts 必须是文本。")
    accepts = accepts.strip()

    entry = data.get("entry")
    if entry is None or entry == "":
        entry = "adapter.py"
    if not isinstance(entry, str):
        raise _SetupError("adapter.json 的 entry 必须是文本。")
    entry = entry.strip() or "adapter.py"
    if os.path.isabs(entry) or Path(entry).is_absolute():
        raise _SetupError("adapter.json 的 entry 必须是适配器目录内的相对路径。")

    base = directory.resolve()
    try:
        entry_path = (base / entry).resolve()
    except OSError as exc:
        raise _SetupError("无法解析适配器入口路径：%s" % _detail(exc)) from exc
    try:
        inside = entry_path.is_relative_to(base)
    except (AttributeError, ValueError):
        inside = False
    if not inside:
        raise _SetupError("adapter.json 的 entry 必须位于适配器目录内。")

    capabilities = _clean_capabilities(data.get("capabilities"))
    legacy = _clean_legacy(data.get("legacy"))
    return {
        "id": adapter_id,
        "name": name,
        "version": version,
        "description": description,
        "accepts": accepts,
        "capabilities": capabilities,
        "legacy": legacy,
        "entry_path": entry_path,
    }


def _load_adapter(directory, data):
    """校验 manifest，准备状态目录，动态导入入口并实例化 Adapter。"""
    fields = _parse_manifest(data, directory)
    adapter_id = fields["id"]
    entry_path = fields["entry_path"]
    if not entry_path.is_file():
        raise _SetupError("找不到适配器入口文件（entry）：%s" % entry_path.name)

    state_dir = _state_root() / adapter_id
    try:
        state_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise _SetupError("无法创建适配器状态目录（%s）：%s"
                          % (state_dir, _detail(exc))) from exc

    context = types.SimpleNamespace(
        id=adapter_id,
        state_dir=state_dir,
        workspace_dir=_WORKSPACE_DIR,
        python=sys.executable,
        adapter_dir=directory.resolve(),
    )

    module_name = "_i2p_adapter_%s_%d" % (adapter_id, next(_MODULE_SEQ))
    try:
        spec = importlib.util.spec_from_file_location(module_name, str(entry_path))
    except (ImportError, OSError, ValueError) as exc:
        raise _SetupError("无法加载适配器入口文件：%s" % _detail(exc)) from exc
    if spec is None or spec.loader is None:
        raise _SetupError("无法加载适配器入口文件：%s" % entry_path.name)
    module = importlib.util.module_from_spec(spec)
    # dataclass 等机制要求模块先登记在 sys.modules；失败时再撤掉。
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except (Exception, SystemExit) as exc:
        sys.modules.pop(module_name, None)
        raise _SetupError("加载适配器入口失败：%s" % _detail(exc)) from exc

    try:
        adapter_cls = getattr(module, "Adapter", None)
        if not isinstance(adapter_cls, type):
            raise _SetupError("适配器入口没有定义 Adapter 类。")
        instance = adapter_cls(context)
    except _SetupError:
        sys.modules.pop(module_name, None)
        raise
    except (Exception, SystemExit) as exc:
        sys.modules.pop(module_name, None)
        raise _SetupError("初始化适配器失败：%s" % _detail(exc)) from exc

    return _Record(
        adapter_id=adapter_id,
        directory=directory.resolve(),
        name=fields["name"],
        version=fields["version"],
        description=fields["description"],
        accepts=fields["accepts"],
        capabilities=fields["capabilities"],
        entry_path=entry_path,
        instance=instance,
        module_name=module_name,
    )


def _forget_module(record):
    if record.module_name:
        sys.modules.pop(record.module_name, None)


# ---------------------------------------------------------------------------
# 模型条目归一化
# ---------------------------------------------------------------------------
def _model_entry(adapter_id, raw, fallback_description=""):
    """把适配器返回的模型描述转成核心统一结构；不合法返回 None。"""
    if not isinstance(raw, dict):
        return None
    model_id = raw.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    model_id = model_id.strip()
    name = raw.get("name")
    name = name.strip() if isinstance(name, str) and name.strip() else model_id

    description = raw.get("description")
    if not isinstance(description, str) or not description.strip():
        description = fallback_description or ""
    else:
        description = description.strip()

    entry = {
        "model": model_id,
        "name": name,
        "base_url": "adapter://" + adapter_id,
        "description": description,
        "adapter": adapter_id,
    }
    size_mb = raw.get("size_mb")
    if isinstance(size_mb, (int, float)) and not isinstance(size_mb, bool) and size_mb >= 0:
        try:
            if math.isfinite(float(size_mb)):
                entry["size_mb"] = size_mb
        except (TypeError, ValueError, OverflowError):
            pass
    architecture = raw.get("architecture")
    if isinstance(architecture, str) and architecture.strip():
        entry["architecture"] = architecture.strip()
    # 只有严格为 True 才保留；它是「默认选中的工作区模型」标记，不能是字符串 1。
    if raw.get("workspace_default") is True:
        entry["workspace_default"] = True
    return entry


def _read_models(record):
    """调用适配器的 list_models()，返回 ``(models, error)``，不抛异常。"""
    fn = getattr(record.instance, "list_models", None)
    if not callable(fn):
        return [], "适配器没有实现 list_models()。"
    try:
        raw = fn()
    except (Exception, SystemExit) as exc:
        return [], "读取模型列表失败：%s" % _detail(exc)
    if not isinstance(raw, list):
        return [], "list_models() 必须返回列表。"
    models = []
    seen = set()
    try:
        for item in raw:
            entry = _model_entry(record.id, item, record.description)
            if entry is None or entry["model"] in seen:
                continue
            seen.add(entry["model"])
            models.append(entry)
    except (Exception, SystemExit) as exc:
        return [], "读取模型列表失败：%s" % _detail(exc)
    return models, ""


def _can_register(record):
    return bool(record.accepts == "directory"
                and callable(getattr(record.instance, "register_model", None)))


def _record_entry(record, models, error=""):
    return {
        "id": record.id,
        "name": record.name,
        "version": record.version,
        "description": record.description,
        "accepts": record.accepts,
        "can_register": _can_register(record),
        "error": error,
        "models_count": len(models),
    }


def _unique_error_id(directory_name, used):
    """损坏/重复的目录没有可用的 manifest id 时，用目录名并确保不撞车。"""
    base = directory_name or "adapter"
    candidate = base
    index = 2
    while candidate in used:
        candidate = "%s-%d" % (base, index)
        index += 1
    used.add(candidate)
    return candidate


def _broken_entry(directory, raw, error, used):
    """为没加载成功的适配器目录生成一条带 error 的摘要，id 用目录名。"""
    data = raw if isinstance(raw, dict) else {}
    adapter_id = _unique_error_id(directory.name, used)
    name = data.get("name")
    name = name.strip() if isinstance(name, str) and name.strip() else adapter_id
    version = data.get("version")
    description = data.get("description")
    accepts = data.get("accepts")
    return {
        "id": adapter_id,
        "name": name,
        "version": version.strip() if isinstance(version, str) else "",
        "description": description.strip() if isinstance(description, str) else "",
        "accepts": accepts.strip() if isinstance(accepts, str) else "",
        "can_register": False,
        "error": error,
        "models_count": 0,
    }


# ---------------------------------------------------------------------------
# 扫描（发现新适配器、复用已实例化适配器）
# ---------------------------------------------------------------------------
def _adapter_directories(root):
    """列出根目录下的直接子目录（排序保证结果稳定）；读不到就返回空。"""
    try:
        children = list(os.scandir(root))
    except OSError:
        return []
    directories = []
    for child in children:
        try:
            if child.is_dir():
                directories.append(Path(child.path))
        except OSError:
            continue
    directories.sort(key=lambda item: item.name)
    return directories


def _unload_record(record):
    """调用适配器的可选 unload()；任何异常都吞掉。"""
    fn = getattr(record.instance, "unload", None)
    if not callable(fn):
        return
    try:
        fn()
    except (Exception, SystemExit):
        pass


def _unload_id_locked(adapter_id):
    _needs_unload.discard(adapter_id)
    record = _instances.get(adapter_id)
    if record is not None:
        _unload_record(record)


def _scan_locked():
    """扫描实现；调用方必须已经持有 _LOCK。"""
    root = _adapter_root()
    directories = _adapter_directories(root)
    previous = dict(_instances)
    active = {}
    adapter_entries = []
    model_entries = []
    errors = {}
    used_ids = set()

    for directory in directories:
        try:
            raw = _read_manifest(directory)
        except _SetupError as exc:
            entry = _broken_entry(directory, None, str(exc), used_ids)
            adapter_entries.append(entry)
            errors[entry["id"]] = str(exc)
            continue
        except Exception as exc:  # 防御：manifest 读取阶段不允许拖垮整个 scan
            message = "读取 adapter.json 失败：%s" % _detail(exc)
            entry = _broken_entry(directory, None, message, used_ids)
            adapter_entries.append(entry)
            errors[entry["id"]] = message
            continue
        if raw is None:
            # 没有 adapter.json 的目录不是适配器（README/缓存/资源目录等），直接忽略。
            continue

        try:
            manifest = _parse_manifest(raw, directory)
        except _SetupError as exc:
            message = str(exc)
            entry = _broken_entry(directory, raw, message, used_ids)
            adapter_entries.append(entry)
            errors[entry["id"]] = message
            raw_id = raw.get("id") if isinstance(raw, dict) else None
            if isinstance(raw_id, str) and raw_id:
                errors[raw_id] = message
            continue
        except Exception as exc:  # 防御：manifest 校验阶段的意外也不外溢
            message = "校验 adapter.json 失败：%s" % _detail(exc)
            entry = _broken_entry(directory, raw, message, used_ids)
            adapter_entries.append(entry)
            errors[entry["id"]] = message
            continue

        adapter_id = manifest["id"]
        directory_resolved = directory.resolve()
        cached = previous.get(adapter_id)

        if adapter_id in active or (cached is not None and cached.directory != directory_resolved):
            # 重复 id：按目录名排序，先到者（或已实例化的那个）胜出；后来者记 error。
            message = "适配器 id「%s」与已发现的适配器重复，已忽略此目录。" % adapter_id
            entry = _broken_entry(directory, raw, message, used_ids)
            adapter_entries.append(entry)
            errors[entry["id"]] = message
            errors.setdefault(adapter_id, message)
            continue

        if cached is not None:
            # 已实例化：复用实例（不重新 import、保留内部状态），但 manifest 的
            # 元数据/能力/legacy 规则可以随磁盘更新。
            record = cached
            record.name = manifest["name"]
            record.version = manifest["version"]
            record.description = manifest["description"]
            record.accepts = manifest["accepts"]
            record.capabilities = manifest["capabilities"]
            record.entry_path = manifest["entry_path"]
            errors.pop(adapter_id, None)
        else:
            try:
                record = _load_adapter(directory, raw)
            except _SetupError as exc:
                message = str(exc)
                entry = _broken_entry(directory, raw, message, used_ids)
                adapter_entries.append(entry)
                errors[entry["id"]] = message
                errors[adapter_id] = message
                continue
            except Exception as exc:  # 防御：单适配器初始化异常不外溢
                message = "初始化适配器失败：%s" % _detail(exc)
                entry = _broken_entry(directory, raw, message, used_ids)
                adapter_entries.append(entry)
                errors[entry["id"]] = message
                errors[adapter_id] = message
                continue

        used_ids.add(adapter_id)
        active[adapter_id] = record
        models, list_error = _read_models(record)
        adapter_entries.append(_record_entry(record, models, list_error))
        model_entries.extend(models)
        if list_error:
            errors[adapter_id] = list_error
        else:
            errors.pop(adapter_id, None)

    # 本轮没再出现的旧实例：卸载并丢弃，避免返回已卸载适配器的模型。
    for adapter_id, record in previous.items():
        if adapter_id not in active:
            _unload_record(record)
            _needs_unload.discard(adapter_id)
            _forget_module(record)

    _instances.clear()
    _instances.update(active)
    _needs_unload.intersection_update(active.keys())
    _last_errors.clear()
    _last_errors.update(errors)
    # workspace_default 的模型排在最前，便于界面默认选中。
    model_entries.sort(key=lambda item: 0 if item.get("workspace_default") else 1)
    return {"adapters": adapter_entries, "models": model_entries}


def scan():
    """扫描适配器目录，返回 ``{"adapters": [...], "models": [...]}``。

    目录不存在/为空时返回两个空列表；单个适配器出错只体现在其 error 字段。
    已实例化的适配器会复用原实例（不重新 import），新出现的适配器会被加载。
    """
    with _LOCK:
        return _scan_locked()


def legacy_rules():
    """返回适配器 manifest ``legacy`` 里声明的旧配置迁移规则。

    直接读取适配器目录的 manifest（不 import 适配器代码，也不要求适配器入口
    能加载），因此配置层可以安全地懒调用。每项：``{adapter_id, base_urls,
    model, drop_options, max_tokens_max, max_tokens_reset}``（清洗后的独立
    副本，按目录名排序、同 id 首个胜出）。没有有效 ``base_urls`` 的规则不
    返回；单个损坏 manifest/非法字段不影响其它规则。核心不内置任何旧地址。
    """
    # 只读磁盘上的 manifest（不 import 适配器、不碰内存实例），无需拿管理器锁；
    # 这样配置读取/保存不会被一次很长的适配器推理（chat 持锁）阻塞。
    rules = []
    seen = set()
    for directory in _adapter_directories(_adapter_root()):
        try:
            raw = _read_manifest(directory)
            if raw is None:
                continue
            fields = _parse_manifest(raw, directory)
        except _SetupError:
            continue
        except Exception:
            continue
        adapter_id = fields["id"]
        if adapter_id in seen:
            continue
        seen.add(adapter_id)
        legacy = fields.get("legacy")
        if not isinstance(legacy, dict):
            continue
        rule = {"adapter_id": adapter_id}
        rule.update(legacy)
        rules.append(_copy_legacy_rule(rule))
    return rules


# ---------------------------------------------------------------------------
# 按需查找适配器（未先 scan 时自动发现一次）
# ---------------------------------------------------------------------------
def _ensure_adapter_locked(adapter_id):
    record = _instances.get(adapter_id)
    if record is not None:
        return record
    # 允许调用方不先 scan（例如直接激活一个已安装的适配器）：自动扫一次。
    try:
        _scan_locked()
    except Exception as exc:
        raise AdapterError("扫描外挂适配器失败：%s" % _detail(exc)) from exc
    record = _instances.get(adapter_id)
    if record is not None:
        return record
    error = _last_errors.get(adapter_id)
    if error:
        raise AdapterError("外挂适配器「%s」不可用：%s" % (adapter_id, error))
    raise AdapterError("找不到外挂适配器「%s」，请确认已安装并重新扫描。" % adapter_id)


# ---------------------------------------------------------------------------
# 公开 API：注册目录 / 加载 / 对话 / 列模型 / 卸载
# ---------------------------------------------------------------------------
def register(adapter_id, path):
    """调用适配器的 register_model(path) 注册本地模型目录。

    永不抛异常：成功返回 ``{"ok": True, "model": model_entry}``，
    失败返回 ``{"ok": False, "error": 中文说明}``。
    """
    try:
        if not isinstance(adapter_id, str) or not adapter_id.strip():
            return {"ok": False, "error": "缺少适配器 id。"}
        adapter_id = adapter_id.strip()
        if not _ADAPTER_ID.fullmatch(adapter_id):
            return {"ok": False, "error": "适配器 id 格式不对。"}
        if not isinstance(path, str) or not path.strip():
            return {"ok": False, "error": "缺少模型目录路径。"}
        path = path.strip()
        # 先做纯字符串判断，避免对 UNC/设备路径做 isdir() 时触发网络或设备访问。
        if path.startswith(("\\\\", "//", "\\?\\", "\\\\.\\")):
            return {"ok": False, "error": "模型目录不能是网络共享或设备路径。"}
        if not os.path.isabs(path):
            return {"ok": False, "error": "模型目录必须填写绝对路径。"}
        if not os.path.isdir(path):
            return {"ok": False, "error": "模型目录不存在或不是文件夹：%s" % path}

        with _LOCK:
            try:
                record = _ensure_adapter_locked(adapter_id)
            except AdapterError as exc:
                return {"ok": False, "error": "添加模型目录失败：%s" % exc}
            if record.accepts != "directory":
                return {"ok": False, "error": "该外挂适配器不支持添加模型目录。"}
            fn = getattr(record.instance, "register_model", None)
            if not callable(fn):
                return {"ok": False, "error": "该外挂适配器不支持添加模型目录。"}
            try:
                raw_model = fn(path)
            except (Exception, SystemExit) as exc:
                return {"ok": False, "error": "添加模型目录失败：%s" % _detail(exc)}
            entry = _model_entry(record.id, raw_model, record.description)
            if entry is None:
                return {"ok": False, "error": "适配器返回的模型描述不完整，缺少模型 id。"}
            return {"ok": True, "model": entry}
    except Exception as exc:  # 兜底：任何意外都走 ok:false，不让接口 500
        return {"ok": False, "error": "添加模型目录失败：%s" % _detail(exc)}


def load(base_url, model):
    """加载指定适配器的模型；切换到另一个适配器前先卸载其它适配器。

    成功返回适配器 load_model() 的返回值（dict 或 None）；失败抛 AdapterError。
    """
    adapter_id = base_id(base_url)
    if adapter_id is None:
        raise AdapterError("外挂适配器地址格式不对，应为 adapter://<适配器 id>。")
    if not isinstance(model, str) or not model.strip():
        raise AdapterError("没有指定要加载的模型。")
    model = model.strip()
    with _LOCK:
        record = _ensure_adapter_locked(adapter_id)
        fn = getattr(record.instance, "load_model", None)
        if not callable(fn):
            raise AdapterError("外挂适配器「%s」没有实现 load_model()。" % adapter_id)
        # 切到另一个适配器前先释放其它适配器持有的模型/显存。
        for other_id in [item for item in list(_needs_unload) if item != adapter_id]:
            _unload_id_locked(other_id)
        # 先登记再加载：即使加载中途失败，后续 unload_all 也会尝试清理半成品。
        _needs_unload.add(adapter_id)
        try:
            return fn(model)
        except (Exception, SystemExit) as exc:
            raise AdapterError("外挂适配器「%s」加载模型「%s」失败：%s"
                               % (adapter_id, model, _detail(exc))) from exc


def models_for(base_url):
    """返回指定适配器当前的模型 id 列表（保持适配器给出的顺序）。"""
    adapter_id = base_id(base_url)
    if adapter_id is None:
        raise AdapterError("外挂适配器地址格式不对，应为 adapter://<适配器 id>。")
    with _LOCK:
        record = _ensure_adapter_locked(adapter_id)
        models, error = _read_models(record)
    if error:
        raise AdapterError("外挂适配器「%s」%s" % (adapter_id, error))
    return [item["model"] for item in models]


def capabilities(base_url, model=None):
    """返回合法 adapter 的生成能力（manifest capabilities 清洗后）；否则 None。

    只对 ``adapter://<合法 id>`` 生效；未 scan 时自动发现一次。找不到适配器
    或扫描失败返回 None（generation 会回退到通用能力），不抛异常。
    ``model`` 预留给将来的按模型能力，当前一个适配器共用一份 capabilities。
    """
    adapter_id = base_id(base_url)
    if adapter_id is None:
        return None
    with _LOCK:
        try:
            record = _ensure_adapter_locked(adapter_id)
        except AdapterError:
            return None
        return _copy_capabilities(record.capabilities)


def chat(base_url, model, system, user_text, image_data_url, params=None, timeout=_DEFAULT_TIMEOUT):
    """通过适配器推理，返回纯文本；空结果或任何异常都转成 AdapterError。

    request 只包含协议约定的字段（不含 API Key）：
    ``system``、``user_text``、``image_data_url``、``max_tokens``、
    ``temperature``、``timeout``。
    """
    adapter_id = base_id(base_url)
    if adapter_id is None:
        raise AdapterError("外挂适配器地址格式不对，应为 adapter://<适配器 id>。")
    if not isinstance(model, str) or not model.strip():
        raise AdapterError("没有指定要调用的模型。")
    model = model.strip()
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise AdapterError("外挂适配器调用参数格式不对。")

    max_tokens = params.get("max_tokens", _DEFAULT_MAX_TOKENS)
    if isinstance(max_tokens, bool):
        max_tokens = _DEFAULT_MAX_TOKENS
    try:
        max_tokens = int(max_tokens)
    except (TypeError, ValueError, OverflowError):
        max_tokens = _DEFAULT_MAX_TOKENS

    temperature = params.get("temperature", _DEFAULT_TEMPERATURE)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        temperature = _DEFAULT_TEMPERATURE
    try:
        temperature = float(temperature)
    except (TypeError, ValueError, OverflowError):
        temperature = _DEFAULT_TEMPERATURE

    try:
        timeout_number = float(timeout)
    except (TypeError, ValueError, OverflowError):
        timeout_number = _DEFAULT_TIMEOUT
    if not math.isfinite(timeout_number) or timeout_number <= 0:
        timeout_number = _DEFAULT_TIMEOUT
    # 协议里的 request.timeout 是整数秒；不足 1 秒的正数按 1 秒处理。
    timeout_value = max(1, int(timeout_number))

    request = {
        "system": system if isinstance(system, str) else ("" if system is None else str(system)),
        "user_text": user_text if isinstance(user_text, str) else ("" if user_text is None else str(user_text)),
        "image_data_url": image_data_url if isinstance(image_data_url, str) else "",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "timeout": timeout_value,
    }

    with _LOCK:
        record = _ensure_adapter_locked(adapter_id)
        fn = getattr(record.instance, "chat", None)
        if not callable(fn):
            raise AdapterError("外挂适配器「%s」没有实现 chat()。" % adapter_id)
        # 适配器可能在 chat 内自动加载模型；先释放其它适配器，避免同时占用显存。
        for other_id in [item for item in list(_needs_unload) if item != adapter_id]:
            _unload_id_locked(other_id)
        # 适配器可能在 chat 内部自动加载模型（协议允许）；登记后 unload_all/切换
        # 才能释放它。加载前登记，失败时的半成品也会在后续 unload 时被清理。
        _needs_unload.add(adapter_id)
        try:
            result = fn(model, request)
        except (Exception, SystemExit) as exc:
            raise AdapterError("外挂适配器「%s」调用模型「%s」失败：%s"
                               % (adapter_id, model, _detail(exc))) from exc

    if not isinstance(result, str):
        raise AdapterError("外挂适配器「%s」没有返回文本。" % adapter_id)
    if not result.strip():
        raise AdapterError("外挂适配器「%s」返回了空内容。" % adapter_id)
    return result


def unload_all():
    """卸载所有可能持有模型的适配器（load 过或 chat 自动加载过）；异常都吞掉。"""
    try:
        with _LOCK:
            for adapter_id in list(_needs_unload):
                _unload_id_locked(adapter_id)
            _needs_unload.clear()
    except Exception:
        pass


def reset():
    """清空已实例化的适配器与缓存（测试用；不调用适配器的 unload）。"""
    with _LOCK:
        for record in _instances.values():
            _forget_module(record)
        _instances.clear()
        _needs_unload.clear()
        _last_errors.clear()
