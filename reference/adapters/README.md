# 外挂模型适配器协议（protocol 1）

本目录用于安装「外挂模型适配器」：把不在核心代码里的本机模型（例如本地 Hugging Face
视觉模型目录）接入看图反推提示词的「本机模型」槽位。核心运行时在
`app/adapters.py`，它只认识本文件描述的协议，不内置任何具体模型架构；具体适配器的
实现放在 `adapters/<id>/` 下。

> ## ⚠️ 安全警告（先读）
>
> **适配器是运行在本应用进程内的 Python 代码，安装一个适配器等同于在本机执行它。**
>
> - 只安装你信任、且已经审阅过源码的适配器目录；不要从界面、聊天窗口或不可信链接
>   下载/安装适配器，应用也不会通过网络分发或自动下载适配器。
> - 适配器与应用拥有相同的系统权限：它可以读写你的文件、访问环境变量与网络、调用任意
>   本机程序。协议里的 manifest 校验、超时和错误隔离**不是沙箱**，不能阻止恶意代码。
> - `adapters/` 目录只应让可信的本机用户可写；不要运行别人发给你的现成适配器包。
> - 适配器的错误文本会显示在界面上。适配器作者不要把 API Key、令牌、图片内容等敏感信息
>   写进异常信息；核心会把异常压成一行并截断，但不会替你脱敏。
> - 适配器可以读取传给它的图片 data URL。只使用你信任的适配器处理私人图片。
> - `hf_vision` 只登记本地目录、离线加载，并禁用 `trust_remote_code`；但 `.bin` 权重是
>   pickle 格式，加载时可能执行代码，请只登记来源可信的模型目录，优先使用
>   `.safetensors` 权重。详见 [`hf_vision/README.md`](hf_vision/README.md)。

---

## 1. 目录结构与安装

```
img2prompt/
├─ adapters/                    ← 默认扫描根目录（可用 I2P_ADAPTER_DIR 覆盖）
│  ├─ README.md                 ← 本协议文档（没有 adapter.json，不会被当作适配器）
│  ├─ qwen35/                   ← 完全自包含的 Qwen3.5-2B 外挂模块（原内置 Qwen 彻底抽离）
│  │  ├─ adapter.json / adapter.py / README.md
│  │  ├─ smoke.py / verify_model_hashes.py
│  │  ├─ Qwen3.5-2B/            ← 模型权重/分词器/处理器（约 4.26 GiB）
│  │  └─ Qwen3.5-2B.sha256.json
│  ├─ hf_vision/                ← 参考适配器：Hugging Face 视觉模型目录；可登记模型目录
│  │  ├─ adapter.json
│  │  ├─ adapter.py
│  │  ├─ README.md
│  │  └─ smoke.py               ← 可选的手动真机 smoke（不参与 unittest）
│  └─ <id>/                     ← 可自行安装其它可信适配器
├─ tests/test_adapters.py       ← 核心协议/扫描/路由测试
├─ tests/test_hf_adapter.py     ← hf_vision 的离线注册测试
├─ tests/test_qwen35_adapter.py ← qwen35 的离线测试
└─ tests/test_adapter_legacy.py ← 核心：manifest legacy 通用迁移/空 local 兜底（fake 适配器）
```

安装步骤：

1. 把适配器文件夹放进仓库的 `adapters/<id>/`（或 `I2P_ADAPTER_DIR` 指向的目录），
   其中必须有 `adapter.json`；不需要 `pip install`，也**没有**界面联网安装入口。
2. 在应用「设置 → 本机模型 → 重新扫描」或重新打开设置时，`/api/scan_local` 会重新扫描
   适配器目录并实例化新适配器；已实例化的适配器会被复用，不会重新 import。
3. 支持「添加模型目录」的适配器（manifest `accepts: "directory"`）会在设置页显示
   「选择模型目录…」入口。选定目录后自动登记并尝试启用（`load_model`）。
4. 适配器目录被删除后，下次扫描会卸载并丢弃它的实例；已加载的模型一般会在切换模型
   或切换适配器时卸载（见第 4 节）。

实现只需要 Python 标准库即可被扫描；是否依赖第三方库由适配器自己在需要时惰性导入。

---

## 2. manifest：`adapter.json`

UTF-8 JSON 对象。`hf_vision` 的实际 manifest：

```json
{
  "protocol": 1,
  "id": "hf_vision",
  "name": "Hugging Face 视觉模型适配器",
  "version": "0.1.0",
  "description": "登记本地 Hugging Face 视觉语言模型目录，使用 AutoProcessor + AutoModelForImageTextToText 离线加载并完成图片对话。",
  "entry": "adapter.py",
  "accepts": "directory"
}
```

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `protocol` | 是 | 必须是整数 `1`（`type(x) is int`，不是字符串/浮点）。 |
| `id` | 是 | 小写字母开头，2–32 位，只含 `a-z`、`0-9`、`_`、`-`（正则 `[a-z][a-z0-9_-]{1,31}`）。**请与目录名保持一致**；重复 id 时已实例化的适配器优先，否则按目录名排序先到者胜出，其余目录会显示错误。 |
| `name` | 建议 | 界面显示名；缺省回退为 `id`。 |
| `version` | 建议 | 版本字符串，例如 `0.1.0`。 |
| `description` | 建议 | 适配器说明；模型没有 `description` 时也会用它兜底。 |
| `entry` | 否 | 入口文件，默认 `adapter.py`。必须是相对路径，解析后必须仍位于该适配器目录内；不能是绝对路径或指向目录外的符号链接。 |
| `accepts` | 否 | 当前只识别 `"directory"`：表示支持「添加模型目录」。仅当它为 `"directory"` **且**实例实现了 `register_model` 时，扫描结果里的 `can_register` 才为 `true`。 |
| `capabilities` | 否 | 生成参数能力，缺省为 `{"thinking": [], "temperature": true, "temperature_max": 2, "max_tokens": true, "max_tokens_max": 32768}`；核心会白名单清洗并 merge。`qwen35` 用它声明 `max_tokens_max: 4096`。当前按 adapter 共享，`/api/model-options` 与 `generation.validate_options` 都读取它。 |
| `legacy` | 否 | 适配器自声明的旧地址迁移规则，核心不硬编码任何模型名。字段：`base_urls`（旧 local 地址列表，去空白/尾 `/`）、`model`（可选，旧 Qwen 等模型名）、`drop_options`（仅 `thinking`/`temperature`/`max_tokens`）、`max_tokens_max`、`max_tokens_reset`。配置 load/save/public_view 时由 `app/adapters.py:legacy_rules()` 通用应用；未安装该适配器时不迁移。 |

manifest 无法读取/不合法、入口导入失败或 `Adapter(context)` 抛错，都会只让该适配器条目
带上 `error` 文本，不会拖垮其它适配器或整个扫描。

**qwen35 manifest 示例（随仓库提供，自包含）**：`id: "qwen35"`、`name: "Qwen3.5-2B 外挂适配器"`、`entry: "adapter.py"`、不设 `accepts`（`can_register=false`，不出现在「添加模型目录」选择器）、`capabilities: {"thinking": [], "temperature": true, "temperature_max": 2, "max_tokens": true, "max_tokens_max": 4096}`，并含：
```json
"legacy": {
  "base_urls": ["workspace://qwen3.5-2b"],
  "model": "Qwen3.5-2B",
  "drop_options": ["thinking"],
  "max_tokens_max": 4096,
  "max_tokens_reset": 1200
}
```
它的 `list_models()` 在 `context.adapter_dir/Qwen3.5-2B` 完整时返回模型 `id:"Qwen3.5-2B"`、`description:"Qwen3.5-2B 外挂适配器模型 · 本机运行"`、`workspace_default:true`；模型/清单/工具均在 `adapters/qwen35/` 内，不写状态文件、不登记目录。**核心默认 local 为空**；已保存旧 `workspace://` 配置由 `legacy` 规则迁移，首次启动由启动页候选或后端空 local 兜底选中该模型。

---

## 3. 入口与 `Adapter` 接口

入口文件（默认 `adapter.py`）在模块顶层必须暴露 `class Adapter`。核心会用
`importlib.util.spec_from_file_location` 加载它，并用一个 `context` 对象实例化：

```python
class Adapter:
    def __init__(self, context): ...
```

### 3.1 `context`

`context` 是一个 `types.SimpleNamespace`，属性如下：

| 属性 | 类型 | 说明 |
| --- | --- | --- |
| `id` | `str` | manifest 里的适配器 id，例如 `"hf_vision"`。 |
| `state_dir` | `pathlib.Path` | 该适配器专属的状态目录，**初始化前已创建**。默认 `<状态根>/<id>`。可以在这里持久化自己的登记信息（`hf_vision` 写 `models.json`）。 |
| `workspace_dir` | `pathlib.Path` | 仓库根目录（`app/` 的上一级），即 `D:\img2prompt` 这类路径。 |
| `python` | `str` | 当前后端 Python 解释器路径（`sys.executable`，桌面启动器优先使用 `.venv-qwen`）。 |
| `adapter_dir` | `pathlib.Path` | 该适配器目录的绝对路径；**自包含适配器应把模型/清单/工具放这里**（qwen35 读 `adapter_dir/Qwen3.5-2B`）。代码里 `adapter_dir` 始终提供；为兼容旧文档，`workspace_dir` 仍保留但只作仓库根参考，不要用它存放模型资产。 |

状态根默认值：Windows 为 `%LOCALAPPDATA%\img2prompt\adapters`（没有 `LOCALAPPDATA` 时用
`~/.img2prompt/adapters`），其它系统为 `~/.img2prompt/adapters`；可用环境变量
`I2P_ADAPTER_STATE_DIR` 覆盖。适配器根目录可用 `I2P_ADAPTER_DIR` 覆盖。这些环境变量在
每次扫描/调用时读取，测试可动态设置。

### 3.2 方法一览

所有方法都是**同步**的（后端会用锁串行调用）；抛出的异常会被收口成 `AdapterError`，
消息会截断到约 500 字符后显示。**异常请使用中文说明，不含密钥、堆栈或无关的长文本。**

| 方法 | 必需 | 说明 |
| --- | --- | --- |
| `list_models() -> list[dict]` | 是 | 列出当前可用模型。每项至少含 `id`（非空 str）与 `name`（str）；可选 `description`、`architecture`、`size_mb`（数值 ≥ 0）。核心忽略其它字段。见下。 |
| `register_model(path: str) -> dict` | 可选 | 登记一个本地模型目录；仅当 `accepts == "directory"` 时会暴露入口。成功返回与 `list_models()` 同结构的模型 dict；失败抛中文异常。同一路径重复调用应幂等。 |
| `load_model(model_id: str) -> dict \| None` | 是 | 加载并缓存模型；返回信息字典（如 `{model, processor, device, dtype, ...}`）。核心只在内部透传这个返回值，**不会序列化给界面**，所以可以放模型/处理器对象。失败抛中文异常。 |
| `chat(model_id: str, request: dict) -> str` | 是 | 用模型处理「一张图 + 文本」；返回**纯文本**（不能为空或纯空白）。失败抛中文异常。 |
| `unload() -> None` | 可选 | 释放模型与显存；必须幂等；抛出的异常会被核心吞掉。 |

核心对 `list_models()` 结果的处理（`app/adapters.py`）：

- 返回的不是 `list` → 记 `error`，`models_count = 0`；
- 条目不是 dict 或没有非空 `id` → 跳过；同一适配器内重复 `id` 只保留第一个；
- 转发给界面/配置的模型条目固定为：

  ```json
  {
    "model": "qwen3.5-2b",
    "name": "Qwen3.5-2B",
    "base_url": "adapter://hf_vision",
    "description": "…",
    "adapter": "hf_vision",
    "size_mb": 4359.5,
    "architecture": "Qwen3_5ForConditionalGeneration",
    "workspace_default": true
  }
  ```

  `base_url` 固定为 `adapter://<id>`；`size_mb`、`architecture` 只在类型合法时出现；
  `workspace_default: true` 必须由适配器显式返回，核心只在值严格为 `true` 时保留，并将该类模型排在扫描结果/适配器模型最前（用于 qwen35 默认选中）。**模型 `id` 是独立字段，绝不拼接到 URL 里。**
- 每次 `/api/scan_local` 都会调用 `list_models()`。它应当只读内存/状态文件，不要做重扫描
  或加载模型；`hf_vision` 只读 `models.json` 并对每条记录做一次 `is_dir()` 检查。
- `list_models()` 抛异常只影响该适配器的 `error` 字段，下次扫描会重试。

`register_model(path)` 的约定：

- 核心在调用前已做基础校验：`adapter_id`、`path` 为非空字符串，`path` 是 `os.path.isabs`
  的绝对路径且 `os.path.isdir` 为真。适配器仍应自己做完整校验（UNC/设备路径、
  `config.json`、权重、tokenizer/processor 等）并给出具体中文错误。
- 抛错 → 接口返回 `{"ok": false, "error": "添加模型目录失败：…"}`；成功 →
  `{"ok": true, "model": {…模型条目…}}`。不会抛 500。
- 设置页会在登记成功后自动填入 `base_url` 与 `model` 并尝试保存/启用；若自动启用失败，
  模型仍已登记，可以稍后手动选中重试。

`load_model(model_id)` 的约定：

- 返回值在 `adapters.load()` → `llm.prepare_local_model()` 链路中被忽略，**不会进 JSON**；
  可以是任意对象。`None` 也允许。
- 同一时间只应有一个模型占用显存；切换模型时先释放旧模型、再加载新模型。
- 失败会抛 `AdapterError("外挂适配器「…」加载模型「…」失败：<你的中文说明>")`；
  激活接口不会保存失败的配置。

`chat(model_id, request)` 的请求字段（核心只构造这些键，不含 API Key）：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `system` | `str` | 系统提示词；可能是空串。 |
| `user_text` | `str` | 用户文本指令；可能是空串。 |
| `image_data_url` | `str` | 图片 data URL，形如 `data:image/png;base64,...`。 |
| `max_tokens` | `int` | 最大输出 token；核心默认 1200，调用方配置可能更大。 |
| `temperature` | `float` | 采样温度；核心默认 0.4，`0` 表示贪心。 |
| `timeout` | `int` | 秒；核心默认 240（`llm.chat_vision` → `adapters.chat`）。 |

返回值必须是**非空字符串**；核心会拒绝非 `str` 或纯空白结果并报错。建议返回去掉思考标签
和首尾空白的纯文本。`chat` 可以在模型尚未加载时自行加载（`hf_vision` 就是这样做的）；
正常流程里 `/api/activate-model` 已经先调用了 `load_model`。

---

## 4. `adapter://` 地址、扫描与调用流程

### 4.1 `adapter://` 规则

- `base_url` **只能**是 `adapter://<适配器 id>`，例如 `adapter://hf_vision`。
  末尾多余的 `/` 会被剥掉；`base_id()` 使用与 manifest 相同的 id 正则。
- **模型 ID 不是 URL 的一部分。** 模型由 `(base_url, model)` 这一对值确定，
  `model` 就是 `list_models()` 返回的 `id`（例如 `qwen3.5-2b`），原样作为 JSON 字符串
  传给 `load_model(model_id)` / `chat(model_id, request)`，不做 URL 编码。
- 以下写法**不合法**，会被拒绝：
  `adapter://hf_vision/qwen3.5-2b`（带路径）、`adapter://hf_vision#qwen3.5-2b`（片段）、
  `adapter://hf_vision?model=...`（查询串）。
- 模型 ID 允许点号、短横等可读字符；`hf_vision` 生成的 ID 保证不含空白与路径分隔符。

在配置/界面里的等价表示：

```json
{
  "provider": "local",
  "local": {
    "base_url": "adapter://hf_vision",
    "model": "qwen3.5-2b"
  }
}
```

### 4.2 扫描流程（`POST /api/scan_local`）

1. 后端先做原有的本机模型扫描，再调用 `adapters.scan()`。
2. `scan()` 遍历适配器根目录的直接子目录（按名称排序），只处理含 `adapter.json` 的目录；
   没有 manifest 的目录（如本 README）直接忽略。
3. 校验 manifest → 创建 `context.state_dir` → 动态导入入口 → 实例化 `Adapter`。
   已实例化的适配器直接复用原实例（保留其内存状态，不重新 import）。
4. 对每个可用实例调用 `list_models()`，把返回项转成统一模型结构并收集到适配器
   `models`；同时收集每个适配器的摘要。`/api/scan_local` 会把 `workspace_default: true`
   的适配器模型（目前只有 qwen35 的 Qwen3.5-2B）置顶，随后是原有本机模型，最后是其它
   适配器模型。
5. `/api/scan_local` 的返回结构（`adapters.scan()` 本身的返回值只含 `adapters` 与
   适配器 `models`，不含原有的本机模型字段）：

   ```json
   {
     "models": [ /* 原有本机模型 + 适配器模型统一结构 */ ],
     "adapters": [
       {
         "id": "hf_vision",
         "name": "Hugging Face 视觉模型适配器",
         "version": "0.1.0",
         "description": "…",
         "accepts": "directory",
         "can_register": true,
         "error": "",
         "models_count": 1
       }
     ]
   }
   ```

   `adapters[]` 的键恰好是上面这些；`error` 为空串表示正常。`models_count` 是本次
   `list_models()` 成功返回并转发的条目数。`/api/scan_local` 的完整响应还会包含原有的
   本机扫描字段（`models` 中 `workspace_default` 模型置顶，其余适配器模型排在原有本机模型之后）。
   启动页也消费该响应：`#startupLocalModel` 列出 `models`（优先已保存匹配 → `workspace_default` → 唯一/第一个），点击本机时把所选 `local:{base_url, model}` 发给 `/api/activate-model`。
6. 本轮不再出现的旧适配器会被卸载并丢弃实例；之前出错但本轮恢复的适配器，`error`
   会清空。单个适配器损坏/抛错不影响其它适配器，`/api/scan_local` 仍返回 200。

注意：`scan()` 每次都会调用 `list_models()`；而核心的加载/推理/扫描用同一把全局锁
串行执行，所以一个很慢的 `list_models()` 或很长的 `chat()` 会推迟别的适配器操作。
`list_models()` 请保持快且稳定。

### 4.3 添加模型目录（`POST /api/adapters/register`）

```http
POST /api/adapters/register
Content-Type: application/json
X-Token: <现有的本地服务令牌>

{"adapter_id": "hf_vision", "path": "D:\\models\\Qwen3.5-2B"}
```

响应（HTTP 200，两种都是）：

```json
{"ok": true, "model": {"model": "qwen3.5-2b", "name": "Qwen3.5-2B", "base_url": "adapter://hf_vision", "description": "…", "adapter": "hf_vision", "size_mb": 4359.5, "architecture": "Qwen3_5ForConditionalGeneration"}}
```

```json
{"ok": false, "error": "添加模型目录失败：缺少模型权重：…"}
```

流程：核心校验 `adapter_id`/`path` 基础格式 → 找到适配器 → 确认 `accepts == "directory"`
→ 调 `register_model(path)` → 归一化返回的模型 → 返回 `ok`。错误信息里的前缀
「添加模型目录失败：」由核心拼接。

### 4.4 启用模型（`POST /api/activate-model`）

设置页保存本机模型时走原有 `/api/activate-model`，`provider` 为 `"local"`，且
`local.base_url = "adapter://hf_vision"`、`local.model = "<模型 id>"`：

1. 服务端调用 `adapters.load(base, model)`。
2. 管理器自动发现适配器（必要时先扫描），先卸载其它适配器持有的模型，再把该适配器记入
   已加载集合并调用 `load_model(model)`。
3. 成功后才把配置落盘并返回；失败返回 `{"ok": false, "error": "本机模型加载失败：…"}`，
   旧配置保持不变。
4. 切到其它外挂适配器 / 外部本机服务 / 云端服务时，服务端会调用
   `adapters.unload_all()` → 各适配器 `unload()`，释放显存。

**空 local 的默认选择**：核心默认 `local.base_url/model` 为空，不写死任何适配器。`/api/activate-model` 收到 `provider:"local"` 且 local 为空时，先 `adapters.scan()`：优先 `workspace_default` 模型，否则若只有 1 个适配器模型就选它；都没有则返回「还没有可用的本机模型…」且不落盘。选中后写入 `cur.local` 再走上面的 load/commit；非空 local 不会被覆盖。启动页有候选时则直接把所选 `local:{base_url, model}` 传入；无候选（scan 未完成/失败）时仍只发 provider，交给此兜底。

没有独立的 load/unload HTTP 路由；加载由激活模型触发，卸载由切换模型/适配器触发。

### 4.5 图片分析（`POST /api/analyze`）

1. 现有分析流程调用 `llm.chat_vision(...)`。
2. 当 `base_url` 是 `adapter://<id>` 时，`llm.chat_vision` 只允许本机槽位（不能当云端地址），
   校验并构造参数（`max_tokens`、`temperature` 来自 generation fields），再调
   `adapters.chat(base, model, system, user_text, image_data_url, params, timeout)`。
3. 管理器调用适配器的 `chat(model, request)`；异常统一转成
   `AdapterError("外挂适配器「…」调用模型「…」失败：…")`，空文本也会被视为错误。
4. 返回的纯文本继续走原有分析结果处理流程；适配器不会收到 API Key，核心也不会替它构造
   云端请求（适配器自身是否联网由实现决定——这也是为什么只装可信适配器）。

### 4.6 生命周期小结

| 事件 | 核心行为 |
| --- | --- |
| 扫描到新适配器 | 导入入口、`Adapter(context)`、`list_models()` |
| 已扫描的适配器再次扫描 | 复用实例，只重新调用 `list_models()` |
| 登记模型目录 | `register_model(path)` |
| 激活适配器模型 | 卸载其它适配器 → `load_model(model_id)` |
| 切换到另一个适配器的模型 | 管理器先对旧适配器 `unload()`，再 `load_model()` |
| 同一适配器内切换模型 | 适配器的 `load_model()` 先释放旧模型，再加载新模型 |
| 切到其它适配器 / HTTP / 云端模型 | `unload_all()` → `unload()`（管理器在加载下一个适配器前也会先卸载其它适配器） |
| 应用退出（进程结束） | 由操作系统回收；核心目前没有专门的退出清理钩子（需要确定释放时可在切换前显式调用 `adapters.unload_all()`） |
| 适配器目录从 `adapters/` 消失 | 下次扫描时 `unload()` 并丢弃实例 |
| 适配器或模型方法抛错 | 转成简短 `AdapterError` 文本显示；不影响其它适配器 |

> **协议当前限制（2026-12-26）**：manifest `capabilities.thinking` 已会进入
> `/api/model-options` 和参数校验，但核心发往适配器的 request 目前只透传
> `max_tokens`/`temperature`/`timeout`，**尚未透传思考档位**；在两个随附适配器都声明
> `thinking: []` 时无影响，其他适配器在核心补充透传前请不要声明非空 thinking。
> `capabilities.temperature=false` 也尚未用于省略 request 中的温度（适配器仍会收到
> 默认 0.4）；请暂按支持调温声明。适配器 `load` 失败时旧适配器模型已先释放，因此
> **`chat()` 必须支持在未加载时自动加载自己的模型**（`qwen35`、`hf_vision` 都如此），
> 否则切换失败后旧配置的下一次反推可能失败。

---

## 5. 最小示例：回声适配器

在 `adapters/echo/` 放两个文件即可（这是协议示例，不在本仓库默认安装）。
它不调用任何模型、不支持添加目录，只验证扫描与 `adapter://echo` 的 chat 链路。

`adapters/echo/adapter.json`：

```json
{
  "protocol": 1,
  "id": "echo",
  "name": "回声示例",
  "version": "0.1.0",
  "description": "不加载任何模型，只回显 user_text 的最小协议示例。",
  "entry": "adapter.py"
}
```

`adapters/echo/adapter.py`：

```python
# -*- coding: utf-8 -*-
"""最小外挂适配器：一个内置的 mock 模型，不调用真实模型。"""


class Adapter:
    def __init__(self, context):
        self.id = context.id
        self.state_dir = context.state_dir

    def list_models(self):
        return [{
            "id": "echo-1",
            "name": "回声示例",
            "description": "不加载任何模型，仅回显输入文本。",
            "architecture": "echo",
            "size_mb": 0.0,
        }]

    def load_model(self, model_id):
        if model_id != "echo-1":
            raise ValueError("未登记的模型：%s" % model_id)
        return {"model": None, "device": "none", "dtype": "none"}

    def chat(self, model_id, request):
        if model_id != "echo-1":
            raise ValueError("未登记的模型：%s" % model_id)
        # 真实适配器应校验/解码 request["image_data_url"] 并调用模型；
        # 这里只演示返回纯文本。
        return "回声：" + request.get("user_text", "")

    def unload(self):
        return None
```

重新扫描后，设置页的「外挂模型适配器」会列出「回声示例」；在配置里手动选择
`base_url = adapter://echo`、`model = echo-1` 并保存即可测试。因为没有
`accepts: "directory"`，它不会显示「选择模型目录…」。

需要「添加模型目录」时，在 manifest 加 `"accepts": "directory"` 并实现
`register_model(path)`，可参考 `hf_vision/adapter.py` 的状态持久化与校验写法。

---

## 6. 编写适配器的建议

- **导入期只依赖标准库**。扫描可能发生在没有推理依赖的轻量环境（`.venv`）里；把
  `torch`、模型框架等放进 `load_model()` / `chat()` 内部惰性导入。`hf_vision` 的单元测试
  会在子进程里拦截 `torch`/`transformers`/`PIL` 的导入来验证这一点。
- `list_models()` 只读状态文件/内存，不要每次扫描整个磁盘；`register_model()` 里才做
  文件系统校验与大小统计。
- 所有状态写 `context.state_dir`，用 UTF-8 与原子写（临时文件 + `os.replace`）；对损坏的
  状态文件要容错（`hf_vision` 会改名备份为 `models.json.corrupt-<时间>` 再当空列表）。
- 失败信息用中文、短而具体（缺哪个文件、哪种类型不支持、缺哪个依赖）；不要把 traceback、
  API Key、完整图片数据塞进异常。
- 用 `threading.RLock` 串行化 `load_model`/`chat`/`unload`；`chat()` 可在未加载时自动加载。
- 加载/登记前校验路径：只接受本机绝对路径，拒绝相对路径、UNC 与 Windows 设备路径。
- 不要修改模型目录；只读。不要用 `trust_remote_code=True` 加载陌生模型。
- 适配器 `id` 与目录名保持一致，避免重复 id 的歧义错误。

---

## 7. 测试与验证

轻量环境（没有 torch/transformers，只验证扫描、注册、持久化与拒绝逻辑）：

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_hf_adapter -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

真实模型加载与推理需要 `.venv-qwen`（torch + transformers 5.24.1 + Pillow）；见
[`hf_vision/README.md`](hf_vision/README.md) 的「真机 smoke」一节。桌面启动器会优先使用
`.venv-qwen` 启动后端；只用轻量 `.venv` 启动时，`hf_vision` 仍能登记和列出模型，但
`load_model` 会给出「缺少推理依赖」的中文错误。

`hf_vision` 的完整使用说明、支持架构、环境变量与已知限制见
[`hf_vision/README.md`](hf_vision/README.md)。
