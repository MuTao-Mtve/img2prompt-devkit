# qwen35：Qwen3.5-2B 随附适配器（完全自包含）

`qwen35` 是自包含的 `protocol 1` 外挂适配器：它把 **Qwen3.5-2B** 本机视觉
语言模型按统一协议交给核心加载和推理，并声明本模型的生成能力与旧配置迁移规则。
模型权重、SHA-256 清单、校验/smoke 工具与本说明全部位于本目录内，核心
`app/` 不包含任何 Qwen 专属默认值、模型路径或迁移分支。

> ⚠️ 安全提醒：适配器是运行在应用进程内的 Python 代码，安装/保留适配器等同于
> 在本机执行它。只使用你信任、已审阅过源码的适配器目录。通用协议、manifest 字段与
> `Adapter` 接口见 [`../README.md`](../README.md)。

## 文件

| 文件 | 作用 |
| --- | --- |
| `adapter.json` | manifest：`protocol: 1`、`id: qwen35`、`entry: adapter.py`、`capabilities`、`legacy`；**不设 `accepts`**。 |
| `adapter.py` | 入口：`list_models` / `load_model` / `chat` / `unload`；只依赖标准库，`torch` / `transformers` / Pillow 在加载或推理时才惰性导入。 |
| `Qwen3.5-2B/` | 模型目录（14 个文件）：权重分片约 **4.55 GB**（约 4.26 GiB），含 tokenizer、processor 配置等合计约 **4.57 GB**（约 4.26 GiB）。 |
| `Qwen3.5-2B.sha256.json` | 模型完整性清单：`model_dir: "Qwen3.5-2B"`，逐文件记录 `size` 与 `sha256`，全部为相对路径。 |
| `verify_model_hashes.py` | 生成或校验模型 SHA-256 清单。 |
| `smoke.py` | 可选的真机手动 smoke（经适配器注册表 / LLM 路由完成加载与推理）；不进入 unittest。 |
| `README.md` | 本文件。 |
| `../../tests/test_qwen35_adapter.py` | 离线单元测试（临时假模型，不加载真实权重/torch）。 |

状态：适配器不写状态文件；`context.state_dir` 仅为协议上下文，可忽略。
模型为 **随适配器分发的固定资产**，不联网下载、不做转换，也不支持在界面登记其它目录。

## 1. 安装与启用

1. 本适配器已随仓库位于 `adapters/qwen35/`。默认扫描根是仓库的 `adapters/`，也可用
   环境变量 `I2P_ADAPTER_DIR` 指向包含 `qwen35/` 的目录。
2. 不需要 `pip install`，没有联网安装入口。启动应用后打开「设置 → 本机模型 → 重新扫描」，
   `/api/scan_local` 会通过 `adapter.json` 发现它；默认本机连接为
   `adapter://qwen35` / `Qwen3.5-2B`。
3. 由于 manifest **不设 `accepts`**，设置页不会出现「添加模型目录…」入口，
   `can_register: false`；模型固定为 Qwen3.5-2B，不能登记其它模型目录或模型 id。
4. 模型目录必须完整；`list_models()` 只检查元数据与分片长度，不加载 torch、不读完整权重。
   目录缺失或不完整时该适配器仍可被扫描，但返回 0 个模型。

`list_models()` 返回的模型描述：

| 字段 | 值 |
| --- | --- |
| `id` | `Qwen3.5-2B` |
| `name` | `Qwen3.5-2B` |
| `description` | `Qwen3.5-2B 外挂适配器模型 · 本机运行`（界面展示依赖此文案） |
| `architecture` | `Qwen3_5ForConditionalGeneration` |
| `workspace_default` | `true`（扫描结果中排在最前，用于默认选中） |

manifest 自身的展示字段（适配器列表用）：`name: "Qwen3.5-2B 外挂适配器"`、
`description: "自包含的 Qwen3.5-2B 外挂模型适配器，提供本机视觉模型推理。"`。

## 2. 自包含的模型路径

`adapter.py` 从注入的 `context.adapter_dir` 定位自身资产，**不再读取
`context.workspace_dir` 查找模型**：

```python
model_dir     = context.adapter_dir / "Qwen3.5-2B"
manifest_path = context.adapter_dir / "Qwen3.5-2B.sha256.json"
```

- `adapter_dir` 由核心在实例化适配器时传入（适配器目录的绝对路径）。
- 若旧调用方没有传 `adapter_dir`，回退为 `Path(__file__).resolve().parent`，即本脚本所在目录。
- `context.workspace_dir` 仍可作为属性保留/读取，但与模型、清单定位无关；把整个
  `adapters/qwen35/` 目录搬走（连同 `Qwen3.5-2B/` 与清单）后，适配器仍能在新位置工作。
- 清单里的 `model_dir` 字段是相对目录名 `Qwen3.5-2B`，不写机器绝对路径；移动目录无需改清单。

## 3. manifest 的 `capabilities`

```json
"capabilities": {
  "thinking": [],
  "temperature": true,
  "temperature_max": 2,
  "max_tokens": true,
  "max_tokens_max": 4096
}
```

- **思考模式禁用**（`thinking: []`）：对话模板固定 `enable_thinking=False`；`chat()` 仍会清理
  `<think>…</think>` 并拒绝空输出。
- 温度范围 `0–2`，默认 `0.4`；`temperature = 0` 走贪心解码。
- 输出预算 `1–4096` token，默认 **1200**（`DEFAULT_MAX_TOKENS`）；超过 4096 的请求值在
  适配器内仍被截到 4096（manifest 是核心/界面校验的第一道）。
- 单次生成硬上限 **120 秒**（`LOCAL_MAX_TIME_SECONDS`），即使调用方超时设得更大也按 120 秒执行。
- 这些能力按适配器（`adapter://qwen35`）共享，不包含 `accepts`。

## 4. manifest 的 `legacy`（旧 `workspace://` 迁移规则）

从核心抽离前，旧版配置使用 `workspace://qwen3.5-2b`。现在旧地址的迁移规则由适配器
manifest 声明，核心读取 `legacy` 字段后**通用地**执行迁移（适配器自身不做迁移）：

```json
"legacy": {
  "base_urls": ["workspace://qwen3.5-2b"],
  "model": "Qwen3.5-2B",
  "drop_options": ["thinking"],
  "max_tokens_max": 4096,
  "max_tokens_reset": 1200
}
```

| 字段 | 含义 |
| --- | --- |
| `base_urls` | 旧地址列表；`local` 槽位和 `model_profiles` 的旧 key 命中任一地址时，迁到 `adapter://qwen35`。 |
| `model` | 旧地址对应的模型 id `Qwen3.5-2B`；迁移时保留/规范化该模型。 |
| `drop_options` | 旧 profile 中要移除的生成选项（`thinking`）。 |
| `max_tokens_max` | 旧 profile 的 `max_tokens` 超过此上限时按 `max_tokens_reset` 重置。 |
| `max_tokens_reset` | 超限后重置到的输出预算（1200）。 |

迁移是幂等的，显式的新 key 优先；`load()` 只在内存中迁移，`save()` 写新格式。
真实 `config.json` 若仍为旧格式，由核心在读取时按上述规则生效。

## 5. 校验模型完整性

模型清单覆盖 `Qwen3.5-2B/` 下全部 14 个文件的大小与 SHA-256。使用模型运行环境
（`.venv-qwen`）在仓库根目录执行：

```powershell
# 全量校验（约 4.5 GB 读取；通过退出码 0，失败 1）
.\.venv-qwen\Scripts\python.exe adapters\qwen35\verify_model_hashes.py

# JSON 输出
.\.venv-qwen\Scripts\python.exe adapters\qwen35\verify_model_hashes.py --json

# 仅在有意更新模型文件后重新生成清单（会改写 Qwen3.5-2B.sha256.json）
.\.venv-qwen\Scripts\python.exe adapters\qwen35\verify_model_hashes.py --write
```

`smoke.py --verify` 会把 `I2P_VERIFY_MODEL=1` 注入本次进程，在加载前用通用
`app.model_integrity.verify_directory` 校验同一清单；该环境变量对 `load_model()` 与
`chat()` 的自动加载路径都生效：

```powershell
.\.venv-qwen\Scripts\python.exe adapters\qwen35\smoke.py --verify --max-tokens 32
```

`I2P_VERIFY_MODEL` 默认不开（避免每次启动都对 4.5 GB 做全量哈希）；设置
`I2P_VERIFY_MODEL=1` 后首次加载/自动加载前会先校验，失败则拒绝加载并给出中文错误。
`verify_model_hashes.py` 拒绝符号链接/重解析点；`app.model_integrity` 会拒绝符号链接文件。

## 6. 真机 smoke

`smoke.py` 走与真实应用相同的 `app.adapters` 注册表、`app.llm` 路由与 `app.analyze`
图片预处理；模型由适配器自身的 `list_models()` 发现（不硬编码任何根目录模型路径）。
默认读取 `I2P_ADAPTER_DIR`（未设置时指向仓库 `adapters/`），状态写到临时目录，不会
污染用户配置/状态；结束时 `unload_all()` 释放模型与 CUDA 缓存。需要带 `torch` 的
`.venv-qwen`，并会占用数 GB 显存：

```powershell
# 只扫描/看能力，不加载 torch、不占显存
.\.venv-qwen\Scripts\python.exe adapters\qwen35\smoke.py --inspect-only

# 真实加载 + 单张图推理（示例：32 token 预算）
.\.venv-qwen\Scripts\python.exe adapters\qwen35\smoke.py --max-tokens 32

# 先做全量哈希校验，再加载推理
.\.venv-qwen\Scripts\python.exe adapters\qwen35\smoke.py --verify --max-tokens 32

# 临时状态默认自动清理；--keep-state 保留它
.\.venv-qwen\Scripts\python.exe adapters\qwen35\smoke.py --keep-state

# 或指定 --state-dir 复用已有状态目录
.\.venv-qwen\Scripts\python.exe adapters\qwen35\smoke.py --state-dir .\tmp-qwen-state
```

其他参数：`--image`（默认 `测试图/ComfyUI_00084_.png`）、`--timeout`、`--max-edge`、
`--adapter qwen35`。测试图、配置或模型目录缺失时会给出明确错误并以非零退出码结束。

## 7. 运行环境与已知限制

- **绑定共享 ML 环境**：真实加载/推理必须使用 `.venv-qwen`（Python 3.12，torch /
  transformers 5.24.1 / Pillow）。轻量 `.venv` 只能扫描；缺依赖时 `load_model()` 报
  中文「无法加载本地 Qwen 推理依赖」。适配器不安装依赖、不自动修复环境。
- **固定模型**：只提供 `Qwen3.5-2B`（`Qwen3_5ForConditionalGeneration`）一个 id，固定从
  适配器目录内 `Qwen3.5-2B/` 加载；不能登记其它目录、模型或架构（需要通用模型请用
  [`hf_vision`](../hf_vision/README.md)）。
- **离线**：`HF_HUB_OFFLINE=1`、`local_files_only=True`，不会访问 Hugging Face Hub 或补全
  缺失文件；模型不完整会直接报错。
- **显存**：本机 RTX 5070 Laptop 8 GB 可运行（bf16 权重 + 激活峰值约 5.4 GB）；显存更小
  或并行其它 GPU 任务可能 OOM，可降低 `max_tokens`/缩小图片。无 CUDA 时回退 CPU
  float32（很慢）。推理期间不要并发加载其它适配器模型。
- **预算与超时**：单次最多 4096 输出 token、最多 120 秒；思考模式固定禁用（2B 打开思考
  会生成极长推理）。超时/取消不是真正的异步中断（同步生成，达到预算/时限后返回）。
- **无并发/流式/取消**：实例内用 `RLock` 串行化加载、推理与卸载；请求是同步的，一次
  只处理一张图 + 一段文本，不支持流式或真正取消。
- **显式释放**：切换模型/切到云端、`adapters.unload_all()` 或 `smoke.py` 结束时会卸载并
  `torch.cuda.empty_cache()`；应用进程退出时依赖操作系统回收，没有额外退出钩子。
- **哈希校验默认关闭**：4.5 GB 全量 SHA-256 较慢，仅在 `I2P_VERIFY_MODEL=1`（或
  `smoke.py --verify`）时执行；`list_models()` 只做结构/大小检查，不证明权重内容未被篡改。
- **模型体积**：模型资产约 4.55 GB 权重（整目录约 4.57 GB），移动/复制适配器目录时需
  连同 `Qwen3.5-2B/` 与 `Qwen3.5-2B.sha256.json` 一起迁移，复制成本较高；同一磁盘上
  移动目录本身是元数据操作。
- **外部依赖提示**：运行时可能提示缺少 `causal_conv1d` / `flash-linear-attention` 并
  回退 PyTorch 实现，属正常提示，不是推理失败。
- **旧地址不再可用**：`workspace://qwen3.5-2b` 只作为 `legacy` 迁移来源，核心不再接受它
  作为可运行地址；迁移后统一使用 `adapter://qwen35`。
