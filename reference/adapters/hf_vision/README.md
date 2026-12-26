# hf_vision：Hugging Face 视觉模型适配器

`hf_vision` 是首个外挂适配器：把**本机已有的 Hugging Face Transformers 视觉语言模型
目录**登记进应用，用 `AutoProcessor` + `AutoModelForImageTextToText` 离线加载，并完成
「一张图 + 文本」的对话推理。它不下载模型、不转换格式、不修改模型目录，也不启用
`trust_remote_code`。

通用协议（manifest、`Adapter` 接口、`adapter://`、安全警告）见
[`../README.md`](../README.md)。本文件只讲 `hf_vision` 的安装、支持范围、使用与限制。

## 文件

| 文件 | 作用 |
| --- | --- |
| `adapter.json` | manifest：协议 1、`id: hf_vision`、`accepts: directory`。 |
| `adapter.py` | 入口；只依赖标准库。`torch` / `transformers` / Pillow 只在加载/推理时惰性导入。 |
| `smoke.py` | **可选**真机手动 smoke，必须显式 `I2P_HF_SMOKE=1`，不进入 unittest。 |
| `README.md` | 本文件。 |
| `tests/test_hf_adapter.py` | 离线单元测试（假模型目录，不需要 torch/GPU）。 |

状态目录：默认 `%LOCALAPPDATA%\img2prompt\adapters\hf_vision\`，可用
`I2P_ADAPTER_STATE_DIR` 改根目录。里面只有本适配器写的 `models.json`（以及损坏时的
`models.json.corrupt-*` 备份）。

---

## 1. 使用前准备

### 1.1 运行环境

- **推理必须使用装有 torch、transformers 5.24.1、Pillow 的模型运行环境**
  （本仓库是 `.venv-qwen`，Python 3.12）。桌面启动器 `启动.bat` 会优先用
  `.venv-qwen\Scripts\python.exe` 启动后端，因此正常从桌面打开即可。
- 轻量 `.venv`（Python 3.14）**没有 torch**：可以在其中扫描、登记、列出模型（单测就是
  这样跑的），但 `load_model()` 会报「缺少推理依赖（torch、transformers、Pillow）」。
  不要用轻量 `.venv` 启动应用后期待它能推理。
- 模型完全离线加载：适配器设置 `HF_HUB_OFFLINE=1`（以及 `TRANSFORMERS_OFFLINE=1`），
  所有 `from_pretrained` 都传 `local_files_only=True`、`trust_remote_code=False`。
  不会访问 Hugging Face Hub，也不会补齐缺失文件；目录不完整会直接报错。
- 显存：8GB 显存建议选 2B–4B 的 bfloat16 模型；本机 Qwen3.5-2B 实测峰值约 5.4GB，
  4B 已接近 8GB 上限（若 OOM 可降低 `max_tokens`/缩小图片，或改用更小模型）。CPU 用
  float32，速度慢很多。

### 1.2 模型目录

必须是**本机磁盘上的绝对路径**，且是一个**完整的 Hugging Face 视觉模型目录**：

```
D:\models\Qwen3.5-2B\
├─ config.json                       ← 必须；含受支持的 model_type
├─ model.safetensors                 ← 根目录非空 *.safetensors 或 *.bin（含分片）
│  （分片示例：model-00001-of-00002.safetensors …）
├─ model.safetensors.index.json      ← 可选；存在时逐个校验被引用的分片存在且非空
├─ tokenizer.json / tokenizer_config.json / tokenizer.model / …
├─ preprocessor_config.json 或 processor_config.json
└─ chat_template.jinja / chat_template.json（可选，推荐：对话模板）
```

登记时检查：

| 检查 | 要求 | 失败示例（中文错误会指明具体缺什么） |
| --- | --- | --- |
| 路径 | 字符串、绝对路径、本机磁盘；拒绝相对路径、UNC（`\\server\share`）、设备路径（`\\?\`、`\\.\`）、磁盘根目录 | 「不支持 UNC 网络路径或 Windows 设备路径」 |
| 目录 | 存在且是目录 | 「模型目录不存在」「模型路径不是目录」 |
| LoRA/PEFT | 根目录不得有 `adapter_config.json`，config 不得含 `peft_type`；只有 `adapter_model.*` 权重也会拒绝 | 「这是 LoRA/PEFT 适配器目录」 |
| `config.json` | 存在、UTF-8、合法 JSON 对象、≤ 8 MB、有 `model_type` | 「缺少 config.json」「config.json 不是合法 JSON」 |
| 架构 | `model_type` 在支持集合内，且不是扩散/纯文本类型；否则给出中文原因 | 「不支持的模型类型：…」「这是纯文本模型类型…」「不支持的扩散/图像生成模型…」 |
| 权重 | 根目录至少一个非空 `*.safetensors` 或 `*.bin`（含分片）；`training_args.bin` 等训练残留不算 | 「缺少模型权重」「模型权重文件为空」 |
| 分片索引 | 对根目录的 `*.safetensors.index.json` / `*.bin.index.json`，`weight_map` 引用的每个分片都要存在且非空 | 「权重分片缺失：model-00002-of-00002.safetensors（由 … 引用）」 |
| tokenizer | 至少一个非空：`tokenizer.json`、`tokenizer_config.json`、`tokenizer.model`、`spiece.model`、`sentencepiece.bpe.model`、`vocab.json` | 「缺少 tokenizer 文件：…」 |
| processor | 至少一个非空：`preprocessor_config.json`、`processor_config.json` | 「缺少 processor 配置文件：…」 |

不支持的目录：**GGUF / llama.cpp 量化文件**、**diffusers 扩散模型目录**
（`model_index.json`）、**LoRA/PEFT 适配器**、**纯文本模型**、需要
`trust_remote_code` 的自定义模型、权重不在根目录的布局。GGUF 请继续走应用原有的
GGUF 导入流程，不要登记到本适配器。

> 安全提醒：登记只做结构与类型校验，不验证文件哈希，也不会加载权重。`.bin` 是 pickle
> 格式，加载时可能执行代码；请只登记来源可信的模型目录，优先选 `.safetensors`。

### 1.3 支持的架构（`model_type`）

**核心支持（14 种，任务约定；静态白名单）**

| `model_type` | 典型 `architectures[0]` |
| --- | --- |
| `qwen2_5_vl` | `Qwen2_5_VLForConditionalGeneration` |
| `qwen3_vl` | `Qwen3VLForConditionalGeneration` |
| `qwen3_vl_moe` | `Qwen3VLMoeForConditionalGeneration` |
| `qwen3_5` | `Qwen3_5ForConditionalGeneration` |
| `qwen3_5_moe` | `Qwen3_5MoeForConditionalGeneration` |
| `gemma3` | `Gemma3ForConditionalGeneration` |
| `gemma3n` | `Gemma3nForConditionalGeneration` |
| `llama4` | `Llama4ForConditionalGeneration` |
| `llava` | `LlavaForConditionalGeneration` |
| `llava_next` | `LlavaNextForConditionalGeneration` |
| `llava_next_video` | `LlavaNextVideoForConditionalGeneration` |
| `llava_onevision` | `LlavaOnevisionForConditionalGeneration` |
| `video_llava` | `VideoLlavaForConditionalGeneration` |
| `vipllava` | `VipLlavaForConditionalGeneration` |

**额外允许（9 种，同一套通用路径；来自 Transformers 5.24.1 的
`AutoModelForImageTextToText` 映射，未逐一真机实测）**

`qwen2_vl`、`gemma4`、`gemma4_unified`、`smolvlm`、`mllama`、`idefics2`、`idefics3`、
`mistral3`、`internvl`。

白名单基于 **Transformers 5.24.1** 的
`MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES` 静态整理，注册时不 import transformers。
实际加载时还会做一次动态双保险：若当前安装的 transformers 映射里没有该 `model_type`
（例如版本过旧），会明确提示升级到 5.24.1。

明确拒绝（不在此白名单内并给中文提示）：`diffusion_gemma`、`stable-diffusion`、`flux`、
`sdxl` 等扩散/图像生成类型；`llama`、`qwen2`、`qwen3`、`qwen3_5_text`、`gemma2`、
`mistral` 等纯文本类型；任意未知 `model_type`。`diffusion_gemma` 虽然在 5.24.1 的
ImageTextToText 映射里存在，本适配器仍按扩散模型拒绝。

> 「额外允许」只表示注册可通过、走同样的 `AutoProcessor` + `AutoModelForImageTextToText`
> + messages 流程；不同模型的对话模板/输入要求可能有差异，加载或输出效果以实测为准。
> 真实生产建议优先选核心 14 种；真机验证见第 8 节。

---

## 2. 使用流程

### 2.1 界面操作

1. 启动应用（桌面启动器优先使用 `.venv-qwen`），打开「设置 → 本机模型」。
2. 找到「外挂模型适配器」面板；「重新扫描」后能看到「Hugging Face 视觉模型适配器」
   （`can_register: true`）。没有看到时确认 `adapters/hf_vision/adapter.json` 存在并重新扫描。
3. 在「适配器」下拉框选中它，点「选择模型目录…」，选择**完整的模型目录**
   （如 `D:\img2prompt\Qwen3.5-2B`）。
4. 应用会调用 `/api/adapters/register` 登记目录，自动填入
   `base_url = adapter://hf_vision`、`model = <模型 id>`，并尝试保存/启用
   （`/api/activate-model` → `load_model`，第一次加载需要几秒到几十秒）。
5. 自动启用失败时，目录通常已登记成功：查看界面错误提示，修正后在下拉列表选该模型并
   再次保存即可。成功后选择该本机模型并开始分析，图片会经 `chat()` 发给模型。
6. 切到其它模型/适配器或云端连接时，旧模型会被卸载并释放显存。应用退出时由操作系统
   回收资源；当前核心没有专门的退出清理钩子。

> 这一版没有「移除已登记模型」的独立界面或 API。模型目录不存在时 `list_models()` 会
> 跳过它（不删除记录）；恢复目录后它会重新出现。确需清理时，关闭应用后删除状态目录中的
> `models.json`（或整个 `%LOCALAPPDATA%\img2prompt\adapters\hf_vision\`）再重新登记。

### 2.2 接口流程（与界面等价）

所有请求沿用应用现有的本地服务鉴权（`X-Token` 与 Origin/Host 校验）：

```http
POST /api/scan_local
→ { "models": [...], "adapters": [ { "id": "hf_vision", ..., "can_register": true, "error": "", "models_count": 1 } ] }

POST /api/adapters/register
{"adapter_id": "hf_vision", "path": "D:\\img2prompt\\Qwen3.5-2B"}
→ {"ok": true, "model": {"model": "qwen3.5-2b", "name": "Qwen3.5-2B", "base_url": "adapter://hf_vision",
                         "architecture": "Qwen3_5ForConditionalGeneration", "size_mb": 4359.5, ...}}

POST /api/activate-model
{"provider": "local", "local": {"base_url": "adapter://hf_vision", "model": "qwen3.5-2b", ...}}
→ 服务端调用 load_model("qwen3.5-2b")，成功后保存配置

POST /api/analyze
→ 现有分析流程 → llm.chat_vision → adapters.chat("adapter://hf_vision", "qwen3.5-2b", ...)
→ 适配器 chat("qwen3.5-2b", {system, user_text, image_data_url, max_tokens, temperature, timeout})
```

`adapter://hf_vision` 是**唯一合法的 base_url**；不要把模型 id 拼进 URL
（`adapter://hf_vision/qwen3.5-2b` 不合法）。模型 id 作为独立字段原样传递。

### 2.3 模型 id、名称与持久化

登记成功后返回/列出：

```json
{
  "id": "qwen3.5-2b",
  "name": "Qwen3.5-2B",
  "description": "Qwen3_5ForConditionalGeneration 本地视觉语言模型（model_type: qwen3_5），离线加载并进行图片对话。",
  "architecture": "Qwen3_5ForConditionalGeneration",
  "size_mb": 4359.5,
  "model_type": "qwen3_5",
  "path": "D:\\img2prompt\\Qwen3.5-2B",
  "registered_at": "2026-12-26T09:31:31Z"
}
```

- **id**：目录名转小写 ASCII slug（`Qwen3.5-2B` → `qwen3.5-2b`；空格/下划线/连续符号
  折叠为 `-`，保留点号，最长 64 字符）。
  - 纯中文等无法生成 ASCII slug 的目录名 → `model-<路径短 hash 8 位>`。
  - **不同路径、相同目录名** → 先登记的是 slug，后登记的追加 `-<路径短 hash 8 位>`
    （如 `qwen3.5-2b-1a2b3c4d`），重复登记同路径 ID 稳定不变。
  - 路径按 `normcase(normpath(...))` 比较；同一目录用 `目录\.\..\目录` 这类等价写法
    登记不会产生重复。
- **name**：目录 basename（如 `Qwen3.5-2B`）。不使用 `config._name_or_path`，避免显示
  本机路径或远端仓库 id。
- **architecture**：`config.architectures[0]`；没有该字段时用 `model_type` 对应的映射类名，
  再不行就用 `model_type` 本身。
- **size_mb**：整个目录递归总字节数 / 1048576，保留 1 位小数（含权重、tokenizer、README
  等所有文件）。Qwen3.5-2B 实测 `4359.5`。
- **registered_at**：UTC 时间戳（秒）。

持久化：

- 文件：`<context.state_dir>/models.json`，UTF-8（`ensure_ascii=False`，中文可读）。
- 结构：`{"schema": 1, "adapter": "hf_vision", "models": [ ... ]}`。
- 写入：同目录临时文件 `models.*.tmp` → `flush` + `fsync` → `os.replace` 原子替换；
  不留下临时文件。
- 读取：每次 `Adapter(context)` 初始化时读取；损坏（非法 JSON、`models` 非列表等）会改名
  备份为 `models.json.corrupt-<YYYYmmdd-HHMMSS>`（同一秒多个时加序号）并当作空列表，
  不崩溃；坏条目/重复 id/重复路径/非本机绝对路径的条目会被丢弃。
- 同路径重复登记：校验目录后更新 `name`/`size_mb`/`architecture` 等元数据，
  **id 与 `registered_at` 不变**，不产生重复条目。
- 列表时逐条检查 `path.is_dir()`；目录不存在就跳过（**不删除记录**，恢复目录后会重新
  列出）。加载时若目录不存在/已失效，会报「模型目录已不存在」或重新校验的具体错误。
- 状态损坏不影响 `list_models()`（返回空或有效条目）；登记/写入失败会抛中文
  「无法保存模型登记文件」等错误。

---

## 3. 加载模型：`load_model(model_id)`

行为：

1. 必须已在 `models.json` 登记且模型目录存在；否则抛中文异常。加载前重新做一次目录校验
   （文件被删/改成不支持的类型时给出具体原因）。
2. **先释放旧模型**（清引用 → `gc.collect()` → `torch.cuda.empty_cache()`），再加载新模型；
   同一 ID 已加载则直接返回缓存（不重新加载）。
3. 设置 `HF_HUB_OFFLINE=1`，然后惰性导入 `torch`、`transformers`、`PIL`。缺依赖 → 中文错误，
   提示使用 `.venv-qwen`。
4. 动态检查当前 transformers 的 `AutoModelForImageTextToText` 映射是否支持该
   `model_type`；不支持 → 提示安装 5.24.1。
5. 按环境变量/硬件选择 device 与 dtype（见下表）。
6. 加载：`AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False)`
   然后 `AutoModelForImageTextToText.from_pretrained(path, dtype=torch_dtype, local_files_only=True, trust_remote_code=False)`，
   再 `.to(device).eval()`。
7. 返回一个**仅供核心内部使用**的 dict（不序列化给界面）：
   `model`、`processor`、`tokenizer`、`device`、`dtype`、`model_id`、`path`、`name`、
   `architecture`、`model_type`、`torch_version`、`transformers_version`、`loaded_at`。
8. 失败时释放半成品并抛中文错误；常见原因可辨：
   - 缺依赖：「缺少推理依赖（torch、transformers、Pillow）…」
   - 显存/内存不足：「显存或内存不足…8GB 显存建议使用 2B–4B 的 bfloat16 模型…」
   - 需要远程代码：「该模型需要自定义远程代码（trust_remote_code），本适配器出于安全考虑
     已禁用…」
   - 其余：保留简短原始原因（≤ 300 字符），并提示检查目录完整性与 transformers 版本。

设备与精度：

| 条件 | `device` | `dtype` |
| --- | --- | --- |
| 默认，`torch.cuda.is_available()` 为真 | `cuda` | `bfloat16`（若 `torch.cuda.is_bf16_supported()`）否则 `float16` |
| 默认，无 CUDA | `cpu` | `float32` |
| `I2P_ADAPTER_DEVICE=cpu` | `cpu` | 默认 `float32`（或按 `I2P_ADAPTER_DTYPE`） |
| `I2P_ADAPTER_DEVICE=cuda` | `cuda` | 默认同上；若 CUDA 不可用会**报错**（不静默回退 CPU） |
| `I2P_ADAPTER_DTYPE=float32\|float16\|bfloat16` | 按 device | 显式覆盖（例如 `bfloat16` + `cpu` 会照办，慢/可能不被算子支持） |

环境变量：

- 在**启动应用（或 smoke）之前**设置；每次 `load_model` 都会重新读取。
- 非法值会报中文错误（`I2P_ADAPTER_DEVICE 只支持 cpu 或 cuda` /
  `I2P_ADAPTER_DTYPE 只支持 float32、float16 或 bfloat16`）。
- 例：`$env:I2P_ADAPTER_DEVICE='cpu'; $env:I2P_ADAPTER_DTYPE='float32'`，或
  `I2P_ADAPTER_DTYPE='float16'` 强制半精度。`I2P_ADAPTER_DEVICE=cpu` 用于在没有 GPU 或
  显存不足时验证功能（很慢）。

其他：

- 同一时间只缓存一个模型；管理器在切换适配器/切到其它本机或云端模型时调用 `unload()`。
- `unload()`、`chat()` 与 `load_model()` 用可重入锁 `_model_lock` 串行；目录状态与
  `models.json` 用独立的 `_state_lock`，所以 `list_models()`/`register_model()` 不会被
  正在进行的生成阻塞（管理器自身还有全局串行锁）。
- 每次 `chat()` 结束都会释放 inputs/生成结果、`gc.collect()`，CUDA 下再
  `torch.cuda.empty_cache()`。

---

## 4. 聊天推理：`chat(model_id, request)`

### 4.1 请求与默认值

```python
{
    "system": "你是一个图片反推提示词助手。",
    "user_text": "请用中文描述这张图片。",
    "image_data_url": "data:image/png;base64,iVBORw0KGgo...",
    "max_tokens": 1200,
    "temperature": 0.4,
    "timeout": 240,
}
```

- 只接受 `data:image/...;base64,...` 的 data URL（严格校验头、base64 与图片内容，
  用 Pillow 打开并转成 RGB）。**不接受** http(s) URL、本地文件路径、SVG 或非图片。
- 请求校验在加载模型之前完成：坏请求不会触发模型加载。
- `max_tokens`：正整数；`min(max_tokens, 4096)`，缺省 1200。`bool`/小数/≤ 0 报错。
- `temperature`：0–2 的有限数值；缺省 0.4；`> 0` 时 `do_sample=True, temperature=...`，
  `0` 时 `do_sample=False` 且不传 `temperature`。负数/NaN/inf/越界/`bool` 报错。
- `timeout`：正数秒；缺省 120；`max_time = clamp(int(timeout), 1, 600)`。
  应用默认会传 240；无论传多大，最多 600 秒。
- `system` 缺省/`None` 当作空串；`user_text` 必须存在且为字符串（可为空串）；
  未知字段忽略。
- 模型未加载或加载的是别的模型时，`chat()` 会在锁内**自动 `load_model(model_id)`**；
  正常流程里 `/api/activate-model` 已经提前加载过。

### 4.2 消息与 chat template

消息形状与 qwen35（原内置 Qwen）适配器一致：

```python
[
    {"role": "system", "content": system},  # 字符串
    {"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": user_text},
    ]},
]
```

构造顺序：

1. 优先 `processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`。
   - 对 **Qwen 系列**（`model_type` 以 `qwen` 开头）：先尝试加
   `enable_thinking=False`（与 qwen35 适配器的关闭思考一致）；若 `TypeError`（模板/版本不
     接受该参数）则省略后重试。其他模型不传该参数。
2. 模板不可用（返回空、抛错或 processor 没有 `apply_chat_template`）时，退回带
   `<image>` 的文本模板：`system + "\n\n" + "<image>\n" + user_text`。这是 best-effort，
   因模型而异；模板本身可用的模型不会走到这里。
3. 用 `processor(text=[prompt], images=[image], return_tensors="pt")` 构造输入，然后把
   输入张量搬到模型设备。
4. 若模板路径在 `processor(...)` 阶段就失败，也会再用 `<image>` 回退模板试一次；
   全部失败时把两边的简短原因合并成中文错误（「无法为模型构造对话输入：…」）。

### 4.3 生成参数

```python
model.generate(
    **inputs,
    max_new_tokens=limit,             # min(request.max_tokens, 4096)
    do_sample=temperature > 0,
    temperature=temperature,          # 仅 temperature > 0 时
    max_time=timeout_seconds,         # clamp(timeout, 1, 600)
    # Qwen 系列额外：
    eos_token_id=[eos_token_id, <|endoftext|>],
    pad_token_id=...,
)
```

- 在 `torch.inference_mode()` 中调用；只取 `generated[0, inputs['input_ids'].shape[1]:]`
  作为续写，再 `tokenizer.decode(..., skip_special_tokens=True)`。
- **Qwen 系列特例**（与 `adapters/qwen35/adapter.py` 一致）：对话模板以 `<|im_end|>` 结束，
  而 config 的 EOS 是 `<|endoftext|>`；两者都加入 `eos_token_id`，`pad_token_id` 用
  tokenizer 的 pad（没有则用 eos）。实测 Qwen3.5-2B：`eos_token_id = [248046, 248044]`、
  `pad_token_id = 248044`。其他模型不覆盖 `eos_token_id`，只补 `pad_token_id`。
- 若旧版 transformers 的 `generate` 明确因 `max_time` 报 `TypeError`，会去掉 `max_time`
  再重试一次（失去超时保护）；5.24.1 原生支持 `max_time`。
- `torch.cuda.OutOfMemoryError`/含 "out of memory" 的异常 → 中文提示显存/内存不足，
  建议降低 `max_tokens`、关掉其它显存占用，或设 `I2P_ADAPTER_DEVICE=cpu`。

### 4.4 输出清洗

- 用 `skip_special_tokens=True` 解码，去掉首尾空白。
- 过滤 `<think>...</think>`（包括未闭合的 `<think>...` 到结尾）；如果续写以
  `</think>` 收尾（模板已在 prompt 里写入开标签）则只保留最后一个 `</think>` 之后的回答。
- 清洗后为空 → 抛中文错误（区分「只有思考内容」与「空内容」，提示提高 `max_tokens`、
  关闭思考或检查对话模板）。
- 成功时返回非空纯文本（不含思考块、不含特殊 token）。

---

## 5. 环境变量速查

| 变量 | 取值 | 作用 |
| --- | --- | --- |
| `I2P_ADAPTER_DIR` | 路径 | 覆盖适配器扫描根目录（核心读取，默认 `<仓库>/adapters`）。 |
| `I2P_ADAPTER_STATE_DIR` | 路径 | 覆盖适配器状态根目录（核心读取，默认见协议文档）。 |
| `I2P_ADAPTER_DEVICE` | `cpu` / `cuda` | 强制设备；`cuda` 不可用时报错；`cpu` 即使有 GPU 也用 CPU。 |
| `I2P_ADAPTER_DTYPE` | `float32` / `float16` / `bfloat16` | 强制精度；不设时 CUDA→bf16（不支持则 fp16）、CPU→fp32。 |
| `HF_HUB_OFFLINE` | 适配器在加载时设为 `1` | 禁止 Hub 联网；`TRANSFORMERS_OFFLINE` 也设 `1`。 |
| `I2P_HF_SMOKE` | `1` | 仅 `smoke.py`：不设时手动 smoke 拒绝运行并打印用法。 |

---

## 6. 真机验证记录（Qwen3.5-2B）

验证环境：Windows、`.venv-qwen`（Python 3.12.13、torch 2.11.0+cu128、transformers 5.24.1、
Pillow 13.0.0）、NVIDIA GeForce RTX 5070 Laptop GPU（8151 MiB 显存，桌面空闲约 291 MiB）。
模型目录 `D:\img2prompt\Qwen3.5-2B`（`model_type: qwen3_5`，4,548,221,488 字节 safetensors
+ index + tokenizer 等，登记 `size_mb: 4359.5`），测试图 `测试图\ComfyUI_00084_.png`
（1088×1920 RGB，约 2.8 MB）**未修改模型目录**。

命令（在仓库根目录）：

```powershell
$env:I2P_HF_SMOKE = '1'
.\.venv-qwen\Scripts\python.exe adapters\hf_vision\smoke.py `
    --model "Qwen3.5-2B" --image "测试图\ComfyUI_00084_.png" `
    --max-tokens 64 --temperature 0 --timeout 180
```

结果（环境空闲时两次运行）：

| 步骤 | 结果 |
| --- | --- |
| 登记 | `id=qwen3.5-2b`、`architecture=Qwen3_5ForConditionalGeneration`、`size_mb=4359.5`，约 0.01s |
| 加载 | `device=cuda`、`dtype=bfloat16`、`transformers=5.24.1`，约 6.2–7.4s（含 4.55GB 权重读取与上卡，多次运行） |
| 推理 | 1088×1920 原图；32 token：约 3.9s；64 token：约 5.1s（`temperature=0`，`max_tokens=64`，`timeout=180`） |
| 显存 | 采样峰值 **5477 MiB**（空闲 291 MiB，净增 5186 MiB ≈ 5.1 GiB）；`unload()` 后回落到 291 MiB |
| 卸载 | 成功；进程退出后显存完全释放 |
| 回复 | 64 token 那次返回 110 字符，开头为：「这是一张充满青春活力的动漫风格插画，描绘了一位粉色长发少女在复古蒸汽火车上眺望窗外风景的场景。…」（`max_tokens=64` 截断在句中） |

smoke 的标准输出片段：

```
[1/4] 登记成功 id=qwen3.5-2b name=Qwen3.5-2B architecture=Qwen3_5ForConditionalGeneration size_mb=4359.5 (0.00s)
[2/4] 加载成功 device=cuda dtype=bfloat16 transformers=5.24.1 (7.4s)
[3/4] 推理成功（5.1s，110 字符）:
------ 模型回复开始 ------
这是一张充满青春活力的动漫风格插画，描绘了一位粉色长发少女在复古蒸汽火车上眺望窗外风景的场景。她身穿白色衬衫与格纹百褶裙，神情专注而温柔，仿佛被窗外绿意盎然的田野和远处冒着白烟的火车深深吸引。画面采用明亮清新的色调，光影
------ 模型回复结束 ------
[4/4] 卸载成功；smoke 通过。
```

补充：

- smoke 创建**临时状态目录**并在结束时清理，不写应用真实的 `%LOCALAPPDATA%` 状态，也不
  修改模型目录。
- 另单独验证了「不先 `load_model`，直接 `chat` 自动加载」路径，并显式设置
  `I2P_ADAPTER_DEVICE=cuda`、`I2P_ADAPTER_DTYPE=float16`：冷加载 + 24 token 推理共
  25.5s，返回 39 字符，`device=cuda`、`dtype=float16`、`model_id=qwen3.5-2b`，随后
  `unload()` 正常。
- 还通过完整核心链路（`.venv-qwen`，临时状态目录，不写真实登记）实测：
  `adapters.scan()`（`hf_vision`：`error=""`、`can_register=true`、`models_count=0`）
  → `adapters.register('hf_vision', 'D:\\img2prompt\\Qwen3.5-2B')`（`ok:true`，
  `model:"qwen3.5-2b"`）→ 再次 scan（`base_url:"adapter://hf_vision"`、`model:"qwen3.5-2b"`）
  → `adapters.load('adapter://hf_vision', 'qwen3.5-2b')`（cuda/bf16，6.2s）
  → `llm.chat_vision('adapter://hf_vision', '', 'qwen3.5-2b', …, timeout=180, max_tokens=24,
  options={'temperature': 0, 'max_tokens': 24})`（5.2s，返回 38 字符）
  → `adapters.unload_all()`；卸载后 GPU 显存回到空闲水平（263 MiB）。
- 加载日志提示未安装 `causal_conv1d` / `flash-linear-attention`，Qwen3.5 回退到 Transformers
  自带的参考 PyTorch 实现；功能正常（以上结果即在此状态下得到），只是未用融合算子加速。
- `.venv-qwen` 首次导入 torch 时可能打印一行 torch distributed 的 Windows 重定向提示；
  属于第三方库日志，不影响结果。
- 验证为单张图片单轮对话；没有对全部白名单架构、多图/视频、CPU 长时推理做实机测试。

---

## 7. 测试

离线单测（轻量 `.venv`，无 torch/GPU；当前 80 项，约 1.2 秒）：

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_hf_adapter -v
```

覆盖：manifest 与协议方法、子进程拦截重依赖（import `adapter.py`、`Adapter` 初始化、
`list_models`、`unload` 均不 import torch/transformers/PIL）、14+9 种 `model_type`
登记、幂等、持久化/损坏恢复、同名冲突 hash、中文名 hash、缺失目录跳过、路径/UNC/
设备路径/相对路径/根目录拒绝、LoRA/diffusers/GGUF/纯文本/扩散/未知类型拒绝、
缺权重/空权重/分片索引/缺 tokenizer/缺 processor、图片解码、请求校验、`<think>`
清洗、缺依赖时加载报中文错误、Qwen `enable_thinking` 回退与 `<image>` 模板回退、
`eos/pad/max_time/temperature` 生成参数、设备/精度环境变量、unload 清缓存等。

全量回归：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

（其他测试由对应负责人维护；本适配器只新增 `tests/test_hf_adapter.py`。）

真机手动 smoke（不进入 unittest 默认流程；必须显式 `I2P_HF_SMOKE=1`）：

```powershell
$env:I2P_HF_SMOKE = '1'
.\.venv-qwen\Scripts\python.exe adapters\hf_vision\smoke.py --help
.\.venv-qwen\Scripts\python.exe adapters\hf_vision\smoke.py `
    --model "Qwen3.5-2B" --image "测试图\ComfyUI_00084_.png" `
    --max-tokens 64 --temperature 0 --timeout 180
```

可选 `--device cpu --dtype float32`（慢）、`--dtype float16`、`--max-tokens 32`、
`--state-dir <目录>`。不加 `I2P_HF_SMOKE=1` 时脚本只打印用法并退出（不加载模型）。

也可以直接通过管理器验证（`.venv-qwen`，状态写到临时目录以免污染真实登记）：

```powershell
$env:I2P_ADAPTER_STATE_DIR = Join-Path $env:TEMP "i2p-adapter-state"
.\.venv-qwen\Scripts\python.exe -c "from app import adapters; print(adapters.scan()['adapters']); print(adapters.register('hf_vision', r'D:\img2prompt\Qwen3.5-2B')); print(adapters.scan()['models'])"
```

---

## 8. 故障排查

| 现象/错误关键字 | 原因与处理 |
| --- | --- |
| 「缺少推理依赖（torch、transformers、Pillow）」 | 当前后端用的是轻量 `.venv`。用 `.venv-qwen` 启动应用或 smoke；确认 `requirements.txt` 已安装。 |
| 「缺少 config.json / 缺少模型权重 / 缺少 tokenizer / 缺少 processor」 | 模型目录不是完整的 Hugging Face 目录（没下全/选错层级）。下载完整仓库（含全部分片），选择**包含 `config.json` 的那一层目录**（例如 Hugging Face 缓存里的 `...\snapshots\<hash>` 或手动下载的模型文件夹）。 |
| 「权重分片缺失/为空：…」 | 分片未下全或 index 与文件不一致；重新下载全部分片。 |
| 「不支持的模型类型：…」/「纯文本模型类型」/「扩散…」 | 该架构不在白名单，或登记了文本/扩散模型。对照第 1.3 节；GGUF 不支持，改用 HF 完整目录。 |
| 「这是 LoRA/PEFT 适配器目录」 | 需先合并 LoRA 到基座模型，登记合并后的完整目录。 |
| 「模型目录必须是…绝对路径」/「不支持 UNC…」 | 选择本机磁盘上的绝对目录（Windows 资源管理器的 `\\server\share`、网络映射盘/设备路径不要用）；不要填相对路径。 |
| 「模型需要自定义远程代码（trust_remote_code）」 | 该模型依赖自定义建模代码；本适配器禁用远程代码。换用 transformers 原生支持的模型（如核心 14 种）。 |
| 「当前 transformers … 不支持模型类型」 | 版本过旧；安装 `requirements.txt` 的 transformers 5.24.1（`.venv-qwen`）。 |
| 「显存或内存不足」 | 8GB 显存建议 2B–4B bf16；关闭其它占显存程序；降低 `max_tokens`、缩小图片/降低分辨率；或在启动前设 `I2P_ADAPTER_DEVICE=cpu`（很慢）。 |
| 「模型返回了空内容」/「只返回了思考内容」 | 提高 `max_tokens`（思考占满预算），`temperature=0` 重试，或检查模型 chat template 是否被正确识别。 |
| 「无法为模型构造对话输入：…」 | 模型目录缺 chat template/processor 配置，或该架构的输入格式与通用路径不兼容。确认 processor 文件齐全；看错误里保留的简短原因。 |
| 「未登记模型」 | 目录还没登记，或 `models.json` 被清理/目录缺失被跳过；重新在设置页添加或重新扫描。 |
| 加载或推理卡住 | CPU 很慢；CUDA 首次加载需要几秒到几十秒；`max_time` 是 transformers 的生成时间限制（best-effort），极慢的加载不在超时范围内。可在任务管理器/`nvidia-smi` 查看占用。 |
| Qwen3.5 日志提到 `causal_conv1d`、`flash-linear-attention` | 可选融合算子未安装，回退参考实现；功能正常，只是较慢。 |

`hf_vision` 抛出的错误经核心包装后形如：
`外挂适配器「hf_vision」调用模型「qwen3.5-2b」失败：<中文原因>` 或
`本机模型加载失败：外挂适配器「hf_vision」加载模型「qwen3.5-2b」失败：<中文原因>`。

---

## 9. 已知限制与安全说明

- **单图、单轮**：每次 `chat` 只处理一张图片 + 一段文本，messages 不保留历史，无多图、
  视频或音频输入（即使 `model_type` 是 `video_llava` / `llava_next_video`，也只发送单张
  图片，视频能力未接入）。没有流式输出与逐 token 取消。
- **同步、单模型**：`chat` 同步阻塞；一次只加载一个模型，等待生成时不并发处理别的请求。
  超时靠 `max_time`（最长 600s，CPU 上可能不够精确）；加载耗时不受 `max_time` 限制。
- **仅限 Transformers 原生支持的完整目录**：禁用 `trust_remote_code`，依赖自定义代码的
  模型无法加载；不支持 GGUF、量化权重、`device_map` 跨设备切分、多 GPU。
- **注册校验是结构性的**：不校验权重哈希/内容完整性，不保证 tokenizer 与权重匹配；
  有些问题要到 `load_model`/`chat` 才暴露。分片只针对根目录的 index + 同目录分片。
- **架构覆盖面**：核心 14 种按约定支持，其中只有 `qwen3_5`（Qwen3.5-2B）做了真机验证；
  其他核心类型与 9 种额外类型走同一通用路径但未逐一实测。不同模型的对话模板/processor
  输入约定可能有差异；`<image>` 回退模板是 best-effort。
- **图片解码**：仅 data URL，Pillow 支持的常见栅格格式；不支持 SVG；超大图片会按
  processor 配置生成大量视觉 token，可能占满显存——登记/推理前可自行缩小图片。
- **`size_mb`** 是整个目录的大小（含非权重文件），不是参数量或纯权重大小。
- **状态**：没有 UI/API 反登记；目录缺失的记录保留在 `models.json`，列表跳过；加载时会
  重新校验。目录移动后需在新路径重新登记（旧记录仍在状态中，列表跳过；可手工清理
  `models.json`）。
- **依赖行为**：加载时把 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 写入当前进程环境
  变量（这会影响同进程内其他模块后续的 Hub 行为，属于有意为之）；`transformers`、torch
  的错误文本会保留简短原因（≤ 300 字符），不含密钥（本适配器也不会接触密钥）。
- **安全**：适配器代码在应用进程内运行（见 [`../README.md`](../README.md) 的安全警告）；
  `hf_vision` 不下载模型、不执行远程代码，但会加载本地 `.bin`/`.safetensors` 权重与
  tokenizer/chat template。`.bin` 是 pickle，可能执行代码；只登记可信来源的模型，
  优先 `.safetensors`。图片 data URL 会交给模型与 processor，请自行判断隐私。
