# 看图反推提示词 · 外挂模块开发包（v1.0.0）

本开发包提供 **外挂模型适配器协议（protocol 1）**、开发检查清单、最小示例与两个参考适配器的源码，供开发/审阅/扩展外挂模块使用。

> 适用主程序：**看图反推提示词 v1.0.0**（`protocol: 1`）。
> 成品主程序 zip（`看图反推提示词-v1.0.0.zip`）不包含本开发包；本开发包也不含模型权重、测试图片或 API Key。
> 本 Release 不提供 Qwen3.5-2B 模型或 Qwen 外挂成品；本开发包含 `reference\adapters\qwen35` 参考源码与清单（不含模型权重），仅作 protocol 1 的实现参考。

## 目录

```text
img2prompt-devkit\
├─ LICENSE                       ← MITNC-1.0（MIT + NO CLAUDE）
├─ README.md                     ← 本文件：概览与快速开始
├─ 开发检查清单.md                ← 上线前逐项检查
├─ manifest.schema.json          ← adapter.json 的 JSON Schema（draft 2020-12）
├─ examples\
│  └─ echo\                      ← 最小可运行模板（不加载模型）
│     ├─ adapter.json / adapter.py / README.md
└─ reference\
   ├─ adapters\
   │  ├─ README.md               ← **外挂模块接口协议（protocol 1）**主文档
   │  ├─ hf_vision\              ← 参考适配器（完整可读源码 + README + smoke）
   │  └─ qwen35\                 ← Qwen 适配器源码 + manifest/legacy 示例 + README + 工具
   └─ app\
      └─ adapters.py             ← 核心适配器管理器参考实现（扫描/加载/chat/legacy/capabilities）
```

## 先读什么

1. **协议主文档**：`reference\adapters\README.md`（450+ 行，覆盖 manifest、context、方法、地址/扫描/激活/分析流程、最小示例、建议与测试）。
2. **最小示例**：`examples\echo\`（可直接复制到 `adapters\echo\` 跑通扫描→加载→chat）。
3. **参考实现**：
   - `reference\adapters\hf_vision\`：可添加模型目录的完整通用适配器（`accepts:"directory"`、`register_model`、状态持久化、HF 懒加载、推理）。
   - `reference\adapters\qwen35\`：自包含 Qwen3.5-2B 适配器（`adapter_dir` 定位模型、加载前哈希校验（`I2P_VERIFY_MODEL=1`）、`legacy` 旧配置迁移、4096/120s 硬限制）。
4. **检查清单**：`开发检查清单.md`。

> ℹ️ **本 Release 的成品与开发包均以可读源码提供**，便于审阅、二次开发与安全审计。开发包含适配器参考源码（含 qwen35 `adapter.py`，不含权重）。

## 快速开始（给成品写一个外挂）

1. 在成品主程序目录下新建 `adapters\<id>\`（与 exe 同级；`<id>` 与 manifest 的 `id` 一致）。
2. 放 `adapter.json`（最小：`{"protocol":1,"id":"<id>","name":"…","version":"0.1.0","entry":"adapter.py"}`）与入口 `adapter.py`，其中必须暴露 `class Adapter`。
3. 实现 `list_models()`、`load_model(model_id)`、`chat(model_id, request)`、`unload()`；需要「添加模型目录」时再加 `"accepts":"directory"` 与 `register_model(path)`。
4. 重启 `看图反推提示词.exe`。启动页「本机模型」下拉/设置页「外挂模型适配器」会出现你的模型；选中并加载即可。
5. 想先验证协议链路：把 `examples\echo` 整个复制为 `adapters\echo\`，重启后在启动页选「回声示例」；无需 GPU、不会联网。

### 最小 `context` 速查

`Adapter(context)` 可读取：`context.id`、`context.state_dir`（专属状态目录，初始化前已创建）、`context.workspace_dir`（仓库根参考）、`context.adapter_dir`（**适配器自身目录；自包含模型/清单请放这里**）、`context.python`。

`chat(model_id, request)` 的 `request` 字段：`system`、`user_text`、`image_data_url`、`max_tokens`、`temperature`、`timeout`；返回值必须是**纯文本**；不接收任何 API Key。

## 开发与验证

本仓库是协议与参考源码资料包，不含完整主程序、模型权重或测试文件；测试图片、测试脚本与运行日志不随仓库发布。

- **最快验证协议**：把 `examples\echo` 复制到主程序目录 `adapters\echo\`，重启主程序，在启动页/设置中选择「回声示例」并加载；它会回显输入文本，用于确认扫描→加载→chat 链路。
- **验证真实模型适配器**：`reference\adapters\hf_vision` 与 `reference\adapters\qwen35` 的 smoke 脚本需要完整主程序代码、`.venv-qwen`（torch/transformers）与模型目录；`qwen35` 模型权重不在本仓库，需自行准备。
- **参考实现**：`reference\app\adapters.py` 是核心适配器管理器源码（扫描/加载/chat/legacy/capabilities），便于理解协议行为；运行完整应用请配合 `img2prompt` 主仓库。
- 请勿在适配器中写入真实 API Key、用户数据或测试图片；本仓库及示例不包含任何真实密钥。

## 协议要点（详细以主文档为准）

| 项 | 说明 |
|---|---|
| 协议版本 | `protocol: 1`（整数） |
| 地址 | `adapter://<id>`；只允许 local 槽位，不能作云端地址 |
| manifest | `adapter.json`：`protocol/id/name/version/description/entry` + 可选 `accepts/capabilities/legacy` |
| 核心方法 | `list_models()`；可选 `register_model(path)`；`load_model(model_id)`；`chat(model_id, request)`；`unload()` |
| 入口约束 | 必须在适配器目录内；导入期只依赖标准库；重依赖惰性导入 |
| 默认模型 | 模型可标 `workspace_default: true`；空 local 时核心优先自动选它，否则唯一模型 |
| 添加目录 | `accepts: "directory"` **且**实现 `register_model` → `can_register=true` |
| 旧地址迁移 | 适配器在 manifest `legacy` 声明；核心 `adapters.legacy_rules()` 通用迁移（qwen35 示例见其 manifest/README） |
| 资源释放 | 切适配器/云端/HTTP 成功后核心 `unload_all()`；`chat()` 必须支持未加载时自动加载 |
| 运行位置 | 与后端**同进程**的本地 Python 代码；不是沙箱，只安装可信模块 |
| 已知限制 | `thinking` 尚未透传、`temperature:false` 不生效、无流式/真正取消、无并发多实例；详见协议文档与 qwen35 README |

## 成品包关系

- `img2prompt-v1.0.0-software.zip`（GitHub Release 分卷合并后）：软件本体（主程序 exe + 可读后端/前端源码 + 便携 runtime + hf_vision 源码；不含 Qwen 模型/适配器）。
- 本 Release 不提供 Qwen3.5-2B 模型外挂成品；Qwen 参考源码与清单仅在本开发包内，不含模型权重。
- 本开发包（`img2prompt-v1.0.0-devkit.zip`）：协议文档 + 参考源码 + 示例；**不是运行软件所需组件**，解压到任意位置查阅即可。

## 版本与许可

- 开发包版本：`v1.0.0`，与主程序 `v1.0.0` / protocol 1 对应；生成日期 2026-12-26。
- 本仓库的协议文档、参考源码、示例与测试资料采用 [MITNC-1.0（MIT + NO CLAUDE）](LICENSE) 许可证（source-available，非 OSI 开源许可证）。请阅读 [LICENSE](LICENSE) 全文；向他人分发或衍生使用时须遵守其中的 NOTICE、NO CLAUDE EXCLUSION 及免责声明。
- 参考源码与协议文档来自 img2prompt 项目源码，适配器代码归项目作者；第三方库/模型遵循各自许可（见主程序 `版本与声明.txt` 与模型 LICENSE）。
- 本开发包不包含任何 API Key、真实 `config.json`、测试图片、截图或运行日志。
