# img2prompt-devkit

**img2prompt 的外挂模型适配器开发资料（protocol 1）**：协议规范、manifest schema、开发检查清单、最小示例与参考实现。

![License](https://img.shields.io/badge/License-MIT-green) ![Protocol](https://img.shields.io/badge/protocol-1-blue) ![Platform](https://img.shields.io/badge/platform-Windows%20x64-0078D4)

> 配套软件本体：[MuTao-Mtve/img2prompt](https://github.com/MuTao-Mtve/img2prompt)
> 本仓库只包含协议和开发资料，**不是可运行的软件本体**，不含模型权重、测试图片、测试脚本或 API Key。
> 本次发布不提供 Qwen3.5-2B 模型或 Qwen 外挂成品；`reference/adapters/qwen35` 仅为 protocol 1 参考源码与清单（不含权重）。

## 仓库内容

| 路径 | 内容 |
|---|---|
| [`reference/adapters/README.md`](reference/adapters/README.md) | **外挂接口协议（protocol 1）主文档**：manifest、context、方法契约、`adapter://`、扫描/激活/分析流程、最小示例、安全与限制 |
| [`reference/adapters/hf_vision/`](reference/adapters/hf_vision) | 参考适配器：登记 Hugging Face 视觉模型目录，`accepts:"directory"` + `register_model`、状态持久化、HF 懒加载 |
| [`reference/adapters/qwen35/`](reference/adapters/qwen35) | 参考适配器：自包含目录、加载前哈希校验、`legacy` 旧配置迁移、4096 token / 120s 硬限制（**不含模型权重**） |
| [`reference/app/adapters.py`](reference/app/adapters.py) | 核心适配器管理器参考实现：扫描、实例复用、加载、chat 路由、capabilities、legacy 规则 |
| [`examples/echo/`](examples/echo) | 最小可运行模板（不加载模型，只回显 `user_text`） |
| [`manifest.schema.json`](manifest.schema.json) | `adapter.json` 的 JSON Schema（draft 2020-12） |
| [`开发检查清单.md`](开发检查清单.md) | 适配器开发/验收/打包逐项检查 |
| [`LICENSE`](LICENSE) | MIT 许可证 |

## 快速开始

### 1. 先跑通最小示例

1. 把 [`examples/echo/`](examples/echo) 整个复制到主程序目录的 `adapters/echo/`（与 `看图反推提示词.exe` 同级）。
2. 重启主程序；启动页「本机模型」或设置页「外挂模型适配器」应出现「回声示例」。
3. 选中并加载，上传任意图片即可看到「回声：…」；它不加载模型、不联网，只验证 扫描 → 加载 → chat 链路。

### 2. 写自己的适配器

```text
adapters/
└─ my-adapter/
   ├─ adapter.json     # protocol / id / name / version / entry
   └─ adapter.py       # class Adapter
```

```json
{
  "protocol": 1,
  "id": "my-adapter",
  "name": "我的适配器",
  "version": "0.1.0",
  "entry": "adapter.py"
}
```

入口 `adapter.py` 必须暴露 `class Adapter`，至少实现：

- `list_models()` — 返回模型条目（`id`、`name`、`description`、`architecture`、`size_mb`，可带 `workspace_default`）
- `load_model(model_id)` — 懒加载模型（重依赖在函数内导入）
- `chat(model_id, request)` — 返回**纯文本**；请求含 `system`、`user_text`、`image_data_url`、`max_tokens`、`temperature`、`timeout`；**必须支持未加载时自动加载**
- `unload()` — 释放显存/模型资源

需要「选择模型目录」时：manifest 加 `"accepts": "directory"` 并实现 `register_model(path)`，参考 `hf_vision`。

完整字段、错误处理、安全与生命周期说明见 [`reference/adapters/README.md`](reference/adapters/README.md)；提交前对照 [`开发检查清单.md`](开发检查清单.md)。

## 协议要点

| 项 | 说明 |
|---|---|
| 协议版本 | `protocol: 1`（必须是整数） |
| 地址 | `adapter://<id>`；仅 local 槽位，不能作云端地址 |
| manifest | `adapter.json`：`protocol/id/name/version/description/entry`，可选 `accepts` / `capabilities` / `legacy` |
| 入口约束 | 必须位于适配器目录内；导入期只依赖标准库；重依赖惰性导入；适配器与后端同进程，**不是沙箱** |
| 默认模型 | 模型可标 `workspace_default: true`；空 local 时核心优先自动选它，否则唯一模型 |
| 旧地址迁移 | 适配器在 manifest `legacy` 声明，核心 `adapters.legacy_rules()` 通用迁移（示例见 qwen35 manifest） |
| 资源释放 | 切适配器/云端/HTTP 成功后核心 `unload_all()`；`chat()` 必须支持自动加载 |
| 已知限制 | `thinking` 尚未透传、`temperature:false` 暂不生效、无流式/真正取消/并发多实例 |

## 开发与验证

- 本仓库是协议与参考源码资料包，不含主程序完整源码、模型权重或测试文件；测试图片、测试脚本与运行日志不随仓库发布。
- 验证协议最快的办法是 `examples/echo`；参考适配器的 smoke 脚本需要完整主程序、`.venv-qwen`（torch/transformers）与模型目录，`qwen35` 权重需自行准备。
- 请勿在适配器中写入真实 API Key、用户数据或测试图片；仓库及示例不含任何真实密钥。

## 目录结构

```text
img2prompt-devkit/
├─ LICENSE
├─ README.md
├─ 开发检查清单.md
├─ manifest.schema.json
├─ examples/
│  └─ echo/                     adapter.json / adapter.py / README.md
└─ reference/
   ├─ adapters/
   │  ├─ README.md              protocol 1 主文档
   │  ├─ hf_vision/             参考适配器（源码 + README + smoke）
   │  └─ qwen35/                参考适配器 + manifest/legacy 示例 + 工具（无权重）
   └─ app/
      └─ adapters.py            核心适配器管理器参考实现
```

## 许可

本仓库的协议文档、参考源码、示例与资料采用 [MIT 许可证](LICENSE)（Copyright (c) 2026 MuTao）。请阅读 [LICENSE](LICENSE) 全文。

参考源码与协议文档来自 img2prompt 项目；第三方库/模型遵循各自许可（见主程序 `版本与声明.txt` 与模型 LICENSE）。
