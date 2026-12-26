# echo 最小示例适配器

这是 protocol 1 的最小可运行示例：不加载真实模型、不联网，只回显 `user_text`。
用于验证 manifest → 扫描 → 加载 → `adapter://echo` chat 的完整链路。

## 安装到成品便携版

1. 把整个 `echo` 文件夹复制到主程序目录的 `adapters\echo\`：
   `看图反推提示词-v1.0.0\adapters\echo\adapter.json`、`adapter.py`。
2. 重启 `看图反推提示词.exe`。
3. 启动页「本机模型」下拉应出现「回声示例」；选中后点击「本机模型」，
   加载成功进入工作区，上传一张图片即可看到「回声：…」的返回结果。
   （echo 不支持真实视觉，只验证协议；不要用于正式反推。）

它不设 `"accepts": "directory"`，所以不会出现在「选择模型目录…」的适配器列表里，
也不会显示「添加模型目录」按钮。

## 在源码环境测试

仓库完整源码中（`D:\img2prompt` 或新的源码检出），把本目录复制到
`adapters\echo\`，然后：

```powershell
# 1) 扫描应显示 echo 模型（轻量环境 .venv 即可）
.\.venv\Scripts\python.exe -c "from app import adapters; print([(a['id'], a['models_count'], a['error']) for a in adapters.scan()['adapters']])"

# 2) 用 manager 直接验证 load + chat
.\.venv\Scripts\python.exe -c "from app import adapters; adapters.load('adapter://echo','echo-1'); print(adapters.chat('adapter://echo','echo-1','sys','你好',None,{},30))"
```

也可以把临时目录设为 `I2P_ADAPTER_DIR` 指向只含 `echo` 的目录，避免改动真实 `adapters/`：

```powershell
$env:I2P_ADAPTER_DIR = 'D:\临时适配器目录'   # 里面放 echo\adapter.json 与 adapter.py
$env:I2P_ADAPTER_STATE_DIR = 'D:\临时状态目录'
```

`I2P_ADAPTER_DIR` 会替换默认扫描根目录；验证后务必删除该环境变量。

## 从示例继续开发

- 加真实模型：在 `load_model()` 内惰性导入 torch/transformers 等重依赖，加载后保存到实例；
  `chat()` 必须在未加载时能自动加载（`_ensure_loaded_locked` 模式，见
  `reference\adapters\hf_vision\adapter.py`）。
- 需要「添加模型目录」：manifest 加 `"accepts": "directory"`，并实现 `register_model(path)`；
  参考 hf_vision 的路径校验、登记记录持久化（写 `context.state_dir`）与原子写。
- 需要旧地址迁移：manifest 加 `"legacy"`（当前只有 qwen35 使用），规则由核心通用执行。
- 详细字段与生命周期见 `reference\adapters\README.md`；检查项见 `开发检查清单.md`。
