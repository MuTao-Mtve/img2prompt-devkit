# -*- coding: utf-8 -*-
"""最小外挂适配器模板：一个内置 mock 模型，不调用真实模型、不联网。

用法：把本目录复制为软件目录下的 adapters/echo/，重启软件，
启动页「本机模型」或设置页的外挂适配器中会出现「回声示例适配器」。
它不是产品模型，只用于验证 manifest、扫描、加载与 chat 链路。
"""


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
        # 真实适配器应校验/解码 request["image_data_url"]，并在本函数内调用模型；
        # request 还包含 system / user_text / max_tokens / temperature / timeout。
        return "回声：" + str(request.get("user_text", ""))

    def unload(self):
        return None
