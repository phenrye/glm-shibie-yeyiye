# GLM 图片识别 MCP 服务器 — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: 使用 superpowers:executing-plans 逐任务执行本计划（目录非 git 仓库，改用 executing-plans 而非 subagent-driven-development）。步骤使用复选框（`- [ ]`）跟踪。

**Goal:** 为 Claude Code 交付一个零依赖的 Python MCP 服务器，使主模型（DeepSeek，无视觉）遇到图片时通过工具调用接入智谱 `glm-4.6v-flash` 完成图片识别。

**Architecture:** 单文件纯标准库 MCP stdio 服务器（JSON-RPC 2.0，逐行读写），暴露唯一工具 `recognize_image`。`tools/call` 时读取本地图片为 base64 数据 URL（远程 URL 透传），POST 到智谱 `https://open.bigmodel.cn/api/paas/v4/chat/completions`，返回模型文本。

**Tech Stack:** Python 3.12 标准库（`json`、`base64`、`os`、`sys`、`urllib.request`、`unittest`），零第三方依赖。

## Global Constraints

- **零第三方依赖**：服务器与测试只用 Python 标准库，不得引入 pip/npm 包。
- **主 shell 为 PowerShell**：本计划中的命令行均按 PowerShell 语法给出。
- **模型默认 `glm-4.6v-flash`**，可被环境变量 `GLM_VISION_MODEL` 覆盖。
- **API Key**：仅通过环境变量 `ZHIPU_API_KEY` 注入，不硬编码进任何代码文件。
- **智谱限制**：单图 ≤5MB、≤6000×6000，支持扩展名 `{jpg,jpeg,png,gif,webp,bmp}`。
- **当前目录非 git 仓库**：各任务末尾的提交步骤可跳过；如需版本跟踪可在执行前 `git init`（需用户同意）。
- **协议版本**：`initialize` 响应回显客户端请求的 `protocolVersion`，缺失时默认 `2025-06-18`。

---

### Task 1: 编写服务器与核心单元测试

**Files:**
- Create: `D:\claudecode1\接入glm v4.6flash\glm_vision_server.py`
- Create: `D:\claudecode1\接入glm v4.6flash\test_glm_vision_server.py`

**Interfaces:**
- Produces: `get_api_key() -> str`、`get_model() -> str`、`is_remote_url(text: str) -> bool`、`build_image_data_url(path: str) -> str`、`resolve_image_url(image: str) -> str`、`build_payload(model, image_url, question) -> dict`、`call_zhipu(payload, api_key) -> str`、`handle_message(msg) -> dict|None`、`handle_tool_call(name, arguments) -> (str, bool)`、`serve(reader, writer)`、`main()`。常量 `TOOLS`、`DEFAULT_QUESTION`。

- [ ] **Step 1: 写入服务器主文件**

写入 `glm_vision_server.py`（完整实现，全部任务共用一个文件）：

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""glm_vision_server.py

图片识别 MCP 服务器（零第三方依赖，纯 Python 标准库）。

通过 MCP stdio 协议与 Claude Code 通信；收到 tools/call 后，
把图片（本地路径或 URL）转发给智谱视觉模型 glm-4.6v-flash 识别，
并以文本返回结果。

环境变量:
  ZHIPU_API_KEY     必填。智谱 API Key。
  GLM_VISION_MODEL  可选。默认 glm-4.6v-flash。
"""

import base64
import json
import os
import sys
import urllib.error
import urllib.request

ZHIPU_API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
DEFAULT_QUESTION = "请详细描述这张图片的内容"
DEFAULT_MODEL = "glm-4.6v-flash"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
EXT_TO_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 智谱单图限制 5M
DEFAULT_PROTOCOL_VERSION = "2025-06-18"


# ---------- 配置 ----------

def get_api_key() -> str:
    key = os.environ.get("ZHIPU_API_KEY", "").strip()
    if not key:
        raise RuntimeError("缺少环境变量 ZHIPU_API_KEY")
    return key


def get_model() -> str:
    return (os.environ.get("GLM_VISION_MODEL") or DEFAULT_MODEL).strip()


# ---------- 图片处理 ----------

def is_remote_url(text: str) -> bool:
    return text.startswith("http://") or text.startswith("https://")


def build_image_data_url(path: str) -> str:
    """读取本地图片，返回 data:image/<mime>;base64,... 数据 URL。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"图片文件不存在: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"不支持的图片格式 {ext or '(无扩展名)'}，支持: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    size = os.path.getsize(path)
    if size > MAX_IMAGE_BYTES:
        raise ValueError(f"图片超过 5MB 限制（实际 {size} 字节），请压缩后再试")
    with open(path, "rb") as f:
        data = f.read()
    mime = EXT_TO_MIME[ext]
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def resolve_image_url(image: str) -> str:
    """远程 URL 原样透传；本地路径转 base64 数据 URL。"""
    if is_remote_url(image):
        return image
    return build_image_data_url(image)


# ---------- 智谱 API ----------

def build_payload(model: str, image_url: str, question: str) -> dict:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": question},
                ],
            }
        ],
        "max_tokens": 2048,
        "temperature": 0.8,
        "stream": False,
    }


def call_zhipu(payload: dict, api_key: str) -> str:
    """调用智谱对话补全 API，返回模型文本。失败抛异常。"""
    req = urllib.request.Request(
        ZHIPU_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("智谱 API 未返回有效内容")
    content = choices[0].get("message", {}).get("content")
    if not content:
        raise RuntimeError("智谱 API 未返回有效文本内容")
    return content


# ---------- 工具 ----------

TOOLS = [
    {
        "name": "recognize_image",
        "description": (
            "使用智谱 GLM 视觉模型识别并理解一张图片。支持本地图片路径或 http(s) 图片 URL。"
            "可附带问题以获得针对性回答（如提取图片中的全部文字、描述内容、识别截图等）。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": "图片的本地文件路径，或 http(s) 开头的图片 URL",
                },
                "question": {
                    "type": "string",
                    "description": "可选。针对图片的具体问题，如“提取图片中的全部文字”",
                },
            },
            "required": ["image"],
        },
    }
]


def handle_tool_call(name: str, arguments: dict):
    """执行工具。返回 (内容文本, is_error 布尔)。"""
    if name != "recognize_image":
        return f"未知工具: {name}", True
    image = (arguments.get("image") or "").strip()
    question = (arguments.get("question") or "").strip() or DEFAULT_QUESTION
    if not image:
        return "错误: 缺少必填参数 image（图片路径或 URL）", True
    try:
        image_url = resolve_image_url(image)
        payload = build_payload(get_model(), image_url, question)
        result = call_zhipu(payload, get_api_key())
        return result, False
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", {}).get("message", detail)
        except json.JSONDecodeError:
            pass
        return f"智谱 API 错误 (HTTP {e.code}): {detail}", True
    except urllib.error.URLError as e:
        return f"网络错误: {e.reason}", True
    except Exception as e:
        return f"错误: {e}", True


# ---------- MCP 协议 ----------

def make_error(msg_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle_message(msg: dict):
    """处理一条 JSON-RPC 消息。返回响应 dict；通知类返回 None（无需响应）。"""
    if not isinstance(msg, dict) or "method" not in msg:
        return make_error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
    method = msg["method"]
    msg_id = msg.get("id")

    if method == "initialize":
        params = msg.get("params") or {}
        requested = params.get("protocolVersion")
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": requested or DEFAULT_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "glm-vision-mcp", "version": "1.0.0"},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        arguments = params.get("arguments") or {}
        content, is_error = handle_tool_call(name, arguments)
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": content}],
                "isError": is_error,
            },
        }
    return make_error(msg_id, -32601, "Method not found")


def serve(reader, writer):
    """stdio 主循环：逐行读取 JSON-RPC 消息并写出响应。"""
    for raw in reader:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            resp = make_error(None, -32700, "Parse error")
        else:
            resp = handle_message(msg)
        if resp is not None:
            writer.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            writer.flush()


def main():
    serve(sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 写入测试文件（核心部分）**

写入 `test_glm_vision_server.py`（本任务先含核心测试，Task 2 再追加协议层测试）：

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_glm_vision_server.py — 零依赖单元测试（unittest，标准库）"""

import base64
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glm_vision_server as gvs


class TestImageUrl(unittest.TestCase):
    def test_remote_url_passthrough(self):
        url = "https://example.com/a.png"
        self.assertEqual(gvs.resolve_image_url(url), url)

    def test_local_path_encoded(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"\x89PNG\r\n\x1a\nFAKE")
            path = f.name
        try:
            data_url = gvs.resolve_image_url(path)
        finally:
            os.unlink(path)
        self.assertTrue(data_url.startswith("data:image/png;base64,"))
        payload = data_url.split(",", 1)[1]
        self.assertEqual(base64.b64decode(payload), b"\x89PNG\r\n\x1a\nFAKE")

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            gvs.build_image_data_url("Z:/definitely/not/exists.png")

    def test_unsupported_extension(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"not an image")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                gvs.build_image_data_url(path)
        finally:
            os.unlink(path)

    def test_oversize(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"x")
            path = f.name
        try:
            with mock.patch.object(gvs, "MAX_IMAGE_BYTES", 0):
                with self.assertRaises(ValueError):
                    gvs.build_image_data_url(path)
        finally:
            os.unlink(path)


class TestPayload(unittest.TestCase):
    def test_build_payload(self):
        p = gvs.build_payload("glm-4.6v-flash", "data:image/png;base64,AAAA", "里面写了什么")
        self.assertEqual(p["model"], "glm-4.6v-flash")
        content = p["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        self.assertEqual(content[0]["image_url"]["url"], "data:image/png;base64,AAAA")
        self.assertEqual(content[1], {"type": "text", "text": "里面写了什么"})


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 3: 运行核心测试确认通过**

```powershell
cd "D:\claudecode1\接入glm v4.6flash"
python -m unittest test_glm_vision_server -v
```

Expected: `TestImageUrl` 的 5 个用例 + `TestPayload` 的 1 个用例全部 `ok`，输出 `Ran 6 tests ... OK`。

- [ ] **Step 4: 提交（可选）**

当前目录非 git 仓库，可跳过。如需跟踪：先 `git init` 再 `git add glm_vision_server.py test_glm_vision_server.py && git commit -m "feat: 图片识别 MCP 服务器核心与测试"`。

---

### Task 2: 协议层测试补全并全部通过

**Files:**
- Modify: `D:\claudecode1\接入glm v4.6flash\test_glm_vision_server.py`（追加三个测试类）

**Interfaces:**
- Consumes: `handle_message`、`handle_tool_call`、`make_error`、`serve`、`call_zhipu`、`TOOLS`（Task 1 已产出）
- Produces: 协议层行为验证（initialize / tools/list / tools/call / ping / 通知 / 错误 / stdio 主循环）

- [ ] **Step 1: 追加协议层测试**

在 `test_glm_vision_server.py` 末尾、`if __name__ == "__main__":` 之前追加：

```python
class TestProtocol(unittest.TestCase):
    def test_initialize(self):
        resp = gvs.handle_message({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {}},
        })
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"]["serverInfo"]["name"], "glm-vision-mcp")
        self.assertEqual(resp["result"]["protocolVersion"], "2025-06-18")

    def test_tools_list(self):
        resp = gvs.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = resp["result"]["tools"]
        self.assertEqual(tools[0]["name"], "recognize_image")
        self.assertIn("image", tools[0]["inputSchema"]["required"])

    def test_ping(self):
        resp = gvs.handle_message({"jsonrpc": "2.0", "id": 3, "method": "ping"})
        self.assertEqual(resp["result"], {})

    def test_initialized_notification_returns_none(self):
        self.assertIsNone(
            gvs.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )

    def test_unknown_method(self):
        resp = gvs.handle_message({"jsonrpc": "2.0", "id": 4, "method": "bogus/method"})
        self.assertEqual(resp["error"]["code"], -32601)

    def test_invalid_request(self):
        resp = gvs.handle_message({"jsonrpc": "2.0", "id": 5})
        self.assertEqual(resp["error"]["code"], -32600)


class TestToolCall(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"ZHIPU_API_KEY": "test-key"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_missing_image(self):
        content, is_error = gvs.handle_tool_call("recognize_image", {})
        self.assertTrue(is_error)
        self.assertIn("缺少必填参数", content)

    def test_success(self):
        with mock.patch.object(gvs, "call_zhipu", return_value="这是一张猫的图片") as m:
            content, is_error = gvs.handle_tool_call(
                "recognize_image",
                {"image": "https://cdn.bigmodel.cn/static/logo/register.png", "question": "这是什么"},
            )
        self.assertFalse(is_error)
        self.assertEqual(content, "这是一张猫的图片")
        payload, key = m.call_args[0]
        self.assertEqual(payload["model"], "glm-4.6v-flash")
        self.assertEqual(key, "test-key")

    def test_api_error(self):
        with mock.patch.object(gvs, "call_zhipu", side_effect=RuntimeError("boom")):
            content, is_error = gvs.handle_tool_call(
                "recognize_image", {"image": "https://example.com/x.png"}
            )
        self.assertTrue(is_error)
        self.assertIn("boom", content)

    def test_unknown_tool(self):
        content, is_error = gvs.handle_tool_call("no_such_tool", {})
        self.assertTrue(is_error)
        self.assertIn("未知工具", content)


class TestServe(unittest.TestCase):
    def test_serve_tools_list(self):
        import io
        reader = io.BytesIO(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n')
        writer = io.BytesIO()
        gvs.serve(reader, writer)
        resp = json.loads(writer.getvalue().decode("utf-8").strip())
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"]["tools"][0]["name"], "recognize_image")

    def test_serve_parse_error(self):
        import io
        reader = io.BytesIO(b"not-json\n")
        writer = io.BytesIO()
        gvs.serve(reader, writer)
        resp = json.loads(writer.getvalue().decode("utf-8").strip())
        self.assertEqual(resp["error"]["code"], -32700)

    def test_serve_multiple_messages(self):
        import io
        reader = io.BytesIO(
            b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'
            b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
            b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}\n'
        )
        writer = io.BytesIO()
        gvs.serve(reader, writer)
        lines = [l for l in writer.getvalue().decode("utf-8").split("\n") if l]
        self.assertEqual(len(lines), 2)  # ping 和 tools/list 有响应，notification 无
        self.assertEqual(json.loads(lines[0])["result"], {})
        self.assertEqual(json.loads(lines[1])["result"]["tools"][0]["name"], "recognize_image")
```

并在文件顶部 import 区补充 `import json`（与 `import io` 一样可放在类内，`json` 在文件头统一加一行）：

```python
import json
```

- [ ] **Step 2: 运行全部测试确认通过**

```powershell
cd "D:\claudecode1\接入glm v4.6flash"
python -m unittest test_glm_vision_server -v
```

Expected: 全部用例（6 核心 + 6 协议 + 4 工具调用 + 3 serve = 19 个）`ok`，输出 `Ran 19 tests ... OK`。

- [ ] **Step 3: 提交（可选）**

非 git 仓库可跳过；如已 init：`git add test_glm_vision_server.py && git commit -m "test: MCP 协议层测试"`。

---

### Task 3: 端到端冒烟（真实 API 调用）

**Files:**
- 无新建文件；用真实智谱 API 验证整个链路。

**Interfaces:**
- Consumes: `glm_vision_server.py`（Task 1 产出）
- Produces: 真实链路可用性证据（远程 URL 路径 + 可选本地文件路径）

- [ ] **Step 1: 用远程图片 URL 冒烟测试**

```powershell
cd "D:\claudecode1\接入glm v4.6flash"
$env:ZHIPU_API_KEY = "<你的智谱APIKey>"
@'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"recognize_image","arguments":{"image":"https://cdn.bigmodel.cn/static/logo/register.png","question":"这张图片是什么？用一句话描述"}}}
'@ | python glm_vision_server.py
```

Expected: 输出三行 JSON——前两行是 initialize 与 tools/call 的正常响应，最后一行 `tools/call` 响应的 `result.content[0].text` 为 GLM 对该图片的描述文本，`isError: false`。

> 说明：`https://cdn.bigmodel.cn/static/logo/register.png` 是智谱官方文档示例图；`bigmodel.cn` 为国内域名，无需代理。

- [ ] **Step 2: （可选）用本地图片冒烟测试**

准备一张本地图片（如 `D:\截图\test.png`），替换上面的 `image` 参数为本地路径后重跑，确认 base64 数据 URL 路径同样可用。

- [ ] **Step 3: 记录结果**

在 README 中记录冒烟测试结果（Task 4 写 README 时填入实际观察）。

---

### Task 4: README 与用户级注册

**Files:**
- Create: `D:\claudecode1\接入glm v4.6flash\README.md`
- Modify: `~/.claude.json`（通过 `claude mcp add --scope user` 写入，用户已同意用户级全局注册）

**Interfaces:**
- Consumes: `glm_vision_server.py`（Task 1 产出）、Task 3 冒烟结果
- Produces: 使用文档 + 全局可用的 MCP 服务器

- [ ] **Step 1: 写入 README.md**

```markdown
# 图片识别 MCP 服务器（智谱 GLM）

为 Claude Code 提供图片识别能力的零依赖 MCP 服务器。主模型（如 DeepSeek，无视觉）遇到图片时，
自动调用本服务器接入智谱视觉模型 `glm-4.6v-flash` 完成识别。

## 文件

| 文件 | 说明 |
|---|---|
| `glm_vision_server.py` | MCP 服务器主文件（纯标准库，零依赖） |
| `test_glm_vision_server.py` | 单元测试（`python -m unittest test_glm_vision_server -v`） |

## 注册

已注册为**用户级全局** MCP（写入 `~/.claude.json`）：

```
claude mcp add --scope user glm-vision \
  -e ZHIPU_API_KEY=<你的智谱APIKey> \
  -- python "D:\claudecode1\接入glm v4.6flash\glm_vision_server.py"
```

查看/检查：

```
claude mcp list
claude mcp get glm-vision
```

> **注册后需要重启 Claude Code**（新开一个会话）才能加载新的 MCP 服务器。

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ZHIPU_API_KEY` | （必填） | 智谱 API Key |
| `GLM_VISION_MODEL` | `glm-4.6v-flash` | 可切换视觉模型，如 `glm-4.6v-flashx`、`glm-4.6v` |

## 用法

在任何 Claude Code 会话中，给出图片路径或 URL，例如：

> 帮我看一下 `D:\截图\报错.png` 里写了什么

主模型识别到需要看图时，会自动调用 `recognize_image` 工具。

支持的输入：
- 本地图片路径（`.jpg/.jpeg/.png/.gif/.webp/.bmp`，单图 ≤5MB）
- `http(s)` 图片 URL

## 限制

- 单图 ≤5MB、≤6000×6000（智谱限制）
- 不支持多图对比（可用 question 参数对单图提问）
- 不支持视频/文件/音频
```

- [ ] **Step 2: 注册 MCP 服务器（用户级全局）**

```powershell
claude mcp add --scope user glm-vision -e ZHIPU_API_KEY=<你的智谱APIKey> -- python "D:\claudecode1\接入glm v4.6flash\glm_vision_server.py"
```

Expected: 输出注册成功信息（如 `Added MCP server "glm-vision"`）。

- [ ] **Step 3: 验证注册**

```powershell
claude mcp list
claude mcp get glm-vision
```

Expected: `claude mcp list` 中可见 `glm-vision`；`claude mcp get` 显示 command 为 `python`、args 指向 `glm_vision_server.py`，env 含 `ZHIPU_API_KEY`。

- [ ] **Step 4: 提交（可选）**

非 git 仓库可跳过；如已 init：`git add README.md && git commit -m "docs: 使用说明与注册"`。

---

## Self-Review

**规格覆盖检查：**
- 架构（stdlib stdio 服务器）→ Task 1 ✅
- `recognize_image` 工具（本地路径/URL + 可选问题）→ Task 1 ✅
- base64 数据 URL / URL 透传 → Task 1 `resolve_image_url` ✅
- 错误处理（缺文件/扩展名/超 5M/API 错误/网络错误/未知方法）→ Task 1 代码 + Task 2 测试 ✅
- 环境变量 `ZHIPU_API_KEY`、`GLM_VISION_MODEL` → Task 1 + Task 4 ✅
- 用户级全局注册 → Task 4 ✅
- 验证（stdio 模拟 + 真实调用）→ Task 2、Task 3 ✅

**占位符扫描：** 无 TBD/TODO；所有代码块为完整可运行代码；`<你的智谱APIKey>` 为执行期参数（不落盘到代码）。

**类型一致性：** `handle_message` 返回 `dict|None`，`handle_tool_call` 返回 `(str, bool)`，`serve(reader, writer)` 签名在 Task 1 定义、Task 2 测试使用，名称一致。`TOOLS` 常量被 `handle_message` 的 `tools/list` 分支引用，一致。
