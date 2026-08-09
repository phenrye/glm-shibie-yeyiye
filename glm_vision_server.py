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
