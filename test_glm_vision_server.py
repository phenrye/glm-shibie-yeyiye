#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_glm_vision_server.py — 零依赖单元测试（unittest，标准库）"""

import base64
import json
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


if __name__ == "__main__":
    unittest.main()
