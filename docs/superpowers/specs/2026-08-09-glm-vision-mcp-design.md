# GLM 图片识别 MCP 服务器 — 设计文档

日期：2026-08-09
状态：已批准

## 背景与目标

用户当前的 Claude Code 主模型为 DeepSeek（`deepseek-v4-flash`），**不具备多模态（图片识别）能力**。目标是为 Claude Code 接入一个 MCP 服务器，当主模型遇到需要识别/解读的图片时，将图片转发给智谱视觉模型 `glm-4.6v-flash` 识别，并把结果作为文本返回给主模型。

技术约束：
- 中国大陆网络环境，**优先零依赖、零安装**，避免 pip/npm 安装被网络问题卡住
- 不修改主模型本身，只新增一个可被主模型调用的 MCP 工具

## 技术方案

- **语言**：Python 3.12（纯标准库：`json`、`base64`、`urllib.request`、`sys`、`os`、`mimetypes`）
- **协议**：MCP stdio 传输，JSON-RPC 2.0，消息为 UTF-8 单行 JSON，以换行符分隔
- **实现方式**：单文件 `glm_vision_server.py`，零第三方依赖
- **注册方式**：`claude mcp add -s user`（用户级全局，写入 `~/.claude.json`）

## 架构

```
Claude Code (DeepSeek 主模型)
    │  MCP stdio（JSON-RPC 2.0）
    ▼
glm_vision_server.py
    │  读取本地图片 → base64；或透传远程 URL
    │  POST /paas/v4/chat/completions（Bearer 认证）
    ▼
智谱 https://open.bigmodel.cn/api/paas/v4/chat/completions
    model = glm-4.6v-flash
```

## 服务器协议实现

服务器需正确响应以下 MCP 方法：

| 方法 | 请求 | 响应 |
|---|---|---|
| `initialize` | 客户端握手 | 返回 `protocolVersion`、`capabilities: {tools:{}}`、`serverInfo` |
| `notifications/initialized` | 通知，无需响应 | 忽略 |
| `tools/list` | 列出工具 | 返回 `recognize_image` 工具定义 |
| `tools/call` | 调用工具 | 返回工具执行结果（文本内容） |
| `ping` | 保活探测 | 返回空 result |

- 读取 stdin：逐行读取 JSON（`sys.stdin` 按 UTF-8 解码）
- 写入 stdout：单行 JSON + `\n`，UTF-8，禁用缓冲
- 未知方法 → 返回 JSON-RPC error（`-32601` Method not found）
- 请求无 `method` → 返回 `-32600` Invalid Request
- 解析失败 → 返回 `-32700` Parse error

## 工具定义

唯一工具 `recognize_image`：

```json
{
  "name": "recognize_image",
  "description": "使用智谱 GLM 视觉模型识别并理解一张图片。支持本地图片路径或 http(s) 图片 URL。可附带问题以获得针对性回答（如 OCR 提取文字、描述内容、识别截图等）。",
  "inputSchema": {
    "type": "object",
    "properties": {
      "image": {
        "type": "string",
        "description": "图片的本地文件路径，或 http(s) 开头的图片 URL"
      },
      "question": {
        "type": "string",
        "description": "可选。针对图片的具体问题，如“提取图片中的全部文字”",
        "default": "请详细描述这张图片的内容"
      }
    },
    "required": ["image"]
  }
}
```

## 数据流（tools/call）

1. 解析参数：`image`（必填）、`question`（可选，默认"请详细描述这张图片的内容"）
2. 判断 `image` 类型：
   - 以 `http://` 或 `https://` 开头 → 作为远程 URL，直接透传给智谱
   - 否则视为本地路径：
     - 检查文件存在、是文件
     - 检查扩展名在白名单 `{jpg,jpeg,png,gif,webp,bmp}` 内
     - 检查大小 ≤ 5MB（智谱单图限制）
     - 读取字节 → base64 → 构造 `data:image/<ext>;base64,<data>`
3. 组装智谱视觉请求体：

```json
{
  "model": "glm-4.6v-flash",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "<图片url或base64数据url>"}},
        {"type": "text", "text": "<question>"}
      ]
    }
  ],
  "max_tokens": 2048,
  "temperature": 0.8
}
```

4. `POST https://open.bigmodel.cn/api/paas/v4/chat/completions`
   - Header：`Authorization: Bearer <ZHIPU_API_KEY>`、`Content-Type: application/json`
5. 提取 `choices[0].message.content`，作为 MCP 工具结果返回（`isError: false`）
6. 异常/失败 → 返回 `isError: true` 的文本结果，内容为可读的错误信息

## 环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ZHIPU_API_KEY` | 无（必填） | 智谱 API Key，由 MCP 配置注入 |
| `GLM_VISION_MODEL` | `glm-4.6v-flash` | 覆盖使用的视觉模型 |

## 错误处理

| 场景 | 处理 |
|---|---|
| 文件不存在 | 返回错误："图片文件不存在: <path>" |
| 非白名单扩展名 | 返回错误并列出支持的格式 |
| 图片 > 5MB | 返回错误，提示智谱单图限制 |
| 图片读取失败 | 返回带系统异常的读错误信息 |
| 智谱 API 非 200 | 透出 `error.code` + `error.message` |
| 网络异常 | 返回带异常信息的错误提示 |
| 响应无有效内容 | 返回"未获得识别结果"提示 |

## 配置与注册

用户级全局注册（写入 `~/.claude.json`）：

```
claude mcp add -s user glm-vision -- \
  python "D:\claudecode1\接入glm v4.6flash\glm_vision_server.py"
```

> 注：API Key 通过后续 `claude mcp add -s user ... -e ZHIPU_API_KEY=<key>` 形式注入，
> 或手动在 `~/.claude.json` 的 `mcpServers.glm-vision.env` 中配置。

## 使用方式

用户在任何目录的 Claude Code 对话中：
- 给出本地图片路径，如"帮我看一下 `D:/截图/报错.png` 里写了什么"
- 或给出图片 URL

DeepSeek 主模型识别到需要看图时，自动调用 `recognize_image` 工具并把 GLM 返回的文本整理给用户。

## 验证方式

- 单元验证：直接用 `echo` 模拟 MCP JSON-RPC 消息管道进服务器，检查 `tools/list` 与一次本地图片 `tools/call` 的返回
- 注册验证：`claude mcp list` 能看到 `glm-vision`；在 Claude Code 中实际发一张图片测试

## 非目标（YAGNI）

- 不做多图对比工具（单工具 + question 参数已覆盖）
- 不做文件/视频/音频理解
- 不做流式输出
- 不做本地缓存
- 不引入第三方 MCP SDK 依赖
