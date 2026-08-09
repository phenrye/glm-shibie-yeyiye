# 图片识别 MCP 服务器（智谱 GLM）

为 Claude Code 提供图片识别能力的零依赖 MCP 服务器。主模型（如 DeepSeek，无视觉）遇到图片时，
自动调用本服务器接入智谱视觉模型 `glm-4.6v-flash` 完成识别。

> 冒烟验证记录（2026-08-09）：
> - 远程 URL 路径 ✅（`glm-4.6v-flash`，重试后成功）
> - 本地路径 base64 链路 ✅（`glm-4.6v-flashx` 验证成功）
> - 已知现象：`glm-4.6v-flash` 流量高峰会偶发 HTTP 429「该模型当前访问量过大」，重试或切换 `GLM_VISION_MODEL` 即可。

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
