# LLM Chat 模块

现代化的 LLM 聊天插件，用于替换旧的 `deepchat`，支持按群启用、群级人设、独立上下文和 OpenAI 兼容后端。

## 功能概览

- **按群启用/禁用**：`/llm on` 或 `/llm off`
- **自定义人设**：每个群独立的系统提示词，持久化保存
- **独立上下文**：每个群独立存储消息历史，自动根据 token 预算裁剪
- **模型与生成参数**：群内可设置模型、温度、最大输出 token
- **触发方式**：@ 机器人或自定义前缀（默认仅 @），并提供一次性提问命令 `/问`
- **并发保护**：用户冷却 & 群级速率限制，输入长度校验
- **后端对接**：内置 OpenAI 兼容 API（`chat/completions`），支持自定义 base_url
- **持久化**：优先使用 SQLite（`~/.hoshino/llm_chat/llm_chat.db`），若未安装 `aiosqlite` 自动退回 JSON

## 快速开始

1. **配置 API Key**：
   - 环境变量：
     ```bash
     export LLM_CHAT_API_KEY="sk-xxxx"
     export LLM_CHAT_BASE_URL="https://api.openai.com/v1"  # 可选
     export LLM_CHAT_PROVIDER_MODEL="gpt-4o-mini"          # 可选
     ```
   - 或在 `~/.hoshino/llm_chat/config.json` 中配置（参考下文）

2. **加载模块**：在 `hoshino` 配置中启用 `llm_chat` 模块即可。

3. **群内启用**：群管理员或机器人超管发送 `/llm on`。

## 群内指令

| 指令 | 说明 | 权限 |
| ---- | ---- | ---- |
| `/llm on` / `/llm off` | 启用/关闭本群 LLM 聊天 | 群管/群主/超管 |
| `/llm status` / `/llm 状态` | 查看当前配置、历史等 | 所有人 |
| `/llm persona <文本>` / `/llm 人设 <文本>` | 设置人设（系统提示词） | 群管及以上 |
| `/llm reset` / `/llm 重置` | 清空本群上下文 | 群管及以上 |
| `/llm model <名称>` / `/llm 模型 <名称>` | 指定后端模型名称 | 群管及以上 |
| `/llm temp <0-2>` / `/llm 温度 <0-2>` | 设置采样温度 | 群管及以上 |
| `/llm max_tokens <数字>` / `/llm 限制 <数字>` | 设置生成 token 上限 | 群管及以上 |
| `/问 <内容>`（或配置的 ask 前缀） | 一次性提问，不写入历史 | 所有人 |

> ⚠️ 未启用的群仍可使用 `/llm status` 查看配置，但不会触发自动回复。

## 触发方式

- 默认仅在群消息 **@机器人** 时触发。
- 可在配置中通过 `trigger_prefixes` 设置额外前缀（例如 `/ask`）。
- `/问`（`ask_prefixes`）用于一次性提问，不写入历史也不会读取已有上下文。

## 配置优先级

1. 环境变量
2. `~/.hoshino/llm_chat/config.json`
3. 模块内置默认值

示例 `config.json`：

```json
{
  "default_persona": "You are a helpful and neutral assistant.",
  "trigger_prefixes": ["/ask"],
  "ask_prefixes": ["/问", "/ask"],
  "provider": {
    "api_key": "sk-xxxx",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4o-mini"
  },
  "rate_limit": {
    "user_cooldown_seconds": 10,
    "group_requests": 20,
    "group_period_seconds": 300
  }
}
```

## 存储结构

- SQLite 数据库：`~/.hoshino/llm_chat/llm_chat.db`
  - `groups(group_id, enabled, persona, model, temp, max_tokens, updated_at)`
  - `messages(id, group_id, role, content, token_count, created_at)`
- 若缺少 `aiosqlite`，使用 JSON 备份：`~/.hoshino/llm_chat/llm_chat.json`

## 速率与安全

- **用户冷却**：默认同一用户 10 秒内仅响应一次（可配置 `LLM_CHAT_PER_USER_COOLDOWN`）
- **群级限流**：默认 5 分钟 20 次（配置 `LLM_CHAT_PER_GROUP_RPM`、`LLM_CHAT_PER_GROUP_PERIOD`）
- **输入校验**：超过 `max_input_chars`（默认 1500 字符）会返回友好提示
- **错误处理**：后端错误自动重试（指数退避），向群内回报简洁错误信息，日志记录详细诊断数据（不会输出密钥）

## 调试日志

日志标签 `llm_chat.*`：
- `llm_chat.reply` 记录成功请求的 tokens、触发方式等
- `llm_chat.provider.*` 记录后端请求与重试情况
- `llm_chat.toggle / persona / model ...` 记录管理操作

## 迁移说明

该模块不会改动旧的 `deepchat`，可并行存在。建议逐群迁移：
1. 配置好 API 及默认人设
2. 在目标群 `/llm on`
3. 测试 @ 机器人与 `/问` 效果
4. 如需关闭旧模块，自行从配置中移除 `deepchat`

如需扩展新的后端，可在 `provider.py` 中新增实现并注册即可。欢迎进一步 PR！
