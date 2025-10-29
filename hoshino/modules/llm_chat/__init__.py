import asyncio
import math
import time
from collections import defaultdict, deque
from datetime import datetime
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from hoshino import Service, priv
from hoshino.typing import CQEvent

from .config import LLMChatConfig, load_config
from .prompts import (
    CONTEXT_OVERFLOW,
    USER_INPUT_OVERFLOW,
    PromptAssemblyResult,
    PromptOverflowError,
    TokenCounter,
    assemble_prompt,
)
from .provider import ProviderError, create_provider
from .storage import GroupSettings, MessageRecord, StorageDefaults, create_storage

CONFIG: LLMChatConfig = load_config()

sv = Service(
    "llm_chat",
    manage_priv=priv.ADMIN,
    enable_on_default=True,
    visible=True,
    help_="LLM聊天：/llm status 查看状态，/llm on/off 启用或关闭。",
)

STORAGE = create_storage(
    StorageDefaults(
        persona=CONFIG.default_persona,
        model=CONFIG.default_model,
        temperature=CONFIG.default_temperature,
        max_tokens=CONFIG.default_max_tokens,
    )
)
TOKEN_COUNTER = TokenCounter()
PROVIDER = create_provider(
    CONFIG.provider,
    logger=sv.logger,
    backoff_initial=CONFIG.backoff_initial,
    backoff_max=CONFIG.backoff_max,
)


def _schedule_initialization() -> None:
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    task = STORAGE.init()
    if loop.is_running():
        loop.create_task(task)
    else:
        loop.run_until_complete(task)


_schedule_initialization()

# rate limit state
_user_cooldowns: Dict[Tuple[int, int], float] = {}
_group_windows: Dict[int, Deque[float]] = defaultdict(deque)

# command aliases
COMMAND_ALIASES = tuple(CONFIG.command_aliases) if CONFIG.command_aliases else ("/llm",)
COMMAND_KEYWORDS = {
    "on": "enable",
    "enable": "enable",
    "start": "enable",
    "启用": "enable",
    "开启": "enable",
    "off": "disable",
    "disable": "disable",
    "stop": "disable",
    "关闭": "disable",
    "关": "disable",
    "status": "status",
    "状态": "status",
    "狀態": "status",
    "persona": "persona",
    "人设": "persona",
    "人設": "persona",
    "人格": "persona",
    "reset": "reset",
    "重置": "reset",
    "清除": "reset",
    "清空": "reset",
    "model": "model",
    "模型": "model",
    "temp": "temperature",
    "temperature": "temperature",
    "温度": "temperature",
    "max_tokens": "max_tokens",
    "tokens": "max_tokens",
    "限制": "max_tokens",
    "上限": "max_tokens",
    "limit": "max_tokens",
}

HELP_TEXT = (
    "LLM聊天指令：\n"
    " /llm on|off —— 启用或关闭本群（管理员）\n"
    " /llm status —— 查看当前状态\n"
    " /llm persona <文本> —— 设置人设（管理员）\n"
    " /llm reset —— 清空上下文（管理员）\n"
    " /llm model <名称> —— 指定模型（管理员）\n"
    " /llm temp <0-2> —— 设置温度（管理员）\n"
    " /llm max_tokens <数字> —— 设置生成上限（管理员）\n"
    " /问 <内容> —— 临时提问（若启用，不写入历史）"
)


def _now_ts() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _check_user_rate(gid: int, uid: int, now_ts: float) -> Tuple[bool, float]:
    ready_at = _user_cooldowns.get((gid, uid), 0.0)
    if now_ts < ready_at:
        return False, ready_at - now_ts
    return True, 0.0


def _mark_user_rate(gid: int, uid: int, now_ts: float) -> Optional[float]:
    key = (gid, uid)
    previous = _user_cooldowns.get(key)
    cooldown = CONFIG.rate_limit.user_cooldown_seconds
    _user_cooldowns[key] = now_ts + cooldown
    return previous


def _restore_user_rate(gid: int, uid: int, previous: Optional[float]) -> None:
    key = (gid, uid)
    if previous is None:
        _user_cooldowns.pop(key, None)
    else:
        _user_cooldowns[key] = previous


def _check_group_rate(gid: int, now_ts: float) -> Tuple[bool, float]:
    window = _group_windows[gid]
    period = CONFIG.rate_limit.group_period_seconds
    while window and now_ts - window[0] > period:
        window.popleft()
    if len(window) >= CONFIG.rate_limit.group_requests:
        wait = period - (now_ts - window[0])
        return False, max(0.0, wait)
    return True, 0.0


def _mark_group_rate(gid: int, now_ts: float) -> float:
    window = _group_windows[gid]
    window.append(now_ts)
    return now_ts


def _restore_group_rate(gid: int, marker: float) -> None:
    window = _group_windows.get(gid)
    if not window:
        return
    if window and math.isclose(window[-1], marker):
        window.pop()


def _preview_text(text: str, max_chars: int = 60) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


async def _ensure_group_settings(group_id: int) -> GroupSettings:
    return await STORAGE.get_group_settings(group_id)


def _format_status(settings: GroupSettings, history_count: int) -> str:
    enabled = "已启用" if settings.enabled else "未启用"
    provider_state = "已配置" if PROVIDER.configured else "未配置"
    persona_preview = _preview_text(settings.persona, 80)
    return (
        "LLM聊天状态：\n"
        f" - 状态：{enabled}\n"
        f" - 模型：{settings.model}\n"
        f" - 温度：{settings.temperature:.2f}\n"
        f" - Max Tokens：{settings.max_tokens}\n"
        f" - 人设：{persona_preview}\n"
        f" - 历史消息：{history_count}\n"
        f" - Provider：{provider_state}"
    )


async def _send_permission_denied(bot, ev: CQEvent) -> None:
    await bot.send(ev, "需要管理员或群主权限才能执行此操作。", at_sender=True)


async def _handle_enable(bot, ev: CQEvent, enable: bool) -> None:
    if not priv.check_priv(ev, priv.ADMIN):
        await _send_permission_denied(bot, ev)
        return
    gid = ev.group_id
    settings = await STORAGE.set_group_enabled(gid, enable)
    await bot.send(ev, f"LLM聊天已{'开启' if enable else '关闭'}。", at_sender=True)
    sv.logger.info("llm_chat.toggle gid=%s uid=%s enable=%s", gid, ev.user_id, enable)
    if enable and not PROVIDER.configured:
        await bot.send(ev, "警告：未配置 LLM API key，启用后也无法工作。", at_sender=True)


async def _handle_status(bot, ev: CQEvent) -> None:
    gid = ev.group_id
    settings = await _ensure_group_settings(gid)
    history_count = await STORAGE.count_messages(gid)
    await bot.send(ev, _format_status(settings, history_count))


async def _handle_persona(bot, ev: CQEvent, text: str) -> None:
    if not priv.check_priv(ev, priv.ADMIN):
        await _send_permission_denied(bot, ev)
        return
    persona = text.strip()
    if not persona:
        await bot.send(ev, "请提供新的角色设定文本。", at_sender=True)
        return
    if len(persona) > 800:
        await bot.send(ev, "人设太长啦，请控制在 800 字以内。", at_sender=True)
        return
    gid = ev.group_id
    await STORAGE.update_group_settings(gid, persona=persona)
    await bot.send(ev, "人设已更新。", at_sender=True)
    sv.logger.info("llm_chat.persona gid=%s uid=%s length=%s", gid, ev.user_id, len(persona))


async def _handle_reset(bot, ev: CQEvent) -> None:
    if not priv.check_priv(ev, priv.ADMIN):
        await _send_permission_denied(bot, ev)
        return
    gid = ev.group_id
    await STORAGE.clear_history(gid)
    await STORAGE.touch_group(gid)
    await bot.send(ev, "已清空本群的对话上下文。", at_sender=True)
    sv.logger.info("llm_chat.reset gid=%s uid=%s", gid, ev.user_id)


async def _handle_model(bot, ev: CQEvent, model: str) -> None:
    if not priv.check_priv(ev, priv.ADMIN):
        await _send_permission_denied(bot, ev)
        return
    name = model.strip()
    if not name:
        await bot.send(ev, "请提供模型名称。", at_sender=True)
        return
    gid = ev.group_id
    await STORAGE.update_group_settings(gid, model=name)
    await bot.send(ev, f"模型已设置为 {name}。", at_sender=True)
    sv.logger.info("llm_chat.model gid=%s uid=%s model=%s", gid, ev.user_id, name)


async def _handle_temperature(bot, ev: CQEvent, value: str) -> None:
    if not priv.check_priv(ev, priv.ADMIN):
        await _send_permission_denied(bot, ev)
        return
    try:
        temperature = float(value)
    except ValueError:
        await bot.send(ev, "温度需要是数字（0-2）。", at_sender=True)
        return
    temperature = max(0.0, min(2.0, temperature))
    gid = ev.group_id
    await STORAGE.update_group_settings(gid, temperature=temperature)
    await bot.send(ev, f"温度已设置为 {temperature:.2f}。", at_sender=True)
    sv.logger.info("llm_chat.temperature gid=%s uid=%s temp=%s", gid, ev.user_id, temperature)


async def _handle_max_tokens(bot, ev: CQEvent, value: str) -> None:
    if not priv.check_priv(ev, priv.ADMIN):
        await _send_permission_denied(bot, ev)
        return
    try:
        tokens = int(value)
    except ValueError:
        await bot.send(ev, "请输入整数。", at_sender=True)
        return
    tokens = max(16, min(CONFIG.absolute_max_tokens, tokens))
    gid = ev.group_id
    await STORAGE.update_group_settings(gid, max_tokens=tokens)
    await bot.send(ev, f"最大 Tokens 已设置为 {tokens}。", at_sender=True)
    sv.logger.info("llm_chat.max_tokens gid=%s uid=%s max_tokens=%s", gid, ev.user_id, tokens)


async def _route_llm_command(bot, ev: CQEvent, action: str, payload: str) -> None:
    if action == "enable":
        await _handle_enable(bot, ev, True)
    elif action == "disable":
        await _handle_enable(bot, ev, False)
    elif action == "status":
        await _handle_status(bot, ev)
    elif action == "persona":
        await _handle_persona(bot, ev, payload)
    elif action == "reset":
        await _handle_reset(bot, ev)
    elif action == "model":
        await _handle_model(bot, ev, payload)
    elif action == "temperature":
        await _handle_temperature(bot, ev, payload)
    elif action == "max_tokens":
        await _handle_max_tokens(bot, ev, payload)
    else:
        await bot.send(ev, HELP_TEXT)


@sv.on_prefix(COMMAND_ALIASES)
async def handle_llm_command(bot, ev: CQEvent) -> None:
    text = ev.message.extract_plain_text().strip()
    if not text:
        await bot.send(ev, HELP_TEXT)
        return
    parts = text.split(maxsplit=1)
    key_raw = parts[0].strip()
    key = key_raw.lower()
    action = COMMAND_KEYWORDS.get(key) or COMMAND_KEYWORDS.get(key_raw)
    payload = parts[1].strip() if len(parts) > 1 else ""
    if not action:
        await bot.send(ev, "未知子命令，请使用 /llm status 查看帮助。", at_sender=True)
        return
    await _route_llm_command(bot, ev, action, payload)


async def _build_prompt(
    settings: GroupSettings,
    history: Sequence[MessageRecord],
    user_message: str,
    *,
    include_history: bool,
) -> PromptAssemblyResult:
    max_tokens = max(16, min(settings.max_tokens or CONFIG.default_max_tokens, CONFIG.absolute_max_tokens))
    context_budget = max(CONFIG.min_context_tokens, max_tokens - CONFIG.response_token_reserve)
    context_budget = min(context_budget, CONFIG.max_history_tokens)
    return assemble_prompt(
        settings.persona or CONFIG.default_persona,
        history,
        user_message,
        settings.model or CONFIG.default_model,
        context_budget,
        TOKEN_COUNTER,
        include_history=include_history,
    )


async def _process_chat(
    bot,
    ev: CQEvent,
    message_text: str,
    *,
    include_history: bool,
    store_history: bool,
    trigger: str,
) -> None:
    gid = ev.group_id
    uid = ev.user_id
    settings = await _ensure_group_settings(gid)
    if not settings.enabled:
        if trigger == "ask":
            await bot.send(ev, "本群尚未启用 LLM 聊天，请管理员使用 /llm on。", at_sender=True)
        return
    if not PROVIDER.configured:
        await bot.send(ev, "LLM 服务未配置 API key，请联系管理员。", at_sender=True)
        return
    content = message_text.strip()
    if not content:
        await bot.send(ev, "空白消息无法回答哦。", at_sender=True)
        return
    if len(content) > CONFIG.max_input_chars:
        await bot.send(ev, f"消息太长啦，请控制在 {CONFIG.max_input_chars} 字以内。", at_sender=True)
        return

    now_ts = time.time()
    ok, wait = _check_user_rate(gid, uid, now_ts)
    if not ok:
        await bot.send(ev, f"冷却中，请 {wait:.1f} 秒后再试~", at_sender=True)
        return
    ok, group_wait = _check_group_rate(gid, now_ts)
    if not ok:
        await bot.send(ev, f"本群请求频率过高，请 {group_wait:.1f} 秒后再试。", at_sender=True)
        return

    prev_user = _mark_user_rate(gid, uid, now_ts)
    group_marker = _mark_group_rate(gid, now_ts)

    model = settings.model or CONFIG.default_model
    temperature = settings.temperature if settings.temperature is not None else CONFIG.default_temperature
    max_tokens = max(16, min(settings.max_tokens or CONFIG.default_max_tokens, CONFIG.absolute_max_tokens))

    try:
        history = await STORAGE.get_recent_messages(gid, CONFIG.history_message_limit) if include_history else []
        prompt = await _build_prompt(settings, history, content, include_history=include_history)
        reply_text, usage = await PROVIDER.chat(
            prompt.messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except PromptOverflowError as exc:
        _restore_user_rate(gid, uid, prev_user)
        _restore_group_rate(gid, group_marker)
        if exc.reason == USER_INPUT_OVERFLOW:
            await bot.send(ev, "这段话超出了可用上下文，请尝试简短一些。", at_sender=True)
        else:
            await bot.send(ev, "上下文过长，请尝试 /llm reset 后重试。", at_sender=True)
        return
    except ProviderError as exc:
        _restore_user_rate(gid, uid, prev_user)
        _restore_group_rate(gid, group_marker)
        await bot.send(ev, f"LLM 服务暂时不可用：{exc}", at_sender=True)
        sv.logger.warning(
            "llm_chat.provider_failed gid=%s uid=%s reason=%s",
            gid,
            uid,
            exc,
        )
        return
    except Exception:  # pragma: no cover - safety net
        _restore_user_rate(gid, uid, prev_user)
        _restore_group_rate(gid, group_marker)
        sv.logger.exception("llm_chat.unexpected gid=%s uid=%s", gid, uid)
        await bot.send(ev, "调用 LLM 时出现未知错误，请稍后再试。", at_sender=True)
        return

    if not reply_text:
        await bot.send(ev, "对方似乎没有回答，请稍后再试。", at_sender=True)
        return

    assistant_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    if assistant_tokens is None:
        assistant_tokens = TOKEN_COUNTER.count_message("assistant", reply_text, model)
    assistant_tokens = int(assistant_tokens)

    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else prompt.total_prompt_tokens
    if not isinstance(prompt_tokens, int):
        prompt_tokens = int(prompt_tokens)

    if store_history:
        now_iso = _now_ts()
        user_record = MessageRecord(
            role="user",
            content=content,
            token_count=prompt.user_tokens,
            created_at=now_iso,
        )
        assistant_record = MessageRecord(
            role="assistant",
            content=reply_text,
            token_count=assistant_tokens,
            created_at=_now_ts(),
        )
        await STORAGE.append_messages(gid, [user_record, assistant_record])
        await STORAGE.prune_messages(gid, CONFIG.stored_message_limit)
        await STORAGE.touch_group(gid)

    sv.logger.info(
        "llm_chat.reply gid=%s uid=%s reason=%s model=%s prompt_tokens=%s completion_tokens=%s dropped_history=%s",
        gid,
        uid,
        trigger,
        model,
        prompt_tokens,
        assistant_tokens,
        prompt.dropped_history,
    )
    await bot.send(ev, reply_text)


if CONFIG.ask_prefixes:
    @sv.on_prefix(tuple(CONFIG.ask_prefixes))
    async def handle_llm_ask(bot, ev: CQEvent) -> None:
        text = ev.message.extract_plain_text().strip()
        if not text:
            await bot.send(ev, "请在指令后附上要提问的内容。", at_sender=True)
            return
        await _process_chat(bot, ev, text, include_history=False, store_history=False, trigger="ask")


@sv.on_message("group")
async def handle_llm_chat(bot, ev: CQEvent) -> None:
    settings = await _ensure_group_settings(ev.group_id)
    if not settings.enabled:
        return
    text = ev.message.extract_plain_text().strip()
    trigger_reason: Optional[str] = None
    content = text

    if CONFIG.allow_mention_trigger and ev.get("to_me"):
        trigger_reason = "mention"
    else:
        for prefix in CONFIG.trigger_prefixes:
            if content.startswith(prefix):
                trigger_reason = "prefix"
                content = content[len(prefix):].lstrip()
                break

    if not trigger_reason:
        return
    await _process_chat(
        bot,
        ev,
        content,
        include_history=True,
        store_history=True,
        trigger=trigger_reason,
    )
