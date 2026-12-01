#!/usr/bin/env python3
"""
notifier.py — Production Caregiver Alerting Engine (Telegram Bot + Offline Fallback)
====================================================================================

Non-blocking asynchronous notification framework designed for 24/7 elderly home
monitoring:
  - **TelegramNotifier** (Primary): Sends rich emergency alerts via Telegram
    Bot API (``sendMessage`` + optional ``sendPhoto`` waveform snapshot) with
    interactive inline buttons (``✅ Acknowledge`` / ``❌ False Alarm``).
    Optional background ``getUpdates`` polling thread routes button taps back
    into ``FallStateMachine.acknowledge_or_cancel()``.
  - **LocalBuzzerNotifier** (Offline Fallback): Cross-platform audible alarm
    (``winsound.Beep`` on Windows, terminal bell/log fallback on Linux/macOS).
  - **LineMessagingNotifier** & **WebhookNotifier**: Modular adapters for
    future expansion (LINE OA Messaging API / MQTT bridge / Home Assistant).

Security note:
  Credentials are loaded from environment variables (``TELEGRAM_BOT_TOKEN``,
  ``TELEGRAM_CHAT_ID``) or ``config.yaml`` (never hardcoded in source).
"""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import requests

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    winsound = None  # type: ignore[assignment]
    HAS_WINSOUND = False

logger = logging.getLogger("NOTIFIER")


@dataclass
class AlertPayload:
    level: str                 # "CONFIRMED" | "ESCALATED" | "TEST" | "INFO"
    title: str
    message: str
    p_fall: float = 0.0
    snr: float = 0.0
    energy_db2: float = 0.0
    wall_time: str = ""
    image_path: Optional[Path] = None
    include_buttons: bool = True


class BaseNotifier:
    """Interface for pluggable caregiver notification backends."""

    name: str = "base"

    def send(self, payload: AlertPayload) -> bool:
        raise NotImplementedError


class LocalBuzzerNotifier(BaseNotifier):
    """Always-available offline audible buzzer fallback."""

    name = "local_buzzer"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def send(self, payload: AlertPayload) -> bool:
        if not self.enabled:
            return True
        if payload.level not in ("CONFIRMED", "ESCALATED", "TEST"):
            return True
        try:
            if HAS_WINSOUND and winsound is not None:
                if payload.level == "ESCALATED":
                    for _ in range(3):
                        winsound.Beep(2200, 350)
                        time.sleep(0.1)
                else:
                    winsound.Beep(1800, 600)
            else:
                print("\a", end="", flush=True)
            return True
        except Exception as exc:
            logger.debug("Local buzzer error: %s", exc)
            return False


class TelegramNotifier(BaseNotifier):
    """Primary mobile notifier using Telegram Bot API + optional inline callback poller."""

    name = "telegram"

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        timeout: float = 8.0,
        api_base: str = "https://api.telegram.org",
        on_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.bot_token = (bot_token or os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
        self.chat_id = str(chat_id or os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
        self.timeout = float(timeout)
        self.api_base = api_base.rstrip("/")
        self.on_callback = on_callback
        self._poll_thread: Optional[threading.Thread] = None
        self._poll_running = False
        self._last_update_id = 0

    @property
    def configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def _url(self, method: str) -> str:
        return f"{self.api_base}/bot{self.bot_token}/{method}"

    def _format_text(self, payload: AlertPayload) -> str:
        icon = {
            "CONFIRMED": "🚨",
            "ESCALATED": "🆘",
            "TEST": "✅",
            "INFO": "ℹ️",
        }.get(payload.level, "🔔")
        lines = [
            f"{icon} *{payload.title}*",
            payload.message,
        ]
        if payload.wall_time:
            lines.append(f"🕒 Time: `{payload.wall_time}`")
        if payload.level in ("CONFIRMED", "ESCALATED"):
            lines.append(
                f"📊 AI Confidence: `{payload.p_fall * 100:.1f}%` | "
                f"SNR: `{payload.snr:.1f}x` | Energy: `{payload.energy_db2:.2f} dB²`"
            )
        return "\n".join(lines)

    def send(self, payload: AlertPayload) -> bool:
        if not self.configured:
            logger.debug("TelegramNotifier skipped (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set)")
            return False

        text = self._format_text(payload)
        reply_markup = None
        if payload.include_buttons and payload.level in ("CONFIRMED", "ESCALATED"):
            reply_markup = {
                "inline_keyboard": [
                    [
                        {"text": "✅ Acknowledge (รับทราบแล้ว)", "callback_data": "ack_fall"},
                        {"text": "❌ False Alarm (เตือนผิดพลาด)", "callback_data": "false_alarm"},
                    ]
                ]
            }

        try:
            if payload.image_path is not None and Path(payload.image_path).exists():
                with open(payload.image_path, "rb") as img_f:
                    data: dict[str, Any] = {
                        "chat_id": self.chat_id,
                        "caption": text,
                        "parse_mode": "Markdown",
                    }
                    if reply_markup is not None:
                        data["reply_markup"] = json.dumps(reply_markup)
                    resp = requests.post(
                        self._url("sendPhoto"),
                        data=data,
                        files={"photo": img_f},
                        timeout=self.timeout,
                    )
            else:
                body: dict[str, Any] = {
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "Markdown",
                }
                if reply_markup is not None:
                    body["reply_markup"] = reply_markup
                resp = requests.post(
                    self._url("sendMessage"),
                    json=body,
                    timeout=self.timeout,
                )

            if resp.status_code == 200 and resp.json().get("ok"):
                logger.info("Telegram alert delivered (%s)", payload.level)
                return True
            logger.warning("Telegram API rejected alert: HTTP %d — %s", resp.status_code, resp.text[:200])
            return False
        except Exception as exc:
            logger.warning("Telegram delivery failed (offline?): %s", exc)
            return False

    def start_callback_polling(self) -> None:
        """Start background long-polling thread for Acknowledge / False-Alarm buttons."""
        if not self.configured or self.on_callback is None or self._poll_running:
            return
        self._poll_running = True
        self._poll_thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="TelegramCallbackPoller"
        )
        self._poll_thread.start()
        logger.info("Telegram inline button callback poller started")

    def stop_callback_polling(self) -> None:
        self._poll_running = False

    def _poll_loop(self) -> None:
        while self._poll_running:
            try:
                resp = requests.get(
                    self._url("getUpdates"),
                    params={"offset": self._last_update_id + 1, "timeout": 15},
                    timeout=20,
                )
                if resp.status_code != 200:
                    time.sleep(3.0)
                    continue
                for upd in resp.json().get("result", []):
                    self._last_update_id = max(self._last_update_id, int(upd.get("update_id", 0)))
                    cb = upd.get("callback_query")
                    if not cb:
                        continue
                    action = cb.get("data", "")
                    cb_id = cb.get("id")
                    if cb_id:
                        try:
                            requests.post(
                                self._url("answerCallbackQuery"),
                                json={"callback_query_id": cb_id, "text": f"Received: {action}"},
                                timeout=5,
                            )
                        except Exception:
                            pass
                    if action in ("ack_fall", "false_alarm") and self.on_callback is not None:
                        self.on_callback(action)
            except Exception:
                time.sleep(3.0)


class LineMessagingNotifier(BaseNotifier):
    """Extensible adapter for LINE Official Account Messaging API (push message)."""

    name = "line_messaging"

    def __init__(
        self,
        channel_access_token: Optional[str] = None,
        target_user_id: Optional[str] = None,
        timeout: float = 8.0,
    ) -> None:
        self.token = (channel_access_token or os.environ.get("LINE_CHANNEL_ACCESS_TOKEN", "")).strip()
        self.user_id = (target_user_id or os.environ.get("LINE_TARGET_USER_ID", "")).strip()
        self.timeout = float(timeout)

    @property
    def configured(self) -> bool:
        return bool(self.token and self.user_id)

    def send(self, payload: AlertPayload) -> bool:
        if not self.configured:
            return False
        text = (
            f"[{payload.level}] {payload.title}\n"
            f"{payload.message}\n"
            f"Time: {payload.wall_time} | Conf: {payload.p_fall * 100:.1f}% | SNR: {payload.snr:.1f}x"
        )
        try:
            resp = requests.post(
                "https://api.line.me/v2/bot/message/push",
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
                json={
                    "to": self.user_id,
                    "messages": [{"type": "text", "text": text}],
                },
                timeout=self.timeout,
            )
            return resp.status_code == 200
        except Exception as exc:
            logger.warning("LINE Messaging API failed: %s", exc)
            return False


class WebhookNotifier(BaseNotifier):
    """Generic JSON webhook adapter (Home Assistant / Node-RED / MQTT HTTP bridge)."""

    name = "webhook"

    def __init__(self, url: Optional[str] = None, timeout: float = 6.0) -> None:
        self.url = (url or os.environ.get("CSI_WEBHOOK_URL", "")).strip()
        self.timeout = float(timeout)

    @property
    def configured(self) -> bool:
        return bool(self.url)

    def send(self, payload: AlertPayload) -> bool:
        if not self.configured:
            return False
        try:
            resp = requests.post(
                self.url,
                json={
                    "level": payload.level,
                    "title": payload.title,
                    "message": payload.message,
                    "p_fall": payload.p_fall,
                    "snr": payload.snr,
                    "energy_db2": payload.energy_db2,
                    "wall_time": payload.wall_time,
                },
                timeout=self.timeout,
            )
            return 200 <= resp.status_code < 300
        except Exception as exc:
            logger.warning("Webhook delivery failed: %s", exc)
            return False


class NotificationManager:
    """Async non-blocking dispatcher with retry & offline fallback.

    Guarantees that network latency or internet outage NEVER blocks the
    real-time 100 Hz CSI DSP thread.
    """

    def __init__(
        self,
        backends: Optional[list[BaseNotifier]] = None,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
    ) -> None:
        self.backends: list[BaseNotifier] = backends or []
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)
        self._q: queue.Queue[Optional[AlertPayload]] = queue.Queue(maxsize=64)
        self._running = True
        self.sent_count = 0
        self.failed_count = 0
        self._worker = threading.Thread(
            target=self._run, daemon=True, name="NotificationDispatcher"
        )
        self._worker.start()

    @classmethod
    def from_config(
        cls,
        cfg: dict[str, Any],
        beep_enabled: bool = True,
        on_telegram_callback: Optional[Callable[[str], None]] = None,
    ) -> tuple["NotificationManager", Optional[TelegramNotifier]]:
        notif_cfg = cfg.get("production", {}).get("notifications", {})
        backends: list[BaseNotifier] = [LocalBuzzerNotifier(enabled=beep_enabled)]

        tg_cfg = notif_cfg.get("telegram", {})
        tg: Optional[TelegramNotifier] = None
        if tg_cfg.get("enabled", True):
            tg = TelegramNotifier(
                bot_token=tg_cfg.get("bot_token") or None,
                chat_id=tg_cfg.get("chat_id") or None,
                on_callback=on_telegram_callback,
            )
            backends.append(tg)
            if tg.configured and tg_cfg.get("poll_callbacks", True):
                tg.start_callback_polling()

        line_cfg = notif_cfg.get("line_messaging", {})
        if line_cfg.get("enabled", False):
            backends.append(
                LineMessagingNotifier(
                    channel_access_token=line_cfg.get("channel_access_token") or None,
                    target_user_id=line_cfg.get("target_user_id") or None,
                )
            )

        wh_cfg = notif_cfg.get("webhook", {})
        if wh_cfg.get("enabled", False):
            backends.append(WebhookNotifier(url=wh_cfg.get("url") or None))

        return cls(backends=backends), tg

    def notify(self, payload: AlertPayload) -> None:
        """Enqueue an alert without blocking the caller."""
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            logger.warning("Notification queue full — dropping oldest alert")
            try:
                self._q.get_nowait()
                self._q.put_nowait(payload)
            except queue.Empty:
                pass

    def _run(self) -> None:
        while self._running:
            try:
                payload = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if payload is None:
                break
            for backend in self.backends:
                # Skip unconfigured remote notifiers quietly
                if hasattr(backend, "configured") and not getattr(backend, "configured"):
                    continue
                ok = False
                attempts = 1 if isinstance(backend, LocalBuzzerNotifier) else self.max_retries
                for attempt in range(1, attempts + 1):
                    if backend.send(payload):
                        ok = True
                        break
                    if attempt < attempts:
                        time.sleep(self.retry_backoff_s * attempt)
                if ok:
                    self.sent_count += 1
                else:
                    self.failed_count += 1
            self._q.task_done()

    def stop(self) -> None:
        self._running = False
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=3.0)
