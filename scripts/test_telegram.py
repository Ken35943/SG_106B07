#!/usr/bin/env python3
"""
test_telegram.py — Quick Setup & Verification Helper for Telegram Fall Alerts
=============================================================================

Usage:
    # 1. Discover your TELEGRAM_CHAT_ID after sending "/start" to your bot:
    python scripts/test_telegram.py --token YOUR_BOT_TOKEN --discover-chat-id

    # 2. Send a test fall alert (with interactive Acknowledge / False Alarm buttons):
    set TELEGRAM_BOT_TOKEN=123456:ABC...
    set TELEGRAM_CHAT_ID=987654321
    python scripts/test_telegram.py --send-test
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from notifier import AlertPayload, TelegramNotifier


def discover_chat_id(token: str) -> None:
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    resp = requests.get(url, timeout=10)
    data = resp.json()
    if not data.get("ok"):
        print(f"Telegram API error: {data}")
        sys.exit(1)
    chats = {}
    for upd in data.get("result", []):
        msg = upd.get("message") or upd.get("channel_post") or {}
        chat = msg.get("chat")
        if chat:
            chats[chat["id"]] = chat.get("username") or chat.get("first_name") or chat.get("title") or "unknown"
    if not chats:
        print("No messages found yet! Open Telegram, send '/start' to your bot, then re-run this command.")
        sys.exit(1)
    print("\nDiscovered Telegram Chat IDs:")
    for cid, name in chats.items():
        print(f"  TELEGRAM_CHAT_ID={cid}  ({name})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup and test Telegram Bot fall notifications")
    parser.add_argument("--token", type=str, default=os.environ.get("TELEGRAM_BOT_TOKEN", ""))
    parser.add_argument("--chat-id", type=str, default=os.environ.get("TELEGRAM_CHAT_ID", ""))
    parser.add_argument("--discover-chat-id", action="store_true", help="Find chat_id from recent bot messages")
    parser.add_argument("--send-test", action="store_true", help="Send a test alert message")
    args = parser.parse_args()

    if not args.token:
        print("Error: Provide --token or set TELEGRAM_BOT_TOKEN environment variable.")
        sys.exit(1)

    if args.discover_chat_id:
        discover_chat_id(args.token)
        return

    if not args.chat_id:
        print("Error: Provide --chat-id or run with --discover-chat-id first.")
        sys.exit(1)

    tg = TelegramNotifier(bot_token=args.token, chat_id=args.chat_id)
    ok = tg.send(
        AlertPayload(
            level="CONFIRMED",
            title="SG_106B07 Test Fall Alert",
            message="This is a live connectivity test from your ESP32-S3 WiFi CSI Fall Detector.",
            p_fall=0.95,
            snr=42.0,
            energy_db2=6.4,
            wall_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            include_buttons=True,
        )
    )
    print("✅ Telegram alert delivered!" if ok else "❌ Failed to send Telegram alert — check token/chat_id.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
