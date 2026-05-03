import json
import logging
import os
import queue
import re
import threading
import time
import uuid
from typing import Any, Dict

import httpx
import lark_oapi as lark
from dotenv import load_dotenv


# =====================
# 环境变量
# =====================
load_dotenv()

FEISHU_APP_ID = os.getenv("FEISHU_APP_ID", "")
FEISHU_APP_SECRET = os.getenv("FEISHU_APP_SECRET", "")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://127.0.0.1:8000/chat")

if not FEISHU_APP_ID or not FEISHU_APP_SECRET:
    raise RuntimeError("Missing FEISHU_APP_ID or FEISHU_APP_SECRET in .env")


# =====================
# 日志
# =====================
logging.basicConfig(
    filename="/home/coconut/fastapi-orchestrator/feishu_worker.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

console = logging.StreamHandler()
console.setLevel(logging.INFO)
console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
logging.getLogger().addHandler(console)


# =====================
# 队列 & 去重
# =====================
TASK_QUEUE = queue.Queue()
SEEN_MESSAGE_IDS = set()


# =====================
# 飞书 tenant_access_token 缓存
# =====================
TOKEN_CACHE = {
    "token": "",
    "expire_at": 0,
}


def limit_text(text: str, max_chars: int = 6000) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n……结果过长，已截断。"


def get_tenant_access_token() -> str:
    now = int(time.time())

    if TOKEN_CACHE["token"] and TOKEN_CACHE["expire_at"] > now + 60:
        return TOKEN_CACHE["token"]

    url = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"

    with httpx.Client(timeout=30) as http:
        resp = http.post(
            url,
            json={
                "app_id": FEISHU_APP_ID,
                "app_secret": FEISHU_APP_SECRET,
            },
        )

    data = resp.json()

    if data.get("code") != 0:
        raise RuntimeError(f"Get tenant_access_token failed: {data}")

    token = data["tenant_access_token"]
    expire = int(data.get("expire", 7200))

    TOKEN_CACHE["token"] = token
    TOKEN_CACHE["expire_at"] = now + expire

    return token


def reply_feishu_message(message_id: str, text: str):
    token = get_tenant_access_token()

    url = f"https://open.feishu.cn/open-apis/im/v1/messages/{message_id}/reply"

    payload = {
        "msg_type": "text",
        "content": json.dumps(
            {
                "text": limit_text(text),
            },
            ensure_ascii=False,
        ),
        "uuid": str(uuid.uuid4())[:50],
    }

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json; charset=utf-8",
    }

    with httpx.Client(timeout=30) as http:
        resp = http.post(url, headers=headers, json=payload)

    data = resp.json()

    if data.get("code") != 0:
        raise RuntimeError(f"Feishu reply failed: {data}")

    return data


def call_orchestrator(text: str, timeout: int = 240) -> Dict[str, Any]:
    # 调用本机 FastAPI 时必须禁用系统代理，否则 127.0.0.1 可能会被 http_proxy 劫持导致 503
    with httpx.Client(timeout=timeout + 30, trust_env=False) as http:
        resp = http.post(
            ORCHESTRATOR_URL,
            json={
                "message": text,
                "timeout": timeout,
                "source": "feishu",
            },
        )

    resp.raise_for_status()
    return resp.json()


def lark_obj_to_dict(data: Any) -> Dict[str, Any]:
    try:
        raw = lark.JSON.marshal(data)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="ignore")
        if isinstance(raw, str):
            return json.loads(raw)
        if isinstance(raw, dict):
            return raw
    except Exception:
        logging.exception("Failed to marshal lark event")

    return {}


def extract_text_from_message(message: Dict[str, Any]) -> str:
    message_type = message.get("message_type", "")
    content = message.get("content", "")

    if message_type != "text":
        return f"暂时只支持文本消息。收到的消息类型是：{message_type}"

    try:
        content_obj = json.loads(content)
    except Exception:
        return ""

    text = content_obj.get("text", "").strip()

    # 去掉 @机器人 标签
    text = re.sub(r"<at[^>]*>.*?</at>", "", text).strip()

    return text


def handle_task(message_id: str, text: str):
    try:
        logging.info(f"PROCESS_START MESSAGE_ID={message_id} TEXT={text}")

        result = call_orchestrator(text, timeout=240)

        response = result.get("response") or "任务执行完成，但没有生成有效回复。"

        reply_feishu_message(message_id, response)

        logging.info(f"PROCESS_DONE MESSAGE_ID={message_id}")

    except Exception as e:
        logging.exception(f"PROCESS_FAILED MESSAGE_ID={message_id}: {e}")

        try:
            reply_feishu_message(message_id, f"执行失败：{str(e)}")
        except Exception:
            logging.exception("FAILED_TO_SEND_ERROR_REPLY")


def worker_loop():
    logging.info("Feishu task worker started")

    while True:
        message_id, text = TASK_QUEUE.get()

        try:
            handle_task(message_id, text)
        finally:
            TASK_QUEUE.task_done()


def on_p2_im_message_receive_v1(data: lark.im.v1.P2ImMessageReceiveV1) -> None:
    """
    飞书接收消息 v2.0 事件：im.message.receive_v1

    注意：
    这里必须快速返回，否则飞书会认为回调超时并重推。
    所以只解析消息并放入本地队列，真正调用 Hermes 在后台线程完成。
    """
    event_dict = lark_obj_to_dict(data)

    event = event_dict.get("event", {})
    message = event.get("message", {})
    message_id = message.get("message_id", "")

    if not message_id:
        logging.warning(f"NO_MESSAGE_ID EVENT={event_dict}")
        return None

    if message_id in SEEN_MESSAGE_IDS:
        logging.info(f"DUPLICATE_MESSAGE MESSAGE_ID={message_id}")
        return None

    SEEN_MESSAGE_IDS.add(message_id)

    text = extract_text_from_message(message)

    if not text:
        logging.info(f"EMPTY_TEXT MESSAGE_ID={message_id}")
        return None

    logging.info(f"FEISHU_IN MESSAGE_ID={message_id} TEXT={text}")

    TASK_QUEUE.put((message_id, text))

    return None


def main():
    # 启动后台处理线程
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()

    # 注册飞书长连接事件处理器
    event_handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(on_p2_im_message_receive_v1)
        .build()
    )

    cli = lark.ws.Client(
        FEISHU_APP_ID,
        FEISHU_APP_SECRET,
        event_handler=event_handler,
        log_level=lark.LogLevel.INFO,
    )

    logging.info("Starting Feishu long-connection client...")
    cli.start()


if __name__ == "__main__":
    main()
