"""OpenRouter chat request over plain stdlib HTTPS. No redirects, no proxies, no retries, no logging."""
from __future__ import annotations

import http.client
import json
import re
import socket
import ssl
import threading
import time
from dataclasses import dataclass

HOST, PATH = "openrouter.ai", "/api/v1/chat/completions"
MAX_REQUEST, MAX_RESPONSE = 400_000, 2_000_000
TIMEOUT, DEADLINE = 60, 240                          # seconds: per socket operation, whole request
_MODEL = re.compile(r"[A-Za-z0-9~][A-Za-z0-9._~:/@-]{0,199}")
_KEY = re.compile(r"[\x21-\x7e]{8,512}")
_KEY_LIKE = re.compile(r"sk-[A-Za-z0-9_-]{16,}")


class AIError(Exception):
    """Message is safe and useful to show."""


class Cancelled(AIError):
    pass


class CancelToken:
    def __init__(self):
        self._event, self._lock, self._sock = threading.Event(), threading.Lock(), None

    @property
    def cancelled(self):
        return self._event.is_set()

    def attach(self, sock):
        with self._lock:
            self._sock = sock
        self.check()

    def check(self):
        if self.cancelled:
            raise Cancelled("Request cancelled")

    def cancel(self):
        self._event.set()
        with self._lock:
            if self._sock is not None:
                try:
                    socket.socket.shutdown(self._sock, socket.SHUT_RDWR)      # wakes a blocked read
                except OSError:
                    pass


@dataclass(frozen=True)
class PreparedRequest:
    """`body` is final: what the review window shows is what is sent."""
    body: bytes

    def headers(self, authorization: str) -> dict:
        return {"Host": HOST, "Authorization": authorization, "Content-Type": "application/json", "Accept": "application/json",
                "Accept-Encoding": "identity", "User-Agent": "openrouter-client/1", "Content-Length": str(len(self.body)), "Connection": "close"}

    def preview(self) -> str:
        head = "\n".join(f"{k}: {v}" for k, v in self.headers("Bearer (your key, hidden)").items())
        return f"POST https://{HOST}{PATH}\n{head}\n\n{self.body.decode()}"


@dataclass(frozen=True)
class Completion:
    content: str
    model: str
    tokens: int | None


def check_key(key: str) -> str:
    key = key.strip()
    if not _KEY.fullmatch(key):
        raise AIError("Enter a valid OpenRouter API key")
    return key


def prepare(model: str, messages: list[dict], *, schema: dict | None, private: bool, max_tokens: int = 8000,
            key: str = "") -> PreparedRequest:
    model = model.strip()
    if not _MODEL.fullmatch(model):
        raise AIError("Enter a model ID such as vendor/model-name")
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": False}
    provider = {}
    if schema is not None:
        payload["response_format"] = {"type": "json_schema",
                                      "json_schema": {"name": "constraint_reply", "strict": True, "schema": schema}}
        provider["require_parameters"] = True
    if private:
        provider["data_collection"] = "deny"
    if provider:
        payload["provider"] = provider
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
        body = text.encode()
    except ValueError:
        raise AIError("The message contains characters that cannot be sent") from None
    if (key.strip() and key.strip() in text) or _KEY_LIKE.search(text):
        raise AIError("The message or instructions contain an API key. Remove it before sending.")
    if len(body) > MAX_REQUEST:
        raise AIError("This chat is too long. Start a new chat.")
    return PreparedRequest(body)


def _connect():
    context = ssl.create_default_context()
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    return http.client.HTTPSConnection(HOST, 443, timeout=TIMEOUT, context=context)


_STATUS = {400: "OpenRouter rejected the request. The model may not support it.", 401: "The API key was not accepted.",
           402: "The OpenRouter account has too little credit.", 403: "Access was refused, by moderation or key permissions.",
           404: "No provider offers this model with the chosen settings. Check the model ID, or turn off strict JSON or the "
                "privacy filter.",
           408: "The request timed out.", 413: "This chat is too long. Start a new chat.",
           429: "Too many requests. Wait a moment and try again.", 502: "The model provider failed. Try again later.",
           503: "No provider is available for this model right now."}


def _error(status, error, key):
    text = _STATUS.get(status, f"OpenRouter returned an error ({status}).")
    detail = error.get("message") if isinstance(error, dict) else None
    if isinstance(detail, str) and detail.strip():
        detail = _KEY_LIKE.sub("[key hidden]", detail.replace(key, "[key hidden]"))
        text += "\nDetails: " + "".join(ch if ch.isprintable() else " " for ch in detail)[:400]
    return AIError(text)


def parse_completion(status: int, raw: bytes, key: str) -> Completion:
    if 300 <= status < 400:
        raise AIError("The server tried to redirect the request. It was stopped.")
    try:
        d = json.loads(raw)
    except (ValueError, RecursionError):
        d = None
    if status != 200:
        raise _error(status, d.get("error") if isinstance(d, dict) else None, key)
    if not isinstance(d, dict):
        raise AIError("OpenRouter sent an unreadable response")
    if d.get("error"):                              # providers can fail after a 200 status was sent
        code = d["error"].get("code") if isinstance(d["error"], dict) else None
        raise _error(code if isinstance(code, int) else 502, d["error"], key)
    try:
        choice = d["choices"][0]
        message, reason = choice["message"], choice.get("finish_reason")
        content, refusal, failed = message.get("content"), message.get("refusal"), choice.get("error")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise AIError("OpenRouter sent an unreadable response") from None
    if failed:
        raise _error(502, failed, key)
    if refusal or reason == "content_filter":
        raise AIError("The model declined this request.")
    if reason == "length":
        raise AIError("The reply was cut off. Try again or choose another model.")
    if not isinstance(content, str) or not content.strip():
        raise AIError("The model sent an empty reply.")
    usage = d.get("usage")
    tokens = usage.get("total_tokens") if isinstance(usage, dict) else None
    return Completion(content, str(d.get("model", ""))[:200], tokens if isinstance(tokens, int) else None)


def send(request: PreparedRequest, key: str, cancel: CancelToken, connect=_connect) -> Completion:
    """Blocking; run it in a worker thread. Raises only AIError."""
    key = check_key(key)                             # also prevents header injection
    deadline, conn = time.monotonic() + DEADLINE, None
    try:
        cancel.check()
        conn = connect()
        conn.connect()
        cancel.attach(conn.sock)
        conn.request("POST", PATH, body=request.body, headers=request.headers(f"Bearer {key}"))
        response = conn.getresponse()
        raw = bytearray()
        while chunk := response.read1(65536):
            raw += chunk
            cancel.check()
            if len(raw) > MAX_RESPONSE:
                raise AIError("The response is too large")
            if time.monotonic() > deadline:
                raise AIError("The request timed out.")
        cancel.check()
        return parse_completion(response.status, bytes(raw), key)
    except AIError:
        raise
    except Exception as e:
        cancel.check()
        if isinstance(e, ssl.SSLCertVerificationError):
            text = "The secure connection could not be verified."
        elif isinstance(e, TimeoutError):
            text = "The request timed out."
        elif isinstance(e, socket.gaierror):
            text = "OpenRouter could not be found. Check the internet connection."
        else:
            text = f"The connection failed ({type(e).__name__})."
        raise AIError(text) from None               # details could contain request headers
    finally:
        if conn is not None:
            conn.close()
