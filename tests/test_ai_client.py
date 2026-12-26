import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from interacti.ai import client

KEY = "sk-or-v1-0123456789abcdef0123456789"


class Server:
    """Loopback stand-in for OpenRouter."""

    def __init__(self):
        self.status, self.reply, self.headers, self.delay, self.seen = 200, b"{}", {}, 0, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.seen.append((self.path, dict(self.headers), self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(outer.status)
                for k, v in outer.headers.items():
                    self.send_header(k, v)
                self.end_headers()
                time.sleep(outer.delay)
                self.wfile.write(outer.reply)

            def log_message(self, *a):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True).start()

    def connect(self):
        return http.client.HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)

    def answer(self, content="{}", **choice):
        self.reply = json.dumps({"model": "m/x", "usage": {"total_tokens": 7}, "choices": [
            {"finish_reason": "stop", "message": {"role": "assistant", "content": content}, **choice}]}).encode()


@pytest.fixture
def server():
    s = Server()
    s.answer()
    yield s
    s.http.shutdown()
    s.http.server_close()


def request(text="γεια", **kw):
    return client.prepare("vendor/model", [{"role": "user", "content": text}],
                          **{"schema": {"type": "object"}, "private": True, "key": KEY, **kw})


def send(server, token=None):
    return client.send(request(), KEY, token or client.CancelToken(), connect=server.connect)


def test_sends_exactly_the_reviewed_bytes(server):
    server.answer("hello")
    r = request()
    out = client.send(r, KEY, client.CancelToken(), connect=server.connect)
    assert (out.content, out.model, out.tokens) == ("hello", "m/x", 7)
    [(path, headers, body)] = server.seen
    assert path == "/api/v1/chat/completions" and headers["Authorization"] == f"Bearer {KEY}"
    assert body == r.body and body.decode() == r.preview().split("\n\n", 1)[1]
    assert KEY not in r.preview() and KEY.encode() not in body
    shown = r.preview().split("\n\n", 1)[0]
    assert all(k in shown for k in headers)
    d = json.loads(body)
    assert d["provider"] == {"require_parameters": True, "data_collection": "deny"}
    assert d["response_format"]["json_schema"]["strict"] is True and "tools" not in d


def test_optional_parameters_can_be_off():
    d = json.loads(request(schema=None, private=False).body)
    assert "provider" not in d and "response_format" not in d


def test_redirect_is_not_followed(server):
    server.status, server.headers = 302, {"Location": f"http://127.0.0.1:{server.http.server_port}/steal"}
    with pytest.raises(client.AIError, match="redirect"):
        send(server)
    assert len(server.seen) == 1


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 429, 500, 503])
def test_error_messages_hide_keys(server, status):
    server.status = status
    server.reply = json.dumps({"error": {"code": status, "message": f"bad {KEY} and sk-or-v1-{'a' * 30}"}}).encode()
    with pytest.raises(client.AIError) as e:
        send(server)
    assert "sk-or" not in str(e.value) and "[key hidden]" in str(e.value)


@pytest.mark.parametrize("raw", [b"", b"<html>", b"[]", b"{}", b'{"choices":[]}', b'{"choices":[null]}',
                                 b'{"error":{"code":502,"message":"x"}}', b'{"error":"x"}', b"[" * 100_000, b"\xff"])
def test_unusable_success_bodies(server, raw):
    server.reply = raw
    with pytest.raises(client.AIError):
        send(server)


@pytest.mark.parametrize("choice", [{"finish_reason": "length"}, {"finish_reason": "content_filter"},
                                    {"message": {"content": None, "refusal": "no"}}, {"message": {"content": ""}},
                                    {"error": {"message": "x"}}])
def test_incomplete_choices(server, choice):
    server.answer("x", **choice)
    with pytest.raises(client.AIError):
        send(server)


def test_response_size_limit(server, monkeypatch):
    monkeypatch.setattr(client, "MAX_RESPONSE", 1000)
    server.reply = b" " * 5000
    with pytest.raises(client.AIError, match="large"):
        send(server)


def test_cancel_interrupts_a_waiting_request(server):
    server.delay = 4
    token = client.CancelToken()
    threading.Timer(0.3, token.cancel).start()
    start = time.monotonic()
    with pytest.raises(client.Cancelled):
        send(server, token)
    assert time.monotonic() - start < 2


def test_cancel_before_start_sends_nothing(server):
    token = client.CancelToken()
    token.cancel()
    with pytest.raises(client.Cancelled):
        send(server, token)
    assert not server.seen


def test_connection_failure_is_readable():
    def refuse():
        return http.client.HTTPConnection("127.0.0.1", 1, timeout=1)
    with pytest.raises(client.AIError, match="connection failed"):
        client.send(request(), KEY, client.CancelToken(), connect=refuse)


@pytest.mark.parametrize("key", ["", "short", "abcdefgh\r\nX-Evil: 1", "with space here", "κλειδίκλειδί"])
def test_bad_keys(key):
    with pytest.raises(client.AIError) as e:
        client.send(request(), key, client.CancelToken(), connect=None)
    assert not key or key not in str(e.value)


@pytest.mark.parametrize("text", [f"my key {KEY}", "sk-or-v1-" + "b" * 32])
def test_key_in_text_is_refused(text):
    with pytest.raises(client.AIError, match="API key"):
        request(text)


def test_bad_requests():
    for model in ("", "a b", "x\ny", "é"):
        with pytest.raises(client.AIError):
            client.prepare(model, [], schema=None, private=False)
    with pytest.raises(client.AIError, match="too long"):
        request("x" * 500_000)
    with pytest.raises(client.AIError, match="characters"):
        request("\ud800")


def test_real_connection_verifies_tls():
    c = client._connect()                       # creates the object only, does not connect
    assert (c.host, c.port, c.sock) == ("openrouter.ai", 443, None)
    assert c._context.check_hostname and c._context.verify_mode.name == "CERT_REQUIRED"
