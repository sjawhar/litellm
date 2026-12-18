"""relay.py PORT UPSTREAM: an HTTP relay on 127.0.0.1:PORT that forwards every request to UPSTREAM and returns its answer
with every `x-litellm-*` response header removed, streaming the body as it arrives. It keeps an Anthropic-compatible
gateway's own cost headers away from the proxy under test, which would otherwise take the gateway's stated cost
(`llm_provider-x-litellm-response-cost`) in place of its own."""

import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx

port, upstream = int(sys.argv[1]), sys.argv[2].rstrip("/")
client = httpx.Client(timeout=httpx.Timeout(300.0))
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host"}


class Relay(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _relay(self):
        body = self.rfile.read(int(self.headers.get("content-length") or 0))
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        with client.stream(self.command, upstream + self.path, headers=headers, content=body) as response:
            self.send_response(response.status_code)
            for key, value in response.headers.items():
                if key.lower() in HOP or key.lower().startswith("x-litellm-"):
                    continue
                self.send_header(key, value)
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            for chunk in response.iter_bytes():
                if chunk:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")

    do_GET = do_POST = _relay

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", port), Relay).serve_forever()
