"""Request helpers shared by the server scenarios (standard library only, no HTTP client dep)."""

import json
import os
import urllib.error
import urllib.request

BASE_URL = os.environ.get("INFERNIX_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
MODEL = os.environ.get("INFERNIX_SERVER_MODEL", "Qwen4ExpForCausalLM")


def request(method, path, body=None, timeout=300):
    """One request; returns (status, parsed JSON on success, raw text otherwise)."""
    data = None if body is None else json.dumps(body).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(BASE_URL + path, data, headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def live(path, body, timeout=300):
    """POST a JSON body; the status must be 200 and the payload is returned."""
    status, payload = request("POST", path, body, timeout)
    assert status == 200, f"{path} returned {status}: {payload}"
    return payload


def chat_body(messages, **options):
    """The greedy, fixed-seed chat request the scenarios build on."""
    body = {"model": MODEL, "messages": messages, "temperature": 0.0, "seed": 42, "max_tokens": 64}
    body.update(options)
    return body
