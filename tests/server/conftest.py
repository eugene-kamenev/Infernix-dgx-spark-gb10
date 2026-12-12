"""Shared fixtures for the server scenarios (llama.cpp's `tools/server/tests` layout).

The suite runs against a server that is already listening: start `infernix-serve` from the recipe
under test (its preset) and export `INFERNIX_SERVER_URL` (default `http://127.0.0.1:8080`). A run
without a reachable server skips, so `ctest -L behavior` stays fast and artifact-free.

Requests use the Python standard library only (`urllib`), so the suite needs nothing but pytest.
"""

import pytest

from helpers import MODEL, chat_body, live, request


@pytest.fixture(scope="session")
def server():
    """The running server, or a skip when none listens on `INFERNIX_SERVER_URL`."""
    try:
        status, payload = request("GET", "/v1/models", timeout=5)
    except OSError:
        # The CTest entry carries SKIP_RETURN_CODE 77, so a machine without a running server skips
        # instead of failing; the pytest skip alone would read as a pass.
        pytest.exit(f"no infernix-serve listening; export INFERNIX_SERVER_URL to the running one", returncode=77)
    assert status == 200, payload
    ids = [row.get("id") for row in payload.get("data", [])]
    assert MODEL in ids, f"{MODEL} is not served ({ids})"
    return payload


@pytest.fixture(scope="session")
def chat(server):
    """A helper that posts a chat completion and returns the first choice."""

    def ask(messages, **options):
        return live("/v1/chat/completions", chat_body(messages, **options))["choices"][0]

    return ask
