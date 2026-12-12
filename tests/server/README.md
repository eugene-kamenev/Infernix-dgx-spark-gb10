# Server scenarios

The integration suite of the HTTP routes, laid out as llama.cpp's `tools/server/tests`: pytest
driven through `tests.sh`, against a server that is already listening. It needs the Python
standard library and `pytest`; nothing else.

```bash
# Start the server under test (its preset), then:
INFERNIX_SERVER_URL=http://127.0.0.1:8080 ./tests/server/tests.sh -v

# A single scenario or a file:
./tests/server/tests.sh tests/server/test_serve.py -k streaming -x
```

Environment:

| variable | meaning |
|---|---|
| `INFERNIX_SERVER_URL` | the listening server, default `http://127.0.0.1:8080` |
| `INFERNIX_SERVER_MODEL` | the served model id, default `Qwen4ExpForCausalLM` |
| `PYTHON` | the interpreter, default `python3` (this host uses Python 3.11) |

The launcher is registered in CTest as `infernix_server_scenarios` (label `behavior`); it exits 77
when `INFERNIX_SERVER_URL` is unset or nothing listens, so `ctest -L behavior` skips it on a machine
without a running server. Every request is greedy (`temperature 0`) with a fixed seed, so the
assertions read the response shape, the finish reason, the streamed frames and the error contracts,
not one particular text; exact-token behavior belongs in `tests/models/qwen3_5`.
