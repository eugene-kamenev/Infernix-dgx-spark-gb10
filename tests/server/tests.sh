#!/usr/bin/env bash
# The server scenarios (tests/server, the layout llama.cpp uses in tools/server/tests): pytest
# against a running `infernix-serve`. Start it from the recipe under test, then:
#
#   INFERNIX_SERVER_URL=http://127.0.0.1:8080 ./tests/server/tests.sh
#
# Override the interpreter (the host uses Python 3.11) with PYTHON, and pass pytest arguments
# straight through (`-k`, `-x`, `-v`, a file, a node id).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" -m pytest "$here" "$@"
