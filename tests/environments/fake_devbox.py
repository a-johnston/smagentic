"""A stand-in `devbox` executable for DevboxEnvironment tests.

Each call appends its argv to `$FAKE_DEVBOX_DIR/argv.jsonl`, then answers from
`$FAKE_DEVBOX_DIR/responses.json` (a map from a key to `{"stdout", "stderr", "exit"}`), falling
back to the recorded fixture for the subcommand. The key is the subcommand, or for `exec` the
words after `--` joined by spaces (e.g. `"exec git status --porcelain"`).
"""

import json
import os
import sys
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"


def main() -> int:
    state = Path(os.environ["FAKE_DEVBOX_DIR"])
    argv = sys.argv[1:]
    with (state / "argv.jsonl").open("a") as log:
        log.write(json.dumps(argv) + "\n")

    sub = argv[0]
    key = sub
    if sub == "exec" and "--" in argv:
        key = "exec " + " ".join(argv[argv.index("--") + 1 :])

    responses_file = state / "responses.json"
    responses = json.loads(responses_file.read_text()) if responses_file.exists() else {}
    if key in responses:
        response = responses[key]
    else:
        fixture = next(FIXTURES.glob(f"{sub}.*"), None)
        response = {"stdout": fixture.read_text() if fixture else ""}

    sys.stdout.write(response.get("stdout", ""))
    sys.stderr.write(response.get("stderr", ""))
    return int(response.get("exit", 0))


if __name__ == "__main__":
    sys.exit(main())
