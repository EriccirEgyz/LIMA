"""JSON-lines RPC worker. Environment stdout is redirected away from the protocol."""

import contextlib
import json
import sys
import traceback

from OmniaRL.env import NativeSession
from OmniaRL.runtime import json_default


def main():
    session = None
    for line in sys.stdin:
        operation = None
        try:
            request = json.loads(line)
            operation = request.pop("op")
            with contextlib.redirect_stdout(sys.stderr):
                if operation == "reset":
                    if session is not None:
                        raise RuntimeError("Each worker accepts exactly one episode")
                    session = NativeSession(**request)
                    result = {"ready": True}
                elif operation == "close":
                    result = {"closed": True}
                elif session is None:
                    raise RuntimeError("reset must precede environment operations")
                elif operation == "step":
                    result = session.step(**request)
                elif operation == "finish":
                    result = session.finish(**request)
                elif operation == "snapshot":
                    result = session.snapshot()
                else:
                    raise ValueError(f"Unknown operation: {operation}")
            response = {"ok": True, "result": result}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        try:
            output = json.dumps(response, ensure_ascii=False, default=json_default)
        except Exception as exc:
            output = json.dumps({"ok": False, "error": f"Snapshot serialization failed: {type(exc).__name__}"})
        print(output, flush=True)
        if operation == "close":
            break


if __name__ == "__main__":
    main()
