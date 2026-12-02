"""JSON-lines RPC worker. Environment stdout is redirected away from the protocol."""

import contextlib
import json
import sys
import traceback

from OmniaRL.env import NativeSession
from OmniaRL.runtime import json_compatible


def main():
    session = None
    task_context = "task not initialized"
    for line in sys.stdin:
        operation = None
        try:
            request = json.loads(line)
            operation = request.pop("op")
            with contextlib.redirect_stdout(sys.stderr):
                if operation == "reset":
                    if session is not None:
                        raise RuntimeError("Each worker accepts exactly one episode")
                    task = request.get("task", {})
                    task_context = ", ".join(f"{key}={task.get(key)!r}"
                                             for key in ("global_id", "env_id", "task_id"))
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
            response = {"ok": False, "error": f"{task_context}; operation={operation}: "
                        f"{type(exc).__name__}: {exc}"}
        try:
            # The environment may create dates, sets or other Python values only after a tool call.
            # Convert a copy for transport; the environment retains its original types.
            with contextlib.redirect_stdout(sys.stderr):
                output = json.dumps(json_compatible(response), ensure_ascii=False)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            output = json.dumps({"ok": False, "error": f"{task_context}; operation={operation}: "
                                 f"Response serialization failed: {type(exc).__name__}: {exc}"})
        print(output, flush=True)
        if operation == "close":
            break


if __name__ == "__main__":
    main()
