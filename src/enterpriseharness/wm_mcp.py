"""Line-delimited MCP stdio adapter for a role-scoped workspace."""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .wm_artifact import WorldModelArtifact
from .wm_tools import WorldModelToolkit
from .world_model import MinimalWorldModel


def handle_request(request, tk):
    raw_id = request.get("id") if isinstance(request, dict) else None
    safe_id = raw_id if isinstance(raw_id, (str, int, float)) or raw_id is None else None
    reply = {"jsonrpc": "2.0", "id": safe_id}
    if (
        not isinstance(request, dict)
        or request.get("jsonrpc") != "2.0"
        or not isinstance(request.get("method"), str)
        or ("id" in request and not isinstance(raw_id, (str, int, float, type(None))))
    ):
        return {**reply, "error": {"code": -32600, "message": "Invalid request"}}
    if "id" not in request:
        return None
    method = request["method"]
    params = request.get("params", {})
    if not isinstance(params, dict):
        return {**reply, "error": {"code": -32602, "message": "Expected object params"}}
    if method == "initialize":
        version = params.get("protocolVersion")
        result = {
            "protocolVersion": version
            if version in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
            else "2025-06-18",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "enterpriseharness", "version": "0.3"},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        tools = []
        for schema in tk.tool_schemas():
            fn = schema["function"]
            tools.append(
                {"name": fn["name"], "description": fn["description"], "inputSchema": fn["parameters"]}
            )
        result = {"tools": tools}
    elif method == "tools/call":
        if not isinstance(params.get("name"), str) or not isinstance(params.get("arguments", {}), dict):
            return {**reply, "error": {"code": -32602, "message": "Expected tool name and object arguments"}}
        data = tk.dispatch(params["name"], params.get("arguments", {}))
        result = {
            "content": [{"type": "text", "text": json.dumps(data, default=str)}],
            "isError": "error" in data,
        }
    else:
        return {**reply, "error": {"code": -32601, "message": "Method not found"}}
    return {**reply, "result": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--cutoff", required=True, type=date.fromisoformat)
    parser.add_argument("--role", required=True)
    parser.add_argument("--artifact", type=Path)
    args = parser.parse_args()
    path = args.workspace
    if path.is_dir():
        loader = MinimalWorldModel.from_jsonl_dir
    elif path.is_file() and path.suffix.lower() in {".db", ".sqlite"}:
        loader = MinimalWorldModel.from_sqlite
    else:
        parser.error("Expected JSONL directory or SQLite file")
    wm = loader(path, cutoff_date=args.cutoff.isoformat())
    artifact = WorldModelArtifact.load(args.artifact) if args.artifact else None
    if not args.role.strip() or (
        artifact and (artifact.role != args.role or date.fromisoformat(artifact.cutoff_date) > args.cutoff)
    ):
        parser.error("Invalid role or incompatible artifact scope")
    tk = WorldModelToolkit(wm, role=args.role, artifact=artifact)
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            try:
                reply = handle_request(request, tk)
            except Exception as exc:
                raw_id = request.get("id") if isinstance(request, dict) else None
                safe_id = raw_id if isinstance(raw_id, (str, int, float)) or raw_id is None else None
                reply = {"jsonrpc": "2.0", "id": safe_id, "error": {"code": -32603, "message": str(exc)}}
        if reply is not None:
            print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()
