import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="MRT-Lab AI — research utilities")
    commands = parser.add_subparsers(dest="command", required=True)
    inspector = commands.add_parser("inspect", help="Technical metadata only; no medical inference")
    inspector.add_argument("directory")
    commands.add_parser("probe", help="Synthetic ONNX CPU/DirectML probe")
    hash_cmd = commands.add_parser("hash", help="Compute local file SHA256; does not execute it")
    hash_cmd.add_argument("file")
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            from .inspect import inspect_directory
            result = inspect_directory(args.directory)
        elif args.command == "probe":
            from .probe import probe
            result = probe()
        else:
            h = hashlib.sha256()
            with Path(args.file).open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            result = {"sha256": h.hexdigest()}
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        # Never pass file paths or filenames/person identifiers through error messages.
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
