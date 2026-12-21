"""Terminal interface: list, recommend, pull, run, serve."""

from __future__ import annotations

import argparse
import sys

import psutil

from . import __version__
from .registry import load_registry, recommend
from .store import installed_models, is_installed, pull


def cmd_list(_: argparse.Namespace) -> int:
    for m in load_registry():
        status = "installed" if is_installed(m) else "-"
        print(f"{m.id:<24} {m.params_b:>4}B  {m.license:<12} {status:<10} {m.name}")
    return 0


def cmd_recommend(_: argparse.Namespace) -> int:
    ram = psutil.virtual_memory().total / 1024**3
    print(f"Detected RAM: {ram:.1f} GB")
    picks = recommend(ram)
    if not picks:
        print("No recommended model fits this machine.")
        return 1
    for m in picks:
        print(f"  {m.id:<24} needs ~{m.min_ram_gb} GB  ({m.license})")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    path = pull(args.model)
    print(f"Saved to {path}")
    return 0


def cmd_login(_: argparse.Namespace) -> int:
    import getpass

    from .auth import check_token, save_token

    print("Paste your Hugging Face access token (create one at https://huggingface.co/settings/tokens).")
    print("Input is hidden. Press Enter with nothing to cancel.")
    try:
        token = getpass.getpass("HF token: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        print("Cancelled.")
        return 1
    if not token:
        print("Cancelled.")
        return 1
    try:
        user = check_token(token)
    except Exception as exc:  # network errors and invalid tokens both land here
        print(f"Could not verify the token: {exc}", file=sys.stderr)
        return 1
    path = save_token(token)
    print(f"Logged in as {user}. Token saved to {path} (owner-only).")
    return 0


def cmd_logout(_: argparse.Namespace) -> int:
    from .auth import clear_token

    print("Saved token removed." if clear_token() else "No saved token found.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .runner import Runner

    runner = Runner(args.model)
    history: list[dict] = []
    print(f"Chatting with {args.model}. Type /exit to quit.")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user:
            continue
        if user in ("/exit", "/quit"):
            return 0
        history.append({"role": "user", "content": user})
        reply_parts: list[str] = []
        for chunk in runner.chat_stream(history):
            text = chunk["choices"][0].get("delta", {}).get("content")
            if text:
                reply_parts.append(text)
                print(text, end="", flush=True)
        print()
        history.append({"role": "assistant", "content": "".join(reply_parts)})


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    print(f"OpenAI-compatible API on http://{args.host}:{args.port}/v1")
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="localmodel", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="show recommended models").set_defaults(func=cmd_list)
    sub.add_parser("recommend", help="suggest models for this machine").set_defaults(
        func=cmd_recommend
    )

    sub.add_parser("login", help="save your Hugging Face token (for gated models)").set_defaults(
        func=cmd_login
    )
    sub.add_parser("logout", help="delete the saved Hugging Face token").set_defaults(
        func=cmd_logout
    )

    p = sub.add_parser("pull", help="download a model (needs internet once)")
    p.add_argument("model")
    p.set_defaults(func=cmd_pull)

    r = sub.add_parser("run", help="chat with a downloaded model in the terminal")
    r.add_argument("model")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("serve", help="start the OpenAI-compatible API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    if args.command == "run" and args.model not in installed_models():
        print(f"{args.model} is not downloaded. Run `localmodel pull {args.model}`.", file=sys.stderr)
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
