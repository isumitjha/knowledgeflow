"""The `kflow` command: `kflow index DIR` and `kflow ask QUESTION`."""

import argparse
import io
import json
import os
import sqlite3
import sys
import unicodedata
from importlib.metadata import version
from pathlib import Path

from knowledgeflow.chat import Answer, ChatError, Transport, ask, citations, http_post, redact
from knowledgeflow.index import (
    MAX_SIZE,
    InvalidIndex,
    Passage,
    build,
    connect,
    required,
    root_of,
    search,
    words,
)

BASE_URL = "http://localhost:11434/v1"
LARGEST = 100 * 1024 * 1024


def printable(text: str) -> str:
    """`text` without control characters (except tab and newline) or format characters.

    Nothing in a document, a file name or a model's answer can then send escape sequences to
    the terminal, or make text show in another order than it is read (bidirectional controls).
    """
    return "".join(c for c in text if c in "\t\n" or unicodedata.category(c) not in ("Cc", "Cf"))


def show(text: str, end: str = "\n") -> int:
    """Print `text`; 141, the shell's status for a broken pipe, if nothing reads it any more."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        # Escape what the terminal's encoding cannot show instead of failing.
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        print(text, end=end, flush=True)
    except BrokenPipeError:
        # Python flushes stdout again at exit; send that to devnull so it does not fail too.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 141
    return 0


def held(text: str, key: str | None) -> int:
    """How many characters at the end of `text` could be the start of the key.

    redact() also finds the key where whitespace splits it up, so whitespace is skipped.
    """
    start = len(text)
    if key:
        letters = 0
        for i in range(len(text.rstrip()) - 1, -1, -1):
            if text[i].isspace():
                continue
            letters += 1
            if letters >= len(key):
                break
            if key.startswith("".join(text[i:].split())):
                start = i
    return len(text) - start


class Stream:
    """Prints an answer as it arrives, cleaned and redacted like all output.

    Text that could be the start of the key waits until more text shows whether it is, and so
    does trailing whitespace, so the result is the same as printing the whole answer at once.
    """

    def __init__(self, key: str | None) -> None:
        self.key = key
        self.pending = ""
        self.started = False
        self.status = 0

    def write(self, text: str) -> None:
        text = printable(text)
        if not self.started:
            text = text.lstrip()
            self.started = bool(text)
        self.pending = redact(self.pending + text, self.key)
        ready = min(len(self.pending.rstrip()), len(self.pending) - held(self.pending, self.key))
        self.emit(self.pending[:ready])
        self.pending = self.pending[ready:]

    def close(self) -> None:
        self.emit(self.pending.rstrip())
        self.pending = ""

    def emit(self, text: str) -> None:
        if text and not self.status:
            self.status = show(text, end="")


def warn(message: str, key: str | None = None) -> None:
    # Control characters go first: a key split up by them would otherwise escape redaction.
    print(f"kflow: {redact(printable(message), key)}", file=sys.stderr)


def size(text: str) -> int:
    value = int(text)
    if not 1 <= value <= LARGEST:
        raise argparse.ArgumentTypeError(f"must be from 1 to {LARGEST:,}")
    return value


def top(text: str) -> int:
    value = int(text)
    if not 1 <= value <= 20:
        raise argparse.ArgumentTypeError("must be from 1 to 20")
    return value


def seconds(text: str) -> float:
    value = float(text)
    if not 1 <= value <= 3600:
        raise argparse.ArgumentTypeError("must be from 1 to 3600")
    return value


def index_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    directory = printable(str(args.directory))
    try:
        root = args.directory.resolve(strict=True)
    except (OSError, RuntimeError):
        root = None
    if root is None or not root.is_dir():
        parser.exit(2, f"kflow: {directory} is not a directory\n")
    try:
        summary = build(root, args.index, args.max_size)
    except InvalidIndex as exc:
        parser.exit(2, f"kflow: {printable(str(exc))}\n")
    except sqlite3.Error as exc:
        parser.exit(2, f"kflow: cannot write {printable(f'{args.index}: {exc}')}\n")
    except OSError as exc:
        parser.exit(2, f"kflow: cannot read {directory}: {exc.strerror}\n")
    for skipped in summary.skipped:
        warn(f"skipped {skipped.path}: {skipped.reason}")
    if not summary.passages:
        warn(f"found no Markdown or text to index in {directory}; the index was not changed")
        return 1
    return show(
        f"Indexed {summary.files:,} files ({summary.passages:,} passages) "
        f"into {printable(str(args.index))}: {summary.read:,} new or changed, "
        f"{summary.removed:,} removed"
    )


def report(
    question: str,
    root: str,
    passages: list[Passage],
    key: str | None,
    answer: Answer | None = None,
    cited: set[str] | None = None,
    unknown: list[str] | None = None,
) -> str:
    """The question, the answer and the passages sent as JSON, with the text the terminal shows."""

    def clean(text: str) -> str:
        return redact(printable(text), key)

    return json.dumps(
        {
            "question": clean(question),
            "answer": clean(answer.text.strip()) if answer else None,
            "truncated": bool(answer and answer.truncated),
            "root": clean(root),
            "sources": [
                {
                    "path": clean(p.path),
                    "first_line": p.first_line,
                    "last_line": p.last_line,
                    "cited": p.source in (cited or set()),
                    "text": clean(p.text),
                }
                for p in passages
            ],
            "unknown_citations": [clean(citation) for citation in unknown or []],
        },
        indent=2,
    )


def ask_command(
    parser: argparse.ArgumentParser, args: argparse.Namespace, transport: Transport
) -> int:
    try:
        db = connect(args.index)
        try:
            root = root_of(db) or ""  # connect checked that there is one
            terms = words(args.question)
            passages = search(db, terms, args.top)
        finally:
            db.close()
    except InvalidIndex as exc:
        parser.exit(2, f"kflow: {printable(str(exc))}\n")
    except sqlite3.Error as exc:
        parser.exit(2, f"kflow: cannot read {printable(f'{args.index}: {exc}')}\n")
    if not terms:
        warn("the question has only common words, so there is nothing to search for")
        return 1
    if not passages:
        share = "any" if required(terms) == 1 else required(terms)
        warn(f"no passage in the index has {share} of {', '.join(terms)}; no model was asked")
        return 1
    key = os.environ.get("KFLOW_API_KEY", "").strip() or None
    if args.show_context and args.json:
        return show(report(args.question, root, passages, key))
    if args.show_context:
        context = "\n\n".join(f"==> {p.source} <==\n{p.text}" for p in passages)
        return show(redact(printable(context), key))
    if not args.model:
        parser.exit(2, "kflow: set --model or KFLOW_MODEL to the model to ask\n")
    stream = Stream(key) if args.stream else None
    try:
        answer = ask(
            args.question,
            passages,
            base_url=args.base_url,
            model=args.model,
            key=key,
            timeout=args.timeout,
            transport=transport,
            on_text=stream.write if stream else None,
        )
    except ChatError as exc:
        if stream and stream.started:
            stream.close()
            stream.emit("\n")
        parser.exit(2, f"kflow: {redact(printable(str(exc)), key)}\n")
    cited, unknown = citations(answer.text, passages)
    if args.json:
        # The warnings below are in the JSON: truncated, cited and unknown_citations.
        return show(report(args.question, root, passages, key, answer, cited, unknown))
    sources = ["", f"Sources (relative to {root}):", *(f"  {p.source}" for p in passages)]
    if stream:
        stream.close()
        status = stream.status or show(redact(printable("\n".join(["", *sources])), key))
    else:
        lines = [printable(answer.text).strip(), *sources]
        status = show(redact(printable("\n".join(lines)), key))
    if answer.truncated:
        warn("the answer is incomplete: the endpoint stopped at its length limit")
    if not cited and not unknown:
        warn("the answer cites no sources; check it against the passages listed")
    for citation in unknown:
        warn(f"the answer cites {citation}, which is not in the passages it was given", key)
    return status


def main(argv: list[str] | None = None, transport: Transport = http_post) -> int:
    parser = argparse.ArgumentParser(
        prog="kflow",
        description="Ask questions about your Markdown and text files. `kflow index` builds a "
        "local full-text index; `kflow ask` sends the best-matching passages and your question "
        "to an OpenAI-compatible endpoint and prints the answer with its sources.",
    )
    parser.add_argument("--version", action="version", version=version("isumitjha-knowledgeflow"))
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    index_file = Path(os.environ.get("KFLOW_INDEX") or ".kflow.db")
    index_help = "the index file (default: $KFLOW_INDEX, or .kflow.db in the current directory)"

    indexer = commands.add_parser(
        "index",
        help="index the Markdown and text files under a directory",
        description="Index the .md, .markdown and .txt files under DIR. Only files that are new "
        "or whose size or modification time changed are read again. Hidden files, symlinks, "
        "binary files, files that are not UTF-8 and files larger than --max-size are skipped "
        "and listed.",
        epilog="Exit status: 0 when files were indexed, 1 when there was nothing to index, "
        "2 on errors.",
    )
    indexer.add_argument("directory", type=Path, metavar="DIR")
    indexer.add_argument("--index", type=Path, default=index_file, metavar="FILE", help=index_help)
    indexer.add_argument(
        "--max-size",
        type=size,
        default=MAX_SIZE,
        metavar="BYTES",
        help=f"skip files larger than this, up to {LARGEST:,} (default: {MAX_SIZE:,})",
    )

    asker = commands.add_parser(
        "ask",
        help="answer a question from the indexed files, citing them",
        description="Find the passages that best match QUESTION and send them, with the "
        "question, to an OpenAI-compatible chat completions endpoint. The answer cites them as "
        "path:first-last. When no passage matches, no request is sent. The API key is read "
        "from KFLOW_API_KEY only.",
        epilog="Exit status: 0 when an answer or the passages were printed, 1 when no passage "
        "matches the question, 2 on errors.",
    )
    asker.add_argument("question", metavar="QUESTION")
    asker.add_argument("--index", type=Path, default=index_file, metavar="FILE", help=index_help)
    asker.add_argument(
        "--top", type=top, default=5, metavar="N", help="passages to send, 1-20 (default: 5)"
    )
    asker.add_argument(
        "--show-context",
        action="store_true",
        help="print the passages that would be sent, and send nothing",
    )
    output = asker.add_mutually_exclusive_group()
    output.add_argument(
        "--json",
        action="store_true",
        help="print the question, the answer and the passages sent as JSON",
    )
    output.add_argument(
        "--stream",
        action="store_true",
        help="print the answer while the model is writing it",
    )
    asker.add_argument(
        "--base-url",
        default=os.environ.get("KFLOW_BASE_URL") or BASE_URL,
        metavar="URL",
        help=f"the endpoint's base URL (default: $KFLOW_BASE_URL, or {BASE_URL})",
    )
    asker.add_argument(
        "--model",
        default=os.environ.get("KFLOW_MODEL") or None,
        metavar="NAME",
        help="the model to ask (default: $KFLOW_MODEL)",
    )
    asker.add_argument(
        "--timeout",
        type=seconds,
        default=300,
        metavar="SECONDS",
        help="how long to wait for the endpoint, 1-3600 (default: 300)",
    )
    args = parser.parse_args(argv)
    if args.command == "index":
        return index_command(parser, args)
    return ask_command(parser, args, transport)


if __name__ == "__main__":
    raise SystemExit(main())
