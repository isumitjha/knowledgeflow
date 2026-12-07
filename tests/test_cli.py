import json
import os
import sqlite3
import subprocess
import sys
from importlib.metadata import version

import pytest

from knowledgeflow import cli, index
from knowledgeflow.chat import ChatError
from knowledgeflow.cli import main

KEY = "kf-test-0123456789abcdef0123"
QUESTION = "How do I configure the cache?"
SETUP = (
    "# Setup\n\nInstall with `make setup`.\n\n## Cache\n\nSet CACHE_SIZE to configure the cache.\n"
)
FAQ = "Questions\n\nThe cache is cleared on every deploy.\n"
CONTEXT = """\
==> guide/setup.md:5-7 <==
## Cache

Set CACHE_SIZE to configure the cache.

==> faq.txt:1-3 <==
Questions

The cache is cleared on every deploy.
"""


def refuse(*request):
    raise AssertionError("nothing may be sent")


def run(capsys, *argv, transport=refuse):
    try:
        code = main(list(argv), transport=transport)
    except SystemExit as exc:
        code = exc.code
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture
def docs(tmp_path, monkeypatch):
    """A folder of documents, indexed into .kflow.db in the current directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs" / "guide").mkdir(parents=True)
    (tmp_path / "docs" / "guide" / "setup.md").write_text(SETUP)
    (tmp_path / "docs" / "faq.txt").write_text(FAQ)
    return (tmp_path / "docs").resolve()


@pytest.fixture
def indexed(docs, capsys):
    assert run(capsys, "index", "docs")[0] == 0
    return docs


def test_index_then_ask_prints_the_answer_and_its_sources(docs, capsys, endpoint):
    output = "Indexed 2 files (3 passages) into .kflow.db: 2 new or changed, 0 removed\n"
    assert run(capsys, "index", "docs") == (0, output, "")
    output = "Indexed 2 files (3 passages) into .kflow.db: 0 new or changed, 0 removed\n"
    assert run(capsys, "index", "docs") == (0, output, "")
    endpoint.answer("  Set CACHE_SIZE [guide/setup.md:5-7]; it is cleared on deploy [faq.txt:3-3].")
    code, out, err = run(capsys, "ask", QUESTION, "--model", "example", transport=endpoint)
    assert (code, err) == (0, "")
    assert out == (
        "Set CACHE_SIZE [guide/setup.md:5-7]; it is cleared on deploy [faq.txt:3-3].\n\n"
        f"Sources (relative to {docs}):\n  guide/setup.md:5-7\n  faq.txt:1-3\n"
    )
    (request,) = endpoint.requests
    assert request.url == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in request.headers
    user = request.body["messages"][1]["content"]
    assert user.endswith(f"\n\nQuestion: {QUESTION}")
    assert user.index("Set CACHE_SIZE") < user.index("The cache is cleared") < user.index(QUESTION)
    assert "Install with" not in user and str(docs) not in user


def test_show_context_prints_the_passages_and_sends_nothing(indexed, capsys):
    assert run(capsys, "ask", QUESTION, "--show-context") == (0, CONTEXT, "")
    code, out, _ = run(capsys, "ask", QUESTION, "--show-context", "--top", "1")
    assert (code, out) == (0, CONTEXT.split("\n\n==>")[0] + "\n")


@pytest.mark.parametrize(
    ("question", "message"),
    [
        (
            "kubernetes helm?",
            "no passage in the index has any of kubernetes, helm; no model was asked",
        ),
        (
            "What is the Kubernetes cache policy?",
            "no passage in the index has 2 of kubernetes, cache, policy; no model was asked",
        ),
        ("What is it?", "the question has only common words, so there is nothing to search for"),
        ("", "the question has only common words, so there is nothing to search for"),
    ],
)
@pytest.mark.parametrize("flags", [[], ["--show-context"]])
def test_no_matching_passage_means_no_request(indexed, capsys, question, message, flags):
    assert run(capsys, "ask", question, "--model", "m", *flags) == (1, "", f"kflow: {message}\n")


def test_json_holds_the_answer_and_every_source(indexed, capsys, endpoint):
    endpoint.answer("Set it [guide/setup.md:6-7], see [faq.txt:9-9].", finish_reason="length")
    code, out, err = run(capsys, "ask", QUESTION, "--model", "m", "--json", transport=endpoint)
    assert (code, err) == (0, "")
    assert json.loads(out) == {
        "question": QUESTION,
        "answer": "Set it [guide/setup.md:6-7], see [faq.txt:9-9].",
        "truncated": True,
        "root": str(indexed),
        "sources": [
            {
                "path": "guide/setup.md",
                "first_line": 5,
                "last_line": 7,
                "cited": True,
                "text": "## Cache\n\nSet CACHE_SIZE to configure the cache.",
            },
            {
                "path": "faq.txt",
                "first_line": 1,
                "last_line": 3,
                "cited": False,
                "text": "Questions\n\nThe cache is cleared on every deploy.",
            },
        ],
        "unknown_citations": ["faq.txt:9-9"],
    }


def test_json_with_show_context_sends_nothing(indexed, capsys):
    code, out, err = run(capsys, "ask", QUESTION, "--show-context", "--json")
    assert (code, err) == (0, "")
    shown = json.loads(out)
    assert (shown["answer"], shown["truncated"], shown["unknown_citations"]) == (None, False, [])
    assert [(s["path"], s["first_line"], s["cited"]) for s in shown["sources"]] == [
        ("guide/setup.md", 5, False),
        ("faq.txt", 1, False),
    ]
    assert run(capsys, "ask", "kubernetes", "--json")[:2] == (1, "")


def test_json_shows_neither_the_key_nor_escape_sequences(docs, capsys, endpoint, monkeypatch):
    monkeypatch.setenv("KFLOW_API_KEY", KEY)
    (docs / "faq.txt").write_text(f"The café cache key is {KEY}.\x1b]52;c;ZXZpbA==\x07\n")
    assert run(capsys, "index", "docs")[0] == 0
    endpoint.answer(f"It is {KEY[:5]}\x07{KEY[5:]} \u202e[x\x9b2J.md:1-2]")
    args = ["ask", "cache", "--model", "m", "--json", "--base-url", "https://api.example.com/v1"]
    code, out, _ = run(capsys, *args, transport=endpoint)
    shown = json.loads(out)
    assert code == 0 and shown["answer"] == "It is [redacted] [x2J.md:1-2]"
    texts = {source["path"]: source["text"] for source in shown["sources"]}
    assert texts["faq.txt"] == "The café cache key is [redacted].]52;c;ZXZpbA=="
    assert shown["unknown_citations"] == ["x2J.md:1-2"]
    assert out.isascii() and KEY not in out and "\\u001b" not in out


@pytest.mark.parametrize(
    "pieces",
    [
        ["\n Set CACHE_SIZE ", "[guide/setup.md:5-7]", ".\n\n"],
        list("\n Set CACHE_SIZE [guide/setup.md:5-7].\n\n"),
        ["", "\n", " Set CACHE_SIZE [guide/setup.md:5-7].", "\n\n"],
    ],
)
def test_a_streamed_answer_is_printed_as_it_arrives(indexed, capsys, endpoint, pieces):
    args = ["ask", QUESTION, "--model", "m"]
    endpoint.answer("".join(pieces))
    expected = run(capsys, *args, transport=endpoint)
    endpoint.stream(pieces)
    seen = []

    def watching(*request):
        for line in endpoint(*request):
            seen.append(capsys.readouterr().out)
            yield line

    code, out, err = run(capsys, *args, "--stream", transport=watching)
    assert (code, "".join(seen) + out, err) == expected
    assert endpoint.requests[-1].body["stream"] is True
    # The first piece was printed before the rest of the reply had arrived.
    assert "Set CACHE_SIZE" in "".join(seen)


@pytest.mark.parametrize("gap", ["\t", " " * 40])
def test_a_streamed_key_is_held_back_until_it_can_be_redacted(
    indexed, capsys, endpoint, monkeypatch, gap
):
    monkeypatch.setenv("KFLOW_API_KEY", KEY)
    endpoint.stream(["Key: ", KEY[:5], gap, KEY[5:9], KEY[9:], " [guide/setup.md:5-7], k", "f-no"])
    shown = []

    def transport(*request):
        for line in endpoint(*request):
            shown.append(capsys.readouterr().out)
            yield line

    args = ["ask", QUESTION, "--model", "m", "--stream", "--base-url", "https://api.example.com/v1"]
    code, out, _ = run(capsys, *args, transport=transport)
    shown.append(out)
    printed = "".join(shown)
    assert code == 0 and printed.startswith("Key: [redacted] [guide/setup.md:5-7], kf-no\n\n")
    assert "kf-te" not in printed


def test_a_failed_stream_ends_the_line_before_the_error(indexed, capsys):
    def transport(*request):
        yield b'data: {"choices": [{"delta": {"content": "Set CACHE"}}]}\n'
        raise ChatError("cannot reach http://localhost:11434: timed out")

    code, out, err = run(capsys, "ask", QUESTION, "--model", "m", "--stream", transport=transport)
    assert (code, out, err) == (
        2,
        "Set CACHE\n",
        "kflow: cannot reach http://localhost:11434: timed out\n",
    )


def test_settings_come_from_the_environment(indexed, capsys, endpoint, monkeypatch, tmp_path):
    os.replace(".kflow.db", tmp_path / "elsewhere.db")
    monkeypatch.setenv("KFLOW_INDEX", str(tmp_path / "elsewhere.db"))
    monkeypatch.setenv("KFLOW_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("KFLOW_MODEL", "example-model")
    assert run(capsys, "ask", QUESTION, transport=endpoint)[0] == 0
    (request,) = endpoint.requests
    assert request.url == "https://api.example.com/v1/chat/completions"
    assert request.body["model"] == "example-model"
    args = ["--model", "flag", "--base-url", "http://[::1]:8080", "--index", "elsewhere.db"]
    os.replace(tmp_path / "elsewhere.db", "elsewhere.db")
    assert run(capsys, "ask", QUESTION, *args, transport=endpoint)[0] == 0
    request = endpoint.requests[1]
    assert (request.url, request.body["model"]) == ("http://[::1]:8080/chat/completions", "flag")


def test_the_api_key_is_sent_but_never_shown_or_stored(docs, capsys, endpoint, monkeypatch):
    monkeypatch.setenv("KFLOW_API_KEY", f"  {KEY}\n")
    assert run(capsys, "index", "docs")[0] == 0
    stored = (docs.parent / ".kflow.db").read_bytes()
    assert KEY.encode() not in stored
    split = f"{KEY[:6]}\x07{KEY[6:]}"
    spaced = f"{KEY[:6]}\t{KEY[6:12]}\n{KEY[12:]}"
    endpoint.answer(f"Key {KEY}, {split}, {spaced} [{split}:1-2] [guide/setup.md:5-7]")
    args = ["ask", QUESTION, "--model", "m", "--base-url", "https://api.example.com/v1"]
    code, out, err = run(capsys, *args, transport=endpoint)
    assert code == 0 and "[redacted]" in out and "[redacted]" in err
    assert endpoint.requests[0].headers["Authorization"] == f"Bearer {KEY}"
    monkeypatch.delenv("KFLOW_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    assert run(capsys, *args, transport=endpoint)[0] == 0
    assert "Authorization" not in endpoint.requests[1].headers
    monkeypatch.setenv("KFLOW_API_KEY", KEY)
    endpoint.error = ChatError(f"api.example.com answered 401: bad key {KEY} or {split}")
    failed = run(capsys, *args, transport=endpoint)
    assert failed[0] == 2 and "bad key [redacted] or [redacted]" in failed[2]
    shown = out + err + "".join(failed[1:])
    assert KEY[6:] not in shown and KEY[12:] not in shown
    assert (docs.parent / ".kflow.db").read_bytes() == stored
    # Even a document that holds the key does not show it.
    (docs / "faq.txt").write_text(f"The cache key is {KEY}.\n")
    assert run(capsys, "index", "docs")[0] == 0
    code, out, _ = run(capsys, "ask", "cache", "--show-context")
    assert code == 0 and "The cache key is [redacted]." in out and KEY not in out


def test_documents_and_answers_cannot_send_escape_sequences(docs, capsys, endpoint):
    clipboard = "\x1b]52;c;ZXZpbA==\x07"
    (docs / "faq.txt").write_text(f"The cache {clipboard}is\tcleared \u202eyadot\u2066.\r\n")
    assert run(capsys, "index", "docs")[0] == 0
    code, out, _ = run(capsys, "ask", "cache", "--show-context")
    assert code == 0 and "The cache ]52;c;ZXZpbA==is\tcleared yadot." in out
    endpoint.answer("\x1b[2JCleared\x9b [faq.txt:1-1].\x1b[?1049h")
    code, out, _ = run(capsys, "ask", "cache", "--model", "m", transport=endpoint)
    assert code == 0 and out.startswith("[2JCleared [faq.txt:1-1].[?1049h\n")
    assert not any(char in out for char in "\x1b\x07\x9b\r\u202e")


def test_file_names_cannot_send_escape_sequences(docs, capsys, endpoint):
    (docs / "\x1b[2Jclear.md").write_text("cache\n")
    (docs / "notes\u202etxt.md").write_text("cache\n")
    code, out, err = run(capsys, "index", "docs")
    reason = "the name has control or format characters, or is not UTF-8"
    assert (code, out) == (
        0,
        "Indexed 2 files (3 passages) into .kflow.db: 2 new or changed, 0 removed\n",
    )
    assert err == f"kflow: skipped [2Jclear.md: {reason}\nkflow: skipped notestxt.md: {reason}\n"
    # An index written by something else could still hold such a name: it is never shown raw.
    db = sqlite3.connect(".kflow.db")
    db.execute("INSERT INTO passages VALUES ('\x1b[2Jclear\u202e.md', 1, 1, 'cache cache')")
    db.commit()
    db.close()
    code, out, _ = run(capsys, "ask", "cache", "--show-context")
    assert code == 0 and out.startswith("==> [2Jclear.md:1-1 <==\ncache cache\n")
    endpoint.answer("Cleared [\x1b[2Jclear\u202e.md:1-1] [\x1b[2Jother\u202e.md:1-2]")
    code, out, err = run(capsys, "ask", "cache", "--model", "m", transport=endpoint)
    assert code == 0 and "\n  [2Jclear.md:1-1\n" in out
    assert (
        err == "kflow: the answer cites 2Jother.md:1-2, which is not in the passages it was given\n"
    )
    shown = out + err
    assert "\x1b" not in shown and "\u202e" not in shown


def test_database_errors_cannot_send_escape_sequences(indexed, capsys, monkeypatch):
    def failing(*args):
        raise sqlite3.OperationalError("database is locked \x1b]52;c;ZXZpbA==\x07")

    monkeypatch.setattr(cli, "search", failing)
    code, _, err = run(capsys, "ask", QUESTION)
    assert (code, err) == (2, "kflow: cannot read .kflow.db: database is locked ]52;c;ZXZpbA==\n")
    monkeypatch.setattr(cli, "build", failing)
    code, _, err = run(capsys, "index", "docs")
    assert (code, err) == (2, "kflow: cannot write .kflow.db: database is locked ]52;c;ZXZpbA==\n")


def test_ask_opens_the_index_read_only(indexed, capsys, monkeypatch):
    writable = []

    def spying_connect(*args, **kwargs):
        db = index.connect(*args, **kwargs)
        try:
            db.execute("CREATE TABLE probe (x)")
            writable.append(True)
        except sqlite3.OperationalError:
            writable.append(False)
        db.rollback()
        return db

    monkeypatch.setattr(cli, "connect", spying_connect)
    assert run(capsys, "ask", QUESTION, "--show-context")[0] == 0
    assert writable == [False]


def test_answers_without_valid_citations_are_flagged(indexed, capsys, endpoint):
    endpoint.answer("The cache is cleared on deploy.")
    code, out, err = run(capsys, "ask", QUESTION, "--model", "m", transport=endpoint)
    assert code == 0 and out.startswith("The cache is cleared on deploy.\n\nSources")
    assert err == "kflow: the answer cites no sources; check it against the passages listed\n"
    endpoint.answer("Wrong [guide/setup.md:1-3], right [faq.txt:1-3]", finish_reason="length")
    code, _, err = run(capsys, "ask", QUESTION, "--model", "m", transport=endpoint)
    assert code == 0
    assert err == (
        "kflow: the answer is incomplete: the endpoint stopped at its length limit\n"
        "kflow: the answer cites guide/setup.md:1-3, which is not in the passages it was given\n"
    )


def test_ask_errors_exit_two(docs, capsys, endpoint):
    code, _, err = run(capsys, "ask", QUESTION, "--model", "m")
    assert (code, err) == (2, "kflow: no index at .kflow.db; run `kflow index DIR` first\n")
    assert run(capsys, "index", "docs")[0] == 0
    message = "kflow: set --model or KFLOW_MODEL to the model to ask\n"
    assert run(capsys, "ask", QUESTION) == (2, "", message)
    endpoint.error = ChatError("cannot reach http://localhost:11434/v1/chat/completions: refused")
    code, _, err = run(capsys, "ask", QUESTION, "--model", "m", transport=endpoint)
    assert (code, err) == (2, f"kflow: {endpoint.error}\n")
    code, _, err = run(capsys, "ask", QUESTION, "--model", "m", "--base-url", "localhost:11434")
    assert code == 2 and "must start with http:// or https://" in err
    code, _, err = run(capsys, "ask", QUESTION, "--index", "docs/faq.txt")
    assert (code, err) == (2, "kflow: docs/faq.txt is not a knowledgeflow index\n")


def test_index_lists_what_it_skips(docs, capsys, tmp_path):
    (tmp_path / "secret.md").write_text("outside\n")
    (docs / "link.md").symlink_to(tmp_path / "secret.md")
    (docs / "data.txt").write_bytes(b"\x00\x01")
    (docs / "big.md").write_text("x" * 200)
    code, out, err = run(capsys, "index", "docs", "--max-size", "100")
    assert (code, out) == (
        0,
        "Indexed 2 files (3 passages) into .kflow.db: 2 new or changed, 0 removed\n",
    )
    assert err == (
        "kflow: skipped big.md: larger than 100 bytes\n"
        "kflow: skipped data.txt: binary\n"
        "kflow: skipped link.md: a symbolic link\n"
    )


def test_index_errors(docs, capsys, tmp_path):
    (tmp_path / "empty").mkdir()
    message = "kflow: found no Markdown or text to index in empty; the index was not changed\n"
    assert run(capsys, "index", "empty") == (1, "", message)
    assert not (tmp_path / ".kflow.db").exists()
    assert run(capsys, "index", "missing") == (2, "", "kflow: missing is not a directory\n")
    code, _, err = run(capsys, "index", "docs/faq.txt")
    assert (code, err) == (2, "kflow: docs/faq.txt is not a directory\n")
    code, _, err = run(capsys, "index", "docs", "--index", "docs/faq.txt")
    assert (code, err) == (2, "kflow: docs/faq.txt is not a knowledgeflow index\n")
    assert (docs / "faq.txt").read_text() == FAQ


@pytest.mark.parametrize(
    "args",
    [
        ["ask", "q", "--top", "0"],
        ["ask", "q", "--json", "--stream"],
        ["ask", "q", "--top", "21"],
        ["ask", "q", "--top", "x"],
        ["ask", "q", "--timeout", "0"],
        ["ask", "q", "--timeout", "nan"],
        ["ask", "q", "--timeout", "inf"],
        ["index", "docs", "--max-size", "0"],
        ["index", "docs", "--max-size", "104857601"],
        ["index", "docs", "--max-size", "99999999999999999999"],
        ["index"],
        ["ask"],
        [],
    ],
)
def test_invalid_arguments_exit_two(docs, capsys, args):
    code, out, err = run(capsys, *args)
    assert (code, out) == (2, "") and err.startswith("usage: kflow")


def test_version(capsys):
    assert run(capsys, "--version") == (0, f"{version('isumitjha-knowledgeflow')}\n", "")


def test_a_reader_that_stops_early_gives_the_broken_pipe_status(indexed):
    reader, writer = os.pipe()
    os.close(reader)
    command = [sys.executable, "-m", "knowledgeflow.cli", "ask", QUESTION, "--show-context"]
    with os.fdopen(writer, "wb") as pipe:
        done = subprocess.run(command, check=False, stdout=pipe, stderr=subprocess.PIPE, timeout=60)
    assert (done.returncode, done.stderr) == (141, b"")
