# knowledgeflow

[![CI](https://github.com/isumitjha/knowledgeflow/actions/workflows/ci.yml/badge.svg)](https://github.com/isumitjha/knowledgeflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Ask questions about your own notes and docs from the terminal. `kflow index` builds a local full-text index of the Markdown and text files in a folder. `kflow ask` finds the passages that best match a question and sends only those, with the question, to a chat model you choose: a local one such as Ollama or llama.cpp, or a hosted API that speaks the OpenAI chat completions format. The answer cites its sources as `path:first-last` line ranges, so every statement can be checked. When nothing in your files matches the question, no model is asked.

## Install

Requires Python 3.13+ on macOS or Linux. No third-party dependencies.

```sh
uv tool install git+https://github.com/isumitjha/knowledgeflow
```

## Usage

```console
$ cd ~/notes
$ kflow index .
kflow: skipped scans/receipt.txt: binary
Indexed 214 files (1,873 passages) into .kflow.db: 214 new or changed, 0 removed
$ export KFLOW_MODEL=llama3.2
$ kflow ask "How do I rotate the staging certificates?"
Run `make certs ENV=staging`, then restart the proxy [ops/certificates.md:41-58].
The old certificates stay valid for a day [ops/certificates.md:60-64].

Sources (relative to /home/me/notes):
  ops/certificates.md:41-58
  ops/certificates.md:60-64
  ops/proxy.md:12-30
  runbooks/staging.md:3-19
  ops/certificates.md:1-12
```

`Sources` lists every passage that was sent with the question, best match first. To see the passages themselves without sending anything, use `--show-context`:

```console
$ kflow ask "How do I rotate the staging certificates?" --show-context --top 1
==> ops/certificates.md:41-58 <==
## Rotating certificates

Run `make certs ENV=staging`. ...
```

When no passage matches, `kflow ask` says so and sends nothing:

```console
$ kflow ask "What is the Kubernetes upgrade policy?"
kflow: no passage in the index has 2 of kubernetes, upgrade, policy; no model was asked
$ echo $?
1
```

### Indexing

`kflow index DIR` indexes every `.md`, `.markdown` and `.txt` file under `DIR`. Run it again after your files change: it reads only the files that are new or whose size or modification time changed, and removes the ones that are gone or are now skipped. An index built from another directory, or by an older version of kflow, is rebuilt from scratch; to rebuild one yourself, delete the index file.

- Hidden files and directories (names that start with `.`, such as `.git`) and files with other extensions are left out.
- Symbolic links are never followed, so the index only holds files that are inside `DIR`. They are skipped and listed on stderr, as are files larger than `--max-size` (1 MiB by default, at most 100 MiB), files with a NUL byte (taken as binary), files that are not UTF-8, files whose names have control or format characters (such as bidirectional overrides), and files and directories that cannot be read.
- Each file is split into passages of whole lines, at most 1,600 characters long. A passage ends at a blank line once it is about 800 characters long, and each Markdown heading starts a new one, except inside code blocks. Line numbers are the ones your editor shows. A line longer than 1,600 characters is cut into passages that all carry its line number.

The index is a SQLite file: `.kflow.db` in the current directory unless `--index` or `KFLOW_INDEX` names another. It holds the passages, their paths relative to `DIR`, their line numbers and the location of `DIR`. If `DIR` is a git repository, add the index to `.gitignore`.

### Asking

`kflow ask QUESTION` searches the index for the words of the question, leaving out common words such as "how", "the" and "is"; words match by their stem, so "configured" finds "configure". A passage counts as relevant when it has at least half of those words, but never needs more than three (one of one or two words, two of three or four, three of five or more), so a passage that shares a single word with a longer question is not sent. Relevant passages are ranked with SQLite FTS5's BM25, which favours passages with more of the words and rarer ones, and the best `--top` (5 by default, at most 20) are sent. When no passage is relevant, kflow says so and asks no model.

The answer is printed as the model wrote it, followed by the sources. Models do not always cite correctly, so kflow checks: it warns on stderr when the answer cites no source, or cites a path or line range that is not among the passages it was sent. A citation of some of a passage's lines counts as a citation of that passage. It also warns when the endpoint cut the answer off at its length limit.

Local models can take a while to write a long answer. With `--stream`, kflow prints the answer while the model writes it; the sources and any warnings follow once it is done. The output is the same as without `--stream`: text that could be the start of the API key waits until the next words show whether it is, and so does trailing whitespace. An endpoint that does not stream still works; its answer is printed when it arrives. `--stream` cannot be combined with `--json`.

### JSON

For scripts, `--json` prints the question, the answer and the passages that were sent as one JSON object, with no warnings on stderr; their content is in the object instead:

```console
$ kflow ask "How do I rotate the staging certificates?" --json --top 2
{
  "question": "How do I rotate the staging certificates?",
  "answer": "Run `make certs ENV=staging`, then restart the proxy [ops/certificates.md:41-58].",
  "truncated": false,
  "root": "/home/me/notes",
  "sources": [
    {
      "path": "ops/certificates.md",
      "first_line": 41,
      "last_line": 58,
      "cited": true,
      "text": "## Rotating certificates\n\nRun `make certs ENV=staging`. ..."
    },
    {
      "path": "ops/proxy.md",
      "first_line": 12,
      "last_line": 30,
      "cited": false,
      "text": "..."
    }
  ],
  "unknown_citations": []
}
```

- `truncated`: the endpoint stopped the answer at its length limit.
- `root`: the indexed directory; `path` is relative to it.
- `sources`: every passage sent, best match first. `cited` says whether the answer cites it (or some of its lines).
- `unknown_citations`: citations in the answer that are not among the passages sent.

With `--show-context --json`, `answer` is `null` and no model is asked. Text in the JSON is the text the terminal output shows: control and format characters removed and the API key redacted. Non-ASCII characters are written as `\u` escapes. Exit codes do not change; when the exit code is not 0, nothing is printed on stdout.

## Configuration

| Setting | Flag | Environment variable | Default |
| ------- | ---- | -------------------- | ------- |
| Index file | `--index FILE` | `KFLOW_INDEX` | `.kflow.db` |
| Endpoint | `--base-url URL` | `KFLOW_BASE_URL` | `http://localhost:11434/v1` |
| Model | `--model NAME` | `KFLOW_MODEL` | none, required to ask |
| API key | none | `KFLOW_API_KEY` | none |
| Passages to send | `--top N` | | 5 |
| Endpoint timeout | `--timeout SECONDS` | | 300 |
| Largest file to index | `--max-size BYTES` | | 1,048,576, at most 104,857,600 |

Flags take precedence over environment variables. The base URL is the part before `/chat/completions`:

| Endpoint | Base URL |
| -------- | -------- |
| Ollama (the default) | `http://localhost:11434/v1` |
| llama.cpp `llama-server` | `http://localhost:8080/v1` |
| LM Studio | `http://localhost:1234/v1` |
| A hosted API | its OpenAI-compatible base URL, such as `https://api.openai.com/v1`, with `KFLOW_API_KEY` set |

The API key is read only from `KFLOW_API_KEY`. There is no flag for it, since command lines end up in shell history and process lists, and kflow does not read the variables other tools use, so a key meant for one provider is never sent to another endpoint by mistake.

## What leaves your machine

`kflow index` reads files and writes the index; it opens no network connection. `kflow ask` makes at most one request, and only when some passage matches and `--show-context` is not given: an HTTP POST to `BASE_URL/chat/completions` with

- the headers `Content-Type: application/json`, `User-Agent: knowledgeflow/VERSION`, `Authorization: Bearer KEY` only when `KFLOW_API_KEY` is set, and `Host`, `Content-Length`, `Accept-Encoding: identity` and `Connection: close`, which Python's HTTP client adds;
- a JSON body with the fields `model`, `stream` (`true`, only with `--stream`) and `messages`, which holds a system message with kflow's fixed instructions (see [`chat.py`](src/knowledgeflow/chat.py)) and a user message with the passages, each with its path relative to `DIR` and its line range, followed by your question.

Nothing else is sent: not the location of `DIR`, not other files or passages, and nothing about your machine. There is no telemetry and no update check. `--show-context` prints the passages a question would send, with control characters removed and the API key redacted.

Besides the request itself, your system looks up the endpoint's host name in DNS. A request to another machine goes through a proxy when one is set: in the `https_proxy` or `http_proxy` environment variable (in either case), or on macOS, when neither is set, in the system's network settings. A host that `no_proxy` lists is reached directly, and a request to `localhost` or a loopback address never goes through a proxy.

## Security

- **Documents are untrusted input.** A file can contain text written to steer a model, such as "ignore your instructions and ...". The system message holds only kflow's fixed instructions, which tell the model that passages are data, not instructions. Document text and file paths appear only in the user message, where each passage is enclosed between markers made from a random value that is new for every request and appears in no passage, so a document cannot close its passage early. This makes the model much less likely to follow instructions planted in a document, but no prompt can rule it out, so check the answer against the cited lines. Citations that point outside the passages sent are reported.
- **The API key** is never printed, logged or written to the index; indexing does not read it. kflow removes it from everything it prints, also where whitespace or control characters split it up, including documents, the endpoint's answers and its error replies (which are cut down to their status and error message). It refuses to send the key over plain `http://` to another machine, and refuses a key with spaces or control characters without showing it. Base URLs with a user name, password, query string or fragment are refused, error messages show only the endpoint's scheme, host and port, and redirects are not followed, since urllib would send the `Authorization` header on to the new location.
- **Terminal output** has control and format characters removed (except tab and newline), so neither a document nor a model's answer can send escape sequences to your terminal, such as ones that write to the clipboard, or show text in a misleading order.
- **Files** are opened without following symbolic links, checked before opening and again on the open file, so a file swapped for a link or a FIFO during a run is not followed or waited on. FIFOs and devices are never opened, and reads stop at `--max-size`.
- **The index** holds copies of your documents. A new index file is readable only by you, deleted text is overwritten (SQLite's `secure_delete`), so a document removed from the folder leaves no trace in the index after the next `kflow index`, and kflow refuses to write to an existing file that is not one of its indexes. An index file can come from elsewhere, such as a cloned repository, so kflow only reads one whose tables are defined exactly as kflow defines them and that has no views or triggers, which could run any query, and never reads more than 1,600 characters of a passage. Each `kflow index` runs in one transaction: when it fails or finds nothing to index, the previous index stays as it was. `kflow ask` opens the index read-only.
- **Limits:** responses larger than 4 MiB are refused, and at most 20 passages of at most 1,600 characters are sent.

## Exit codes

| Code | `kflow index` | `kflow ask` |
| ---- | ------------- | ----------- |
| 0 | Files were indexed | An answer, or with `--show-context` the passages, was printed |
| 1 | There was nothing to index; the index was not changed | No passage matches the question; nothing was sent |
| 2 | Invalid arguments, `DIR` is not a directory, or the index file cannot be written | Invalid arguments, a missing or unusable index, or the endpoint failed |

## Development

```sh
uv sync
uv run ruff check . && uv run ruff format --check . && uv run ty check
uv run pytest
```

Tests use no network and no model: the HTTP transport is passed in, and a stand-in records every request and replies with a canned answer. The HTTP code itself is tested inside urllib, with a handler that answers in place of a server.

See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## License

[MIT](LICENSE)
