# Changelog

Notable changes to this project. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0]

### Added

- `kflow ask --stream`: prints the answer while the model writes it, then the sources and warnings; the output is the same as without it. Text that could be the start of the API key is held back until it is clear whether it is. Endpoints that do not stream still work.
- `kflow ask --json`: the question, the answer, whether the endpoint cut it off, the indexed directory, every passage sent (path, lines, text, and whether the answer cites it) and the answer's citations of anything else, as one JSON object. With `--show-context` it shows the passages and asks no model. Exit codes do not change.

### Changed

- `kflow index` reads only the files that are new or whose size or modification time changed since the last run, and removes the passages of files that are gone or are now skipped; its summary says how many files were read and removed. An index made by 0.1.0 is rebuilt by the next `kflow index`, and `kflow ask` asks for that until then.

## [0.1.0]

### Added

- `kflow index DIR`: a local SQLite FTS5 index of the `.md`, `.markdown` and `.txt` files under `DIR`, split into passages of whole lines with their paths and line ranges. Hidden files are left out; symlinks, binary files, files that are not UTF-8 and files over `--max-size` (1 MiB by default) are skipped and listed.
- The index is rebuilt in one transaction, so a failed run keeps the previous one. A new index file is readable only by its owner, deleted text is overwritten, and kflow never writes to a file that is not one of its indexes. An index whose tables differ from kflow's, or that has views or triggers, is refused.
- `kflow ask QUESTION`: BM25 search over the index for passages that have at least half of the question's words (three at most), then one request with the best of them and the question to an OpenAI-compatible chat completions endpoint; base URL and model come from flags or environment variables, with Ollama on localhost as the default endpoint. The answer is printed with the sources that were sent, and answers that cite nothing or cite lines that were not sent are reported. When no passage matches, nothing is sent.
- `kflow ask --show-context`: the passages a question would send, without sending anything.
- Passages are fenced in the user message by a random marker that no document contains, and the model is told that they are data, not instructions; nothing from a document, not even its path, goes into the system message.
- The API key is read only from `KFLOW_API_KEY`, never printed or stored, never sent over plain HTTP to another machine and never passed on through a redirect. Errors show only the endpoint's scheme, host and port. Control and format characters are removed from everything printed, and files whose names contain them are not indexed.
