import itertools
import os
import sqlite3
import stat
import threading

import pytest

from knowledgeflow import index
from knowledgeflow.index import (
    APPLICATION_ID,
    LIMIT,
    MAX_SIZE,
    MAX_TERMS,
    InvalidIndex,
    Skipped,
    build,
    connect,
    documents,
    plain,
    search,
    split,
    words,
)


def write(root, name, text):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def rows(path):
    db = sqlite3.connect(path)
    try:
        query = "SELECT path, first_line, last_line, text FROM passages ORDER BY path, first_line"
        return db.execute(query).fetchall()
    finally:
        db.close()


def walk(root, max_size=MAX_SIZE):
    skipped = []
    found = [(path, text) for path, _, text in documents(root, max_size, skipped, {})]
    return found, skipped


@pytest.fixture
def docs(tmp_path):
    root = tmp_path / "docs"
    write(root, "b.md", "# B\n")
    write(root, "a/z.txt", "z\n")
    write(root, "a/y.MARKDOWN", "y\n")
    write(root, "a/script.py", "print()\n")
    write(root, "README", "no extension\n")
    write(root, ".hidden.md", "hidden\n")
    write(root, ".git/notes.md", "hidden\n")
    return root.resolve()


def test_passages_carry_the_line_numbers_an_editor_shows():
    text = "# Title\r\n\r\nIntro\fwith a form feed and a line separator.\r\n\n## Next\nBody\n"
    assert list(split(text)) == [
        (1, 3, "# Title\n\nIntro\fwith a form feed and a line separator."),
        (5, 6, "## Next\nBody"),
    ]


def test_headings_start_passages_except_inside_code_blocks():
    text = "intro\n# A\none\n```sh\n# a comment\n```\n## B\ntwo\n#hashtag\n"
    assert list(split(text)) == [
        (1, 1, "intro"),
        (2, 6, "# A\none\n```sh\n# a comment\n```"),
        (7, 9, "## B\ntwo\n#hashtag"),
    ]


def test_long_sections_end_at_a_blank_line_and_stay_under_the_limit():
    paragraphs = [" ".join(f"word{i}x{j}" for j in range(40)) for i in range(20)]
    text = "\n\n".join(paragraphs)
    lines = text.split("\n")
    passages = list(split(text))
    assert len(passages) > 3
    for first, last, part in passages:
        assert part == "\n".join(lines[first - 1 : last])
        assert len(part) <= LIMIT
    # Each passage after the first starts right after a blank line, and none is left out.
    assert all(lines[first - 2] == "" for first, _, _ in passages[1:])
    assert [n for first, last, _ in passages for n in range(first, last + 1, 2)] == list(
        range(1, len(lines) + 1, 2)
    )


def test_a_section_without_blank_lines_is_cut_before_the_limit():
    lines = [f"line {i:02} " + "x" * 90 for i in range(40)]
    passages = list(split("\n".join(lines)))
    assert passages[0][0] == 1 and passages[-1][1] == 40
    for (_, last, part), (first, _, _) in itertools.pairwise(passages):
        assert first == last + 1
        assert len(part) <= LIMIT < len(part) + 1 + len(lines[first - 1])


def test_a_line_longer_than_the_limit_becomes_passages_with_its_number():
    text = f"before\n{'a' * (2 * LIMIT + 10)}\n{' ' * (LIMIT + 5)}\nafter"
    assert list(split(text)) == [
        (1, 1, "before"),
        (2, 2, "a" * LIMIT),
        (2, 2, "a" * LIMIT),
        (2, 2, "a" * 10),
        (4, 4, "after"),
    ]


@pytest.mark.parametrize("text", ["", "\n", " \n\t\r\n\n"])
def test_blank_documents_have_no_passages(text):
    assert list(split(text)) == []


def test_reads_markdown_and_text_files_and_nothing_else(docs):
    found = [("b.md", "# B\n"), ("a/y.MARKDOWN", "y\n"), ("a/z.txt", "z\n")]
    assert walk(docs) == (found, [])


def test_symlinks_are_listed_and_never_followed(docs, tmp_path):
    write(tmp_path, "outside/secret.md", "outside secret\n")
    (docs / "file-link.md").symlink_to(tmp_path / "outside" / "secret.md")
    (docs / "dir-link").symlink_to(tmp_path / "outside")
    (docs / "inside-link.md").symlink_to(docs / "b.md")
    (docs / "dangling.md").symlink_to(tmp_path / "missing.md")
    found, skipped = walk(docs)
    assert [path for path, _ in found] == ["b.md", "a/y.MARKDOWN", "a/z.txt"]
    assert skipped == [
        Skipped(path, "a symbolic link")
        for path in ["dir-link", "dangling.md", "file-link.md", "inside-link.md"]
    ]


@pytest.mark.parametrize("swap", ["symlink", "fifo"])
def test_a_file_swapped_after_the_check_is_not_followed_or_waited_on(
    docs, tmp_path, monkeypatch, swap
):
    write(tmp_path, "secret.md", "outside secret\n")
    real_stat = os.stat

    def racing_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == "b.md":
            os.unlink("b.md", dir_fd=kwargs["dir_fd"])
            if swap == "symlink":
                os.symlink(tmp_path / "secret.md", "b.md", dir_fd=kwargs["dir_fd"])
            else:
                os.mkfifo("b.md", dir_fd=kwargs["dir_fd"])
        return result

    monkeypatch.setattr(os, "stat", racing_stat)
    results = []
    thread = threading.Thread(target=lambda: results.append(walk(docs)), daemon=True)
    thread.start()
    thread.join(timeout=10)
    found, skipped = results[0]
    assert "outside secret" not in str(found)
    reason = "cannot be read: " if swap == "symlink" else "not a regular file"
    assert [(s.path, s.reason.startswith(reason)) for s in skipped] == [("b.md", True)]


def test_a_directory_swapped_for_a_symlink_after_the_check_is_not_followed(
    docs, tmp_path, monkeypatch
):
    write(tmp_path, "outside/secret.md", "outside secret\n")
    real_stat, swapped = os.stat, []

    def racing_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == "a" and not swapped:
            swapped.append(path)
            fd = kwargs["dir_fd"]
            os.rename("a", "moved", src_dir_fd=fd, dst_dir_fd=fd)
            os.symlink(tmp_path / "outside", "a", dir_fd=fd)
        return result

    monkeypatch.setattr(os, "stat", racing_stat)
    found, _ = walk(docs)
    assert swapped and found == [("b.md", "# B\n")]


def test_files_over_the_size_limit_are_skipped(docs):
    write(docs, "fits.md", "x" * 100)
    write(docs, "large.md", "x" * 101)
    found, skipped = walk(docs, max_size=100)
    assert ("fits.md", "x" * 100) in found
    assert skipped == [Skipped("large.md", "larger than 100 bytes")]


def test_a_file_that_grows_after_the_check_is_still_capped(docs, monkeypatch):
    write(docs, "grows.md", "x" * 50)
    real_stat = os.stat

    def growing_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        if path == "grows.md":
            with open(docs / "grows.md", "a") as file:
                file.write("x" * 100)
        return result

    monkeypatch.setattr(os, "stat", growing_stat)
    _, skipped = walk(docs, max_size=100)
    assert skipped == [Skipped("grows.md", "larger than 100 bytes")]


def test_binary_and_non_utf8_files_are_skipped_and_a_bom_is_dropped(docs):
    (docs / "bom.md").write_bytes("﻿café\n".encode())
    (docs / "latin1.txt").write_bytes("café\n".encode("latin-1"))
    (docs / "nul.txt").write_bytes(b"text\0more")
    (docs / "utf16.txt").write_text("hello", encoding="utf-16")
    found, skipped = walk(docs)
    assert ("bom.md", "café\n") in found
    assert skipped == [
        Skipped("latin1.txt", "not UTF-8 text"),
        Skipped("nul.txt", "binary"),
        Skipped("utf16.txt", "binary"),
    ]


def test_a_fifo_is_skipped_without_waiting_for_a_writer(docs):
    os.mkfifo(docs / "pipe.md")
    results = []
    thread = threading.Thread(target=lambda: results.append(walk(docs)), daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert results and results[0][1] == [Skipped("pipe.md", "not a regular file")]


def test_fifos_and_devices_are_never_opened(docs, monkeypatch):
    # Opening a FIFO would release a writer blocked on it.
    os.mkfifo(docs / "pipe.md")
    opened, real_open = [], os.open

    def recording_open(path, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    assert walk(docs)[1] == [Skipped("pipe.md", "not a regular file")]
    assert "pipe.md" not in opened and "b.md" in opened


def test_reads_stop_at_the_size_limit(docs, monkeypatch):
    sizes, real_open = [], open

    class Recording:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.file.close()

        def read(self, size=-1):
            sizes.append(size)
            return self.file.read(size)

    monkeypatch.setattr(index, "open", lambda *args: Recording(real_open(*args)), raising=False)
    assert len(walk(docs, max_size=100)[0]) == 3
    assert sizes == [101, 101, 101]


def test_names_that_cannot_be_shown_safely_are_skipped(docs):
    write(docs, "red\x1b[31m.md", "x\n")
    write(docs, "notes\u202etxt.md", "x\n")
    _, skipped = walk(docs)
    reason = "the name has control or format characters, or is not UTF-8"
    assert skipped == [Skipped("notes\u202etxt.md", reason), Skipped("red\x1b[31m.md", reason)]
    assert plain("notes/café 日本語.md")
    assert not any(plain(name) for name in ["a\nb.md", "a\udcff.md", "a\u2066b.md", "a\u200db.md"])


def test_unreadable_files_and_directories_are_listed(docs, monkeypatch):
    # Simulated, since file modes do not stop a test run as root.
    write(docs, "locked/x.md", "x\n")
    write(docs, "private.md", "x\n")
    real_access, real_open = os.access, os.open

    def access(path, mode, **kwargs):
        return path != "locked" and real_access(path, mode, **kwargs)

    def open_(path, flags, *args, **kwargs):
        if path == "private.md":
            raise PermissionError(13, "Permission denied")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "access", access)
    monkeypatch.setattr(os, "open", open_)
    found, skipped = walk(docs)
    assert [path for path, _ in found] == ["b.md", "a/y.MARKDOWN", "a/z.txt"]
    assert skipped == [
        Skipped("locked", "cannot be read: Permission denied"),
        Skipped("private.md", "cannot be read: Permission denied"),
    ]


def test_build_stores_each_passage_with_its_path_and_lines(docs, tmp_path):
    write(docs, "a/z.txt", "first\n\n# Second\nmore\n")
    target = tmp_path / "index.db"
    summary = build(docs, target, MAX_SIZE)
    assert (summary.files, summary.passages, summary.skipped) == (3, 4, [])
    assert rows(target) == [
        ("a/y.MARKDOWN", 1, 1, "y"),
        ("a/z.txt", 1, 1, "first"),
        ("a/z.txt", 3, 4, "# Second\nmore"),
        ("b.md", 1, 1, "# B"),
    ]
    # The index holds copies of the documents, so only its owner can read it.
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_indexing_again_replaces_everything(docs, tmp_path):
    target = tmp_path / "index.db"
    build(docs, target, MAX_SIZE)
    (docs / "b.md").unlink()
    write(docs, "new.md", "new\n")
    build(docs, target, MAX_SIZE)
    assert [path for path, *_ in rows(target)] == ["a/y.MARKDOWN", "a/z.txt", "new.md"]


@pytest.mark.parametrize("change", ["removed", "edited"])
def test_text_removed_from_the_folder_leaves_no_trace_in_the_index_file(docs, tmp_path, change):
    write(docs, "secret.md", "Rotate with zebracrossingword.\n")
    target = tmp_path / "index.db"
    build(docs, target, MAX_SIZE)
    assert b"zebracrossingword" in target.read_bytes()
    if change == "removed":
        (docs / "secret.md").unlink()
    else:
        write(docs, "secret.md", "Rotate with the new code.\n")
    build(docs, target, MAX_SIZE)
    assert b"zebracrossingword" not in target.read_bytes().lower()


@pytest.mark.parametrize("kind", ["empty", "text", "other database"])
def test_never_writes_to_a_file_that_is_not_an_index(docs, tmp_path, kind):
    target = tmp_path / "target"
    if kind == "other database":
        other = sqlite3.connect(target)
        other.execute("CREATE TABLE important (x)")
        other.commit()
        other.close()
    else:
        target.write_text("" if kind == "empty" else "my notes\n")
    before = target.read_bytes()
    with pytest.raises(InvalidIndex, match="is not a knowledgeflow index"):
        build(docs, target, MAX_SIZE)
    assert target.read_bytes() == before


def test_nothing_to_index_leaves_the_index_as_it_was(docs, tmp_path):
    target, empty = tmp_path / "index.db", tmp_path / "empty"
    write(empty, "blank.md", "\n\n")
    assert build(empty, target, MAX_SIZE).passages == 0
    assert not target.exists()
    build(docs, target, MAX_SIZE)
    before = rows(target)
    assert build(empty, target, MAX_SIZE).passages == 0
    assert rows(target) == before


@pytest.mark.parametrize("existing", [False, True])
def test_a_failed_run_leaves_the_index_as_it_was(docs, tmp_path, monkeypatch, existing):
    target = tmp_path / "index.db"
    if existing:
        build(docs, target, MAX_SIZE)
        before = rows(target)
        for name in ("a/y.MARKDOWN", "a/z.txt", "b.md"):
            write(docs, name, "changed\n")
    real_split, calls = index.split, []

    def failing_split(text):
        calls.append(text)
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real_split(text)

    monkeypatch.setattr(index, "split", failing_split)
    with pytest.raises(RuntimeError):
        build(docs, target, MAX_SIZE)
    if existing:
        assert rows(target) == before
    else:
        assert not target.exists()


def test_opening_explains_a_missing_foreign_or_newer_index(docs, tmp_path):
    with pytest.raises(InvalidIndex, match=r"no index at .*missing\.db; run `kflow index DIR`"):
        connect(tmp_path / "missing.db")
    with pytest.raises(InvalidIndex, match="is not a knowledgeflow index"):
        connect(docs / "b.md")
    target = tmp_path / "index.db"
    build(docs, target, MAX_SIZE)
    db = sqlite3.connect(target)
    db.execute("PRAGMA user_version = 99")
    db.close()
    before = target.read_bytes()
    for open_it in (connect, lambda path: build(docs, path, MAX_SIZE)):
        with pytest.raises(InvalidIndex, match="made by a newer version of kflow"):
            open_it(target)
    assert target.read_bytes() == before


def test_indexing_again_reads_only_new_and_changed_files(docs, tmp_path, monkeypatch):
    target, fresh = tmp_path / "index.db", tmp_path / "fresh.db"
    first = build(docs, target, MAX_SIZE)
    assert (first.files, first.read, first.removed) == (3, 3, 0)
    write(docs, "a/z.txt", "z, now longer\n")
    os.utime(docs / "b.md", ns=(10**18, 10**18))
    (docs / "a" / "y.MARKDOWN").unlink()
    write(docs, "new.md", "new\n")
    opened, real_open = [], os.open

    def recording_open(path, flags, *args, **kwargs):
        opened.append(str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_open)
    second = build(docs, target, MAX_SIZE)
    assert (second.files, second.passages, second.read, second.removed) == (3, 3, 3, 1)
    assert [name for name in opened if "." in name] == [str(target), "b.md", "new.md", "z.txt"]
    opened.clear()
    third = build(docs, target, MAX_SIZE)
    assert (third.files, third.passages, third.read, third.removed) == (3, 3, 0, 0)
    assert [name for name in opened if "." in name] == [str(target)]
    build(docs, fresh, MAX_SIZE)
    assert rows(target) == rows(fresh)


def test_a_file_that_is_now_skipped_is_removed(docs, tmp_path):
    target = tmp_path / "index.db"
    write(docs, "big.md", "x" * 200)
    assert build(docs, target, MAX_SIZE).files == 4
    summary = build(docs, target, 100)
    assert (summary.files, summary.read, summary.removed) == (3, 0, 1)
    assert summary.skipped == [Skipped("big.md", "larger than 100 bytes")]
    assert "big.md" not in [path for path, *_ in rows(target)]


def test_an_index_of_another_directory_or_an_older_version_is_rebuilt(docs, tmp_path):
    target, other = tmp_path / "index.db", tmp_path / "other"
    write(other, "other.md", "other\n")
    build(other.resolve(), target, MAX_SIZE)
    assert build(docs, target, MAX_SIZE).removed == 0
    assert [path for path, *_ in rows(target)] == ["a/y.MARKDOWN", "a/z.txt", "b.md"]
    # The layout of version 1, which had no files table.
    old = tmp_path / "old.db"
    db = sqlite3.connect(old)
    db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute(
        "CREATE VIRTUAL TABLE passages USING fts5(path UNINDEXED, first_line UNINDEXED, "
        "last_line UNINDEXED, text)"
    )
    db.execute("INSERT INTO passages VALUES ('gone.md', 1, 1, 'stale')")
    db.execute("INSERT INTO meta VALUES ('root', ?)", (str(docs),))
    db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
    db.execute("PRAGMA user_version = 1")
    db.commit()
    db.close()
    with pytest.raises(InvalidIndex, match="older version of kflow; run `kflow index DIR` again"):
        connect(old)
    assert build(docs, old, MAX_SIZE).read == 3
    assert rows(old) == rows(target)


@pytest.fixture
def db(tmp_path):
    root = tmp_path / "docs"
    write(
        root,
        "cache.md",
        "The cache keeps replies. Configure the cache size; deploys clear the cache.",
    )
    write(root, "deploy.md", "Deploy with make deploy. The deploy job runs the tests first.")
    write(root, "rollback.md", "To roll back a release, run make rollback.")
    write(root, "intro.md", "This project has a cache and a deploy job.")
    build(root, tmp_path / "index.db", MAX_SIZE)
    db = connect(tmp_path / "index.db")
    yield db
    db.close()


def test_the_best_match_comes_first(db):
    # "configured" finds "Configure": words are compared by their stem.
    found = search(db, words("How is the cache configured?"), 5)
    assert [p.source for p in found] == ["cache.md:1-1", "intro.md:1-1"]
    assert found[0].text.startswith("The cache keeps replies.")
    assert search(db, words("deploy"), 5)[0].path == "deploy.md"
    # A word few passages have counts for more than one that many have.
    assert search(db, words("cache rollback"), 5)[0].path == "rollback.md"
    assert len(search(db, words("cache deploy"), 2)) == 2


def test_a_passage_must_have_half_of_the_words_to_count(db):
    # Two of three words: "deploys" in cache.md counts as "deploy".
    found = search(db, words("cache deploy job"), 5)
    assert sorted(p.path for p in found) == ["cache.md", "deploy.md", "intro.md"]
    assert found[0].path == "intro.md"
    # Each passage has only one of the three words.
    assert search(db, words("cache tests rollback"), 5) == []
    assert search(db, words("kubernetes cache policy"), 5) == []
    # Three of eight words are enough.
    question = "cache deploy job kubernetes helm terraform ansible puppet"
    assert [p.path for p in search(db, words(question), 5)] == ["intro.md"]


def test_no_match_finds_nothing(db):
    assert search(db, words("kubernetes helm"), 5) == []
    assert search(db, [], 5) == []


@pytest.mark.parametrize(
    "change",
    [
        "CREATE VIEW extra AS SELECT 1",
        "CREATE TRIGGER extra AFTER INSERT ON meta BEGIN SELECT 1; END",
        "DROP TABLE meta; CREATE VIEW meta AS SELECT 'root' AS key, 'x' AS value",
        "DELETE FROM meta",
    ],
)
def test_an_index_with_views_triggers_or_no_root_is_refused(docs, tmp_path, change):
    target = tmp_path / "index.db"
    build(docs, target, MAX_SIZE)
    db = sqlite3.connect(target)
    db.executescript(change)
    db.close()
    with pytest.raises(InvalidIndex, match="is not a knowledgeflow index"):
        connect(target)


def test_passages_longer_than_kflow_writes_are_cut(docs, tmp_path):
    target = tmp_path / "index.db"
    build(docs, target, MAX_SIZE)
    db = sqlite3.connect(target)
    db.execute("INSERT INTO passages VALUES ('long.md', 1, 1, ?)", ("cache " * 10_000,))
    db.commit()
    db.close()
    db = connect(target)
    try:
        assert [len(p.text) for p in search(db, ["cache"], 5)] == [LIMIT]
    finally:
        db.close()


def test_the_index_is_opened_read_only_unless_asked(docs, tmp_path):
    target = tmp_path / "index.db"
    build(docs, target, MAX_SIZE)
    db = connect(target)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db.execute("CREATE TABLE probe (x)")
    finally:
        db.close()


@pytest.mark.parametrize(
    "question",
    [
        '"unbalanced',
        "cache AND NOT deploy",
        "NEAR(cache deploy)",
        "cache* -deploy ^rollback",
        "path:cache text:deploy",
        "{cache deploy}",
        "😀 日本語 ² x́",
        "cache " * 10_000,
    ],
)
def test_no_question_is_taken_for_query_syntax(db, question):
    assert all(passage.text for passage in search(db, words(question), 5))


def test_common_words_and_repeats_are_not_searched_for():
    assert words("How do I configure the Cache? What's the cache size?") == [
        "configure",
        "cache",
        "size",
    ]
    assert words("What is it? Tell me!") == []
    assert words("snake_case or CamelCase") == ["snake", "case", "camelcase"]
    assert len(words(" ".join(f"w{i}" for i in range(100)))) == MAX_TERMS
