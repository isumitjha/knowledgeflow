"""Find documents, split them into passages, and keep them in a SQLite full-text index."""

import os
import re
import sqlite3
import stat
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

EXTENSIONS = (".md", ".markdown", ".txt")
MAX_SIZE = 1024 * 1024
# A passage ends at the first blank line after TARGET characters, and never has more than LIMIT.
TARGET = 800
LIMIT = 1600
HEADING = re.compile(r"#{1,6}(?:\s|$)")
FENCE = re.compile(r" {0,3}(?:```|~~~)")
# Stored in the SQLite header, so kflow can tell its own index from any other file.
APPLICATION_ID = 0x6B666C77  # "kflw"
VERSION = 2
SCHEMA = {
    "meta": "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    "files": (
        "CREATE TABLE files (path TEXT PRIMARY KEY, size INTEGER NOT NULL, "
        "mtime_ns INTEGER NOT NULL, first_rowid INTEGER NOT NULL, last_rowid INTEGER NOT NULL)"
    ),
    "passages": (
        "CREATE VIRTUAL TABLE passages USING fts5(path UNINDEXED, first_line UNINDEXED, "
        "last_line UNINDEXED, text, tokenize = 'porter unicode61 remove_diacritics 2')"
    ),
}
WORD = re.compile(r"[^\W_]+")
MAX_TERMS = 32
# The best matches by BM25 that are checked for how many of the question's words they contain.
CANDIDATES = 100
# Words that almost every passage contains: searching for them would match everything.
STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before
    being below between both but by can could d did do does doing done down during each few for
    from further get gets got had has have having he her here hers herself him himself his how i
    if in into is it its itself just ll m me more most my myself no nor not now of off on once
    only or other our ours out over own please re s same she should so some such t tell than
    that the their theirs them then there these they this those through to too under until up
    use using ve very was we were what when where which while who whom why will with would you
    your yours
    """.split()  # noqa: SIM905 - easier to read and extend than a list of 130 strings
)


# A file's size and modification time in nanoseconds: while both stay the same, so does the file.
Stamp = tuple[int, int]


class InvalidIndex(Exception):
    pass


class Unreadable(Exception):
    """Why a file is left out of the index."""


@dataclass(frozen=True)
class Passage:
    path: str
    first_line: int
    last_line: int
    text: str

    @property
    def source(self) -> str:
        """How an answer cites this passage."""
        return f"{self.path}:{self.first_line}-{self.last_line}"


@dataclass(frozen=True)
class Skipped:
    path: str
    reason: str


@dataclass(frozen=True)
class Summary:
    files: int
    passages: int
    read: int
    removed: int
    skipped: list[Skipped]


def split(text: str) -> Iterator[tuple[int, int, str]]:
    """Split a document into passages of whole lines, as (first line, last line, text).

    Lines are numbered the way editors number them: only a newline ends a line. A Markdown
    heading outside a code block starts a new passage. A line longer than LIMIT is cut into
    passages of its own, which all carry that line's number.
    """
    lines: list[tuple[int, str]] = []
    size = 0
    fenced = False
    for number, line in enumerate(text.split("\n"), 1):
        line = line.removesuffix("\r")
        heading = not fenced and HEADING.match(line)
        if FENCE.match(line):
            fenced = not fenced
        if lines and (heading or size + len(line) > LIMIT or (size >= TARGET and not line.strip())):
            yield from trim(lines)
            lines, size = [], 0
        if len(line) > LIMIT:
            for start in range(0, len(line), LIMIT):
                if piece := line[start : start + LIMIT].strip():
                    yield number, number, piece
        else:
            lines.append((number, line))
            size += len(line) + 1
    yield from trim(lines)


def trim(lines: list[tuple[int, str]]) -> Iterator[tuple[int, int, str]]:
    """The lines as one passage without the blank lines around it, unless all are blank."""
    kept = [i for i, (_, line) in enumerate(lines) if line.strip()]
    if kept:
        first, last = kept[0], kept[-1]
        text = "\n".join(line for _, line in lines[first : last + 1])
        yield lines[first][0], lines[last][0], text


def plain(name: str) -> bool:
    """Whether a file name is valid UTF-8 without control or format characters.

    Such names are safe to store, show and send: they cannot carry terminal escape sequences or
    bidirectional controls.
    """
    return not any(unicodedata.category(char) in ("Cc", "Cf", "Cs") for char in name)


def load(name: str, directory: int, max_size: int, known: Stamp | None) -> tuple[Stamp, str | None]:
    """The stamp and the text of the file `name` in the open `directory`.

    The text is None when the stamp is `known`: the file has not changed, so it is not read.
    A symlink is never followed.
    """
    try:
        # Checked before opening, because opening a FIFO or a device can have side effects.
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if stat.S_ISLNK(info.st_mode):
            raise Unreadable("a symbolic link")
        if not stat.S_ISREG(info.st_mode):
            raise Unreadable("not a regular file")
        if info.st_size > max_size:
            raise Unreadable(f"larger than {max_size:,} bytes")
        if (info.st_size, info.st_mtime_ns) == known:
            return known, None
        # A symlink or FIFO put in its place after the check is neither followed nor waited on.
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with open(fd, "rb") as file:
            # The stamp of what is read: a change made after this gives the file a new one.
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise Unreadable("not a regular file")
            data = file.read(max_size + 1)
    except OSError as exc:
        raise Unreadable(f"cannot be read: {exc.strerror}") from None
    if len(data) > max_size:
        raise Unreadable(f"larger than {max_size:,} bytes")
    if b"\0" in data:
        raise Unreadable("binary")
    try:
        return (info.st_size, info.st_mtime_ns), data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise Unreadable("not UTF-8 text") from None


def documents(
    root: Path, max_size: int, skipped: list[Skipped], known: dict[str, Stamp]
) -> Iterator[tuple[str, Stamp, str | None]]:
    """(path relative to root, stamp, text) of each Markdown and text file under root.

    The text is None for a file whose stamp is the one in `known`: it is not read. A
    directory's files come in name order, before those of its subdirectories. Hidden files and
    directories are left out, and symlinks are never followed. Files and directories that
    cannot be indexed are added to `skipped`.
    """
    for top, directories, names, directory in os.fwalk(root, follow_symlinks=False):
        relative = Path(top).relative_to(root)
        kept = []
        for name in sorted(directories):
            if name.startswith("."):
                continue
            path = (relative / name).as_posix()
            try:
                info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISLNK(info.st_mode):
                skipped.append(Skipped(path, "a symbolic link"))
            elif not os.access(name, os.R_OK | os.X_OK, dir_fd=directory):
                skipped.append(Skipped(path, "cannot be read: Permission denied"))
            else:
                kept.append(name)
        directories[:] = kept
        for name in sorted(names):
            if name.startswith(".") or not name.lower().endswith(EXTENSIONS):
                continue
            path = (relative / name).as_posix()
            try:
                if not plain(path):
                    raise Unreadable("the name has control or format characters, or is not UTF-8")
                yield path, *load(name, directory, max_size, known.get(path))
            except Unreadable as exc:
                skipped.append(Skipped(path, str(exc)))


def connect(path: Path, mode: str = "ro") -> sqlite3.Connection:
    """Open an existing index, read-only ("ro") or for writing ("rw")."""
    if not path.exists():
        raise InvalidIndex(f"no index at {path}; run `kflow index DIR` first")
    try:
        db = sqlite3.connect(
            f"{path.absolute().as_uri()}?mode={mode}", uri=True, autocommit=False, timeout=5
        )
    except sqlite3.Error as exc:
        raise InvalidIndex(f"cannot open {path}: {exc}") from None
    try:
        (application,) = db.execute("PRAGMA application_id").fetchone()
        (version,) = db.execute("PRAGMA user_version").fetchone()
    except sqlite3.Error:  # not a database at all
        application, version = None, 0
    if application != APPLICATION_ID:
        db.close()
        raise InvalidIndex(f"{path} is not a knowledgeflow index")
    if version > VERSION:
        db.close()
        raise InvalidIndex(f"{path} was made by a newer version of kflow")
    if version < VERSION and mode == "ro":
        db.close()
        raise InvalidIndex(
            f"{path} was made by an older version of kflow; run `kflow index DIR` again"
        )
    # An older index is only ever opened to be rebuilt.
    if version == VERSION and not valid(db):
        db.close()
        raise InvalidIndex(f"{path} is not a knowledgeflow index")
    return db


def valid(db: sqlite3.Connection) -> bool:
    """Whether the index has kflow's tables, a root, and no views or triggers.

    An index file can come from elsewhere, such as a cloned repository, and a view or trigger
    in it could run any query when kflow reads it.
    """
    names = ", ".join("?" * len(SCHEMA))
    rows = db.execute(
        "SELECT name, sql FROM sqlite_schema "
        f"WHERE type IN ('view', 'trigger') OR name IN ({names})",
        tuple(SCHEMA),
    )
    return dict(rows.fetchall()) == SCHEMA and root_of(db) is not None


def writable(path: Path) -> tuple[sqlite3.Connection, bool]:
    """The index at `path` opened for writing, and whether its file was created for it.

    A new file is readable only by its owner, since it holds copies of the documents. An
    existing file must be an index: kflow never writes to any other file.
    """
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    except FileExistsError:
        db, created = connect(path, "rw"), False
    except OSError as exc:
        raise InvalidIndex(f"cannot create {path}: {exc.strerror}") from None
    else:
        db, created = sqlite3.connect(path, autocommit=False, timeout=5), True
    # Deleted text is overwritten, so a document removed from the folder leaves no trace.
    db.execute("PRAGMA secure_delete = ON")
    return db, created


def stamps(db: sqlite3.Connection, root: Path) -> dict[str, Stamp]:
    """The stamp of each file in the index, as of the last run.

    A new index, one made by an older version and one built from another directory are
    emptied and get the current tables first, so that every file is read.
    """
    (version,) = db.execute("PRAGMA user_version").fetchone()
    if version == VERSION and root_of(db) == str(root):
        rows = db.execute("SELECT path, size, mtime_ns FROM files")
        return {path: (size, mtime_ns) for path, size, mtime_ns in rows}
    for table in ("meta", "files", "passages"):
        db.execute(f"DROP TABLE IF EXISTS {table}")
    for statement in SCHEMA.values():
        db.execute(statement)
    return {}


def forget(db: sqlite3.Connection, path: str) -> bool:
    """Remove a file and its passages from the index; whether it was in it."""
    row = db.execute("SELECT first_rowid, last_rowid FROM files WHERE path = ?", (path,))
    if rowids := row.fetchone():
        db.execute("DELETE FROM passages WHERE rowid BETWEEN ? AND ?", rowids)
        db.execute("DELETE FROM files WHERE path = ?", (path,))
    return rowids is not None


def build(root: Path, index: Path, max_size: int) -> Summary:
    """Bring `index` up to date with the documents under `root`, in one transaction.

    Only new files and files whose stamp changed are read; files that are gone, or are now
    skipped, are removed. When nothing is indexed or the run fails, an existing index keeps
    its contents and a new index file is removed again.
    """
    skipped: list[Skipped] = []
    db, created = writable(index)
    committed = False
    try:
        known = stamps(db, root)
        # A file's passages get consecutive rowids, so that they can be deleted as one range.
        (rowid,) = db.execute("SELECT coalesce(max(last_rowid), 0) + 1 FROM files").fetchone()
        seen, read, deleted = set(), 0, False
        for path, (size, mtime_ns), text in documents(root, max_size, skipped, known):
            seen.add(path)
            if text is None:
                continue
            read += 1
            deleted |= forget(db, path)
            rows = [(rowid + i, path, *passage) for i, passage in enumerate(split(text))]
            db.executemany(
                "INSERT INTO passages (rowid, path, first_line, last_line, text) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            db.execute(
                "INSERT INTO files VALUES (?, ?, ?, ?, ?)",
                (path, size, mtime_ns, rowid, rowid + len(rows) - 1),
            )
            rowid += len(rows)
        removed = known.keys() - seen
        for path in removed:
            deleted |= forget(db, path)
        if deleted:
            # FTS5 records a deletion as a new entry and keeps the old one until its segments
            # are merged. Merging them now leaves no trace of the removed text in the file.
            db.execute("INSERT INTO passages (passages) VALUES ('optimize')")
        files, passages = db.execute(
            "SELECT count(*), coalesce(sum(last_rowid - first_rowid + 1), 0) FROM files"
        ).fetchone()
        if passages:
            db.execute("INSERT OR REPLACE INTO meta VALUES ('root', ?)", (str(root),))
            db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
            db.execute(f"PRAGMA user_version = {VERSION}")
            db.commit()
            committed = True
    finally:
        db.close()
        if created and not committed:
            index.unlink(missing_ok=True)
    return Summary(files, passages, read, len(removed), skipped)


def words(question: str) -> list[str]:
    """The words of a question worth searching for: no common words and no repeats."""
    found = dict.fromkeys(word.casefold() for word in WORD.findall(question))
    return [word for word in found if word not in STOPWORDS][:MAX_TERMS]


def required(terms: list[str]) -> int:
    """How many of the terms a passage must contain to be relevant: half, at least one, at most 3.

    A long question has many words that a relevant passage does not need to repeat.
    """
    return min((len(terms) + 1) // 2, 3)


def search(db: sqlite3.Connection, terms: list[str], limit: int) -> list[Passage]:
    """The `limit` best passages (BM25) among those that contain enough of the terms."""
    if not terms:
        return []
    # Each term is quoted, so no word in a question is taken for FTS5 query syntax.
    quoted = [f'"{term}"' for term in terms]
    # substr: an index from elsewhere could hold longer passages than kflow writes.
    rows = db.execute(
        "SELECT rowid, path, first_line, last_line, substr(text, 1, ?) FROM passages "
        "WHERE passages MATCH ? ORDER BY bm25(passages), path, first_line LIMIT ?",
        (LIMIT, " OR ".join(quoted), CANDIDATES),
    ).fetchall()
    if not rows:
        return []
    # How many of the terms each candidate contains, matched the way FTS5 matches them.
    found: Counter[int] = Counter()
    rowids = [row[0] for row in rows]
    marks = ", ".join("?" * len(rowids))
    query = f"SELECT rowid FROM passages WHERE passages MATCH ? AND rowid IN ({marks})"
    for term in quoted:
        found.update(rowid for (rowid,) in db.execute(query, (term, *rowids)))
    return [Passage(*row[1:]) for row in rows if found[row[0]] >= required(terms)][:limit]


def root_of(db: sqlite3.Connection) -> str | None:
    """The directory the index was built from; passage paths are relative to it."""
    row = db.execute("SELECT value FROM meta WHERE key = 'root'").fetchone()
    return row[0] if row else None
