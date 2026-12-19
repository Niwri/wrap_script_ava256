"""One landmark file per Ava-256 capture instead of one JSON per (landmark group, frame).

Layout: <landmark_root>/<capture>/landmarks.jsonl, one JSON object per line:

    {"frame_id": "029693", "group": "chin", "payload": {...}}     # payload = exactly what <group>_<frame>.json held
    {"frame_id": "029693", "group": "chin", "deleted": true}      # tombstone ("group": null drops every group of the frame)

The file is append-only (writers hold an flock on it for the duration of one append), the last record for a
(frame, group) wins, and a torn final line is ignored, so concurrent propagation / patch jobs are safe and a frame's
groups land together. compact() rewrites it without superseded records. neutral_frame.json and ear_tops.json stay
separate files.

Readers look in the pack first and fall back to a loose <group>_<frame>.json, so a half-migrated tree (see
pack_ava256_landmarks.py) and code that has not been updated yet both stay valid. Writes only ever go to the pack.
Parsed packs are cached per process and refreshed from the byte offset already read, so per-frame loops do not
re-parse the file.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import threading
from pathlib import Path

PACK_NAME = "landmarks.jsonl"
_LOOSE_RE = re.compile(r"^(?P<group>[A-Za-z_]+?)_(?P<frame>\d+)\.json$")
_NOT_GROUPS = {"neutral_frame", "ear_tops"}

_cache: dict[str, dict] = {}
_cache_lock = threading.Lock()
MAX_CACHED_PACKS = 4  # a parsed pack is ~10x its file size in memory; keep only the most recently used captures


def loose_name(group: str, frame_id: str) -> str:
    return f"{group}_{frame_id}.json"


def split_loose_name(name: str) -> tuple[str, str] | None:
    """(group, frame_id) of a loose <group>_<frame>.json file name, else None."""
    m = _LOOSE_RE.match(name)
    if not m or m.group("group") in _NOT_GROUPS:
        return None
    return m.group("group"), m.group("frame")


def _apply(frames: dict[str, dict[str, dict]], rec: dict) -> None:
    frame, group = str(rec["frame_id"]), rec.get("group")
    if rec.get("deleted"):
        if group is None:
            frames.pop(frame, None)
        else:
            frames.get(frame, {}).pop(group, None)
            if frame in frames and not frames[frame]:
                del frames[frame]
        return
    frames.setdefault(frame, {})[group] = rec["payload"]


def _read_pack(path: Path) -> dict[str, dict[str, dict]]:
    """{frame_id: {group: payload}} from the pack (cached; only bytes appended since the last read are parsed)."""
    key = str(path)
    try:
        st = path.stat()
    except OSError:
        return {}
    with _cache_lock:
        state = _cache.get(key)
        if state is None or state["ino"] != st.st_ino or st.st_size < state["offset"]:
            state = {"ino": st.st_ino, "offset": 0, "frames": {}}
            _cache[key] = state
        _cache[key] = _cache.pop(key)  # most recently used goes last
        while len(_cache) > MAX_CACHED_PACKS:
            del _cache[next(iter(_cache))]
        if st.st_size > state["offset"]:
            with open(path, "rb") as f:
                f.seek(state["offset"])
                data = f.read(st.st_size - state["offset"])
            end = data.rfind(b"\n") + 1  # a torn last line is picked up on a later read
            for line in data[:end].splitlines():
                if not line.strip():
                    continue
                try:
                    _apply(state["frames"], json.loads(line))
                except (ValueError, KeyError):
                    continue
            state["offset"] += end
        return state["frames"]


class LandmarkStore:
    def __init__(self, landmark_root, capture_id: str):
        self.dir = Path(landmark_root) / capture_id
        self.pack_path = self.dir / PACK_NAME

    # -- reading -----------------------------------------------------------------

    def _loose(self) -> dict[str, dict[str, Path]]:
        """{frame_id: {group: path}} of loose group files still on disk (empty once a capture is packed)."""
        out: dict[str, dict[str, Path]] = {}
        try:
            with os.scandir(self.dir) as it:
                for e in it:
                    parts = split_loose_name(e.name)
                    if parts:
                        out.setdefault(parts[1], {})[parts[0]] = Path(e.path)
        except OSError:
            pass
        return out

    def frame_ids(self, group: str | None = None) -> list[str]:
        """Sorted frame ids that have any landmark record (or one for `group`), packed or loose."""
        frames = {f for f, g in _read_pack(self.pack_path).items() if group is None or group in g}
        for f, g in self._loose().items():
            if group is None or group in g:
                frames.add(f)
        return sorted(frames)

    def has_frame(self, frame_id: str) -> bool:
        if _read_pack(self.pack_path).get(frame_id):
            return True
        return next(self.dir.glob(f"*_{frame_id}.json"), None) is not None if self.dir.is_dir() else False

    def groups(self, frame_id: str) -> dict[str, dict]:
        """{group: payload} for one frame, ordered by group name (the order sorted(glob('*_<frame>.json')) gave)."""
        out = dict(_read_pack(self.pack_path).get(frame_id, {}))
        if self.dir.is_dir():
            for path in self.dir.glob(f"*_{frame_id}.json"):
                parts = split_loose_name(path.name)
                if not parts or parts[0] in out:
                    continue
                try:
                    out[parts[0]] = json.loads(path.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    continue
        return dict(sorted(out.items()))

    def get(self, frame_id: str, group: str) -> dict | None:
        payload = _read_pack(self.pack_path).get(frame_id, {}).get(group)
        if payload is not None:
            return payload
        try:
            return json.loads((self.dir / loose_name(group, frame_id)).read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None

    def frame_points(self, frame_id: str) -> list[dict]:
        """Every group's points for the frame, flattened (each point carries its own "index")."""
        points: list[dict] = []
        for payload in self.groups(frame_id).values():
            points.extend(payload.get("points", []))
        return points

    # -- writing -----------------------------------------------------------------

    def _append(self, records: list[dict]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        blob = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records).encode("utf-8")
        while True:
            with open(self.pack_path, "ab") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                try:
                    # compact() may have replaced the file while this append waited for the lock: retry on the new one
                    if os.fstat(f.fileno()).st_ino != os.stat(self.pack_path).st_ino:
                        continue
                    if os.fstat(f.fileno()).st_size:
                        with open(self.pack_path, "rb") as r:
                            r.seek(-1, os.SEEK_END)
                            if r.read(1) != b"\n":
                                blob = b"\n" + blob  # a killed writer left a torn last line: don't glue this record onto it
                    f.write(blob)
                    f.flush()
                    os.fsync(f.fileno())
                    return
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)

    def put_frame(self, frame_id: str, payloads: dict[str, dict]) -> None:
        """Record every group's payload of one frame in a single locked append."""
        if payloads:
            self._append([{"frame_id": frame_id, "group": g, "payload": p} for g, p in payloads.items()])

    def put(self, frame_id: str, group: str, payload: dict) -> None:
        self.put_frame(frame_id, {group: payload})

    def delete(self, frame_id: str, group: str | None = None) -> None:
        """Drop one group (or the whole frame) from the pack; a loose copy of it is removed too."""
        self._append([{"frame_id": frame_id, "group": group, "deleted": True}])
        if self.dir.is_dir():
            for path in self.dir.glob(f"*_{frame_id}.json"):
                parts = split_loose_name(path.name)
                if parts and (group is None or parts[0] == group):
                    path.unlink(missing_ok=True)

    def compact(self) -> int:
        """Rewrite the pack without superseded / deleted records; returns the number of records kept."""
        if not self.pack_path.exists():
            return 0
        with open(self.pack_path, "ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                frames = _read_pack(self.pack_path)
                tmp = self.pack_path.with_name(PACK_NAME + ".tmp")
                n = 0
                with open(tmp, "w", encoding="utf-8") as out:
                    for frame in sorted(frames):
                        for group, payload in sorted(frames[frame].items()):
                            out.write(json.dumps({"frame_id": frame, "group": group, "payload": payload}, separators=(",", ":")) + "\n")
                            n += 1
                    out.flush()
                    os.fsync(out.fileno())
                tmp.replace(self.pack_path)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        return n
