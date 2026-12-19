#!/usr/bin/env python3
"""Packs each capture's loose <group>_<frame>.json landmark files into the capture's single landmarks.jsonl
(landmark_store.py) to get back under the cluster's file-count quota.

Per capture: every loose group file is read and appended to the pack (a record already in the pack is left alone),
the pack is then re-read from disk, and a loose file is deleted ONLY when the pack holds exactly the same payload
for that (frame, group). Unreadable files and files whose pack record differs are kept and reported. A capture that
another propagation run holds (.propagation.lock) is skipped. Safe to interrupt and re-run; readers fall back to
loose files, so a half-packed tree stays valid. neutral_frame.json / ear_tops.json are never touched.

Usage:
    python3 pack_ava256_landmarks.py [--root /scratch/niwri/landmarks_ava-256] [--captures C1 C2 ...]
                                     [--workers 8] [--dry-run] [--keep-loose]
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import landmark_store as ls  # noqa: E402


def pack_capture(root: Path, capture_id: str, dry_run: bool, keep_loose: bool) -> dict:
    cap_dir = root / capture_id
    res = {"capture": capture_id, "loose": 0, "appended": 0, "deleted": 0, "unreadable": 0, "conflicts": 0, "skipped": ""}
    loose: dict[tuple[str, str], Path] = {}
    with os.scandir(cap_dir) as it:
        for e in it:
            parts = ls.split_loose_name(e.name)
            if parts:
                loose[(parts[1], parts[0])] = Path(e.path)  # (frame, group)
    res["loose"] = len(loose)
    if not loose:
        return res
    lock_path = cap_dir / ".propagation.lock"
    lock_file = open(lock_path, "a")
    try:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            res["skipped"] = "propagation lock held"
            return res
        store = ls.LandmarkStore(root, capture_id)
        ls._cache.pop(str(store.pack_path), None)
        packed = ls._read_pack(store.pack_path)
        payloads: dict[tuple[str, str], dict] = {}
        for key, path in loose.items():
            try:
                payloads[key] = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                res["unreadable"] += 1
        to_append = {k: p for k, p in payloads.items() if k[1] not in packed.get(k[0], {})}
        res["appended"] = len(to_append)
        if dry_run:
            return res
        by_frame: dict[str, dict[str, dict]] = {}
        for (frame, group), p in sorted(to_append.items()):
            by_frame.setdefault(frame, {})[group] = p
        batch: list[dict] = []
        for frame, groups in by_frame.items():
            batch += [{"frame_id": frame, "group": g, "payload": p} for g, p in groups.items()]
            if len(batch) >= 2000:
                store._append(batch)
                batch = []
        if batch:
            store._append(batch)
        # verify against what is actually on disk, not the in-process copy
        ls._cache.pop(str(store.pack_path), None)
        on_disk = ls._read_pack(store.pack_path)
        for (frame, group), payload in payloads.items():
            if on_disk.get(frame, {}).get(group) != payload:
                res["conflicts"] += 1
                continue
            if not keep_loose:
                loose[(frame, group)].unlink()
                res["deleted"] += 1
        return res
    finally:
        ls._cache.pop(str(cap_dir / ls.PACK_NAME), None)  # don't keep every capture's parsed pack in memory
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("/scratch/niwri/landmarks_ava-256"))
    ap.add_argument("--captures", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-loose", action="store_true", help="write the packs but delete nothing")
    args = ap.parse_args()
    captures = args.captures or sorted(p.name for p in args.root.iterdir() if p.is_dir() and "--" in p.name)
    totals = {"loose": 0, "appended": 0, "deleted": 0, "unreadable": 0, "conflicts": 0}
    problems = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(pack_capture, args.root, c, args.dry_run, args.keep_loose): c for c in captures}
        for n, fut in enumerate(as_completed(futures), 1):
            c = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # keep going; the capture's loose files are untouched past the failed step
                problems.append(f"{c}: {exc!r}")
                print(f"FAIL {c}: {exc!r}", flush=True)
                continue
            for k in totals:
                totals[k] += r[k]
            if r["skipped"] or r["unreadable"] or r["conflicts"]:
                problems.append(f"{c}: {r}")
            print(f"[{n}/{len(captures)}] {c}: loose={r['loose']} appended={r['appended']} deleted={r['deleted']}"
                  + (f" SKIPPED ({r['skipped']})" if r["skipped"] else "")
                  + (f" unreadable={r['unreadable']}" if r["unreadable"] else "")
                  + (f" conflicts={r['conflicts']}" if r["conflicts"] else ""), flush=True)
    print(("DRY RUN " if args.dry_run else "") + f"totals: {totals}; {len(problems)} capture(s) need a look")
    for p in problems:
        print("  ", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
