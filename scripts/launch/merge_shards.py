# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Merge problem-sharded runs back into one run directory.

`make_runs.py --shards N` (i.e. `run_eval.py --problem_shard i/N`) writes each
shard to its own directory, `<core>_shard{i}of{N}<suffix>` (the shard tag is an
infix; see naming.py). Once all N shards have finished, this concatenates their
raw.jsonl into the directory an unsharded run would use, `<core><suffix>`, and
recomputes summary.json over all problems with run_eval.aggregate.

    python scripts/launch/merge_shards.py <any one shard directory>

The shards must all be present and finished (summary.json written), cover
disjoint problems, and share a config.json except for problem_shard.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from run_eval import aggregate  # noqa: E402

SHARD_RE = re.compile(r"^(?P<core>.+)_shard(?P<i>\d+)of(?P<n>\d+)(?P<suffix>.*)$")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shard_dir", type=Path, help="any one of the shard directories")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing summary.json in the merged directory")
    args = ap.parse_args()

    shard_dir = args.shard_dir.resolve()
    m = SHARD_RE.match(shard_dir.name)
    if not m:
        raise SystemExit(f"{shard_dir.name!r} is not a shard directory (no _shard<i>of<N> tag)")
    core, n, suffix = m["core"], int(m["n"]), m["suffix"]
    shards = [shard_dir.parent / f"{core}_shard{i}of{n}{suffix}" for i in range(n)]

    missing = [s.name for s in shards if not (s / "summary.json").exists()]
    if missing:
        raise SystemExit(f"{len(missing)}/{n} shard(s) missing or unfinished: {missing}")

    configs = [json.load(open(s / "config.json")) for s in shards]
    base = {k: v for k, v in configs[0].items() if k != "problem_shard"}
    for s, c in zip(shards, configs):
        diffs = sorted(k for k in set(base) | set(c)
                       if k != "problem_shard" and base.get(k) != c.get(k))
        if diffs:
            raise SystemExit(f"{s.name} ran with a different config: {diffs}")

    records, seen = [], set()
    for s in shards:
        recs = [json.loads(line) for line in open(s / "raw.jsonl")]
        pids = {r["problem_idx"] for r in recs}
        if pids & seen:
            raise SystemExit(f"{s.name} overlaps another shard on problems {sorted(pids & seen)[:5]}")
        seen |= pids
        records += recs
    records.sort(key=lambda r: (r["problem_idx"], r["turn"]))

    summaries = [json.load(open(s / "summary.json")) for s in shards]
    summary = aggregate(records, base["k"], base["mode"])
    for key in ("model", "model_path", "eval", "temp", "enable_thinking"):
        summary[key] = summaries[0].get(key)
    summary["wall_time_s"] = max(x.get("wall_time_s", 0.0) for x in summaries)  # shards ran in parallel
    summary["gen_time_s"] = sum(x.get("gen_time_s", 0.0) for x in summaries)
    summary["merged_from_shards"] = [s.name for s in shards]

    out = shard_dir.parent / f"{core}{suffix}"
    if (out / "summary.json").exists() and not args.force:
        raise SystemExit(f"{out} already has a summary.json; pass --force to overwrite")
    out.mkdir(exist_ok=True)
    with open(out / "raw.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(out / "config.json", "w") as f:
        json.dump({**base, "problem_shard": "1/1", "merged_from_shards": n}, f, indent=2)

    print(f"[merge_shards] {n} shards, {summary['n_problems']} problems, "
          f"{len(records)} records -> {out}")
    print(f"[merge_shards] pass@{base['k']}={summary['pass_at_k']:.3f}")


if __name__ == "__main__":
    main()
