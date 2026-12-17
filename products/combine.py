from __future__ import annotations

import argparse
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from DataPipeline.vocabulary import EXPERIMENTS, INSTRUMENTS, LEGS
from DataPipeline.settings import CRUISE as DEFAULT_CRUISE
from DataPipeline.settings import INTERVALS, ONLY_EXPERIMENTS, ONLY_INSTRUMENTS, PROCESSED_ROOT
from DataPipeline.ingest.preprocessing import TIME_FORMAT, to_utc

# ---- Paths ----
PROCESSED_DATA_ROOT = Path(PROCESSED_ROOT)

def resolve_cruise(cruise: str | None = None) -> str:
    return cruise or DEFAULT_CRUISE


def base_path(cruise: str | None = None) -> Path:
    return PROCESSED_DATA_ROOT / resolve_cruise(cruise)


def combined_output_root(cruise: str | None = None) -> Path:
    return base_path(cruise) / "combined_files"


def combined_output_folder(interval: str, cruise: str | None = None) -> Path:
    """One subfolder per interval, e.g. combined_files/5min/."""
    return combined_output_root(cruise) / interval


def exp_folder_path(leg: str, experiment: str, cruise: str | None = None) -> Path:
    return base_path(cruise) / f"LEG{leg}" / experiment


def target_end(interval: str) -> str:
    return f"_{interval}.csv"


def extract_instrument(filename: str, leg: str, experiment: str, interval: str, cruise: str | None = None) -> str | None:
    """
    Accept:
      {cruise}_LEG{leg}_{experiment}_{instrument}_..._{interval}.csv
      {cruise}_LEG{leg}_{experiment}_{instrument}_{interval}.csv
    Instrument is detected by matching the known instrument list for that experiment.
    """
    prefix = f"{resolve_cruise(cruise)}_LEG{leg}_{experiment}_"
    end = target_end(interval)
    if not filename.startswith(prefix) or not filename.endswith(end):
        return None

    middle = filename[len(prefix) : -len(end)]  # starts with instrument, then maybe "_stuff"
    for inst in sorted(INSTRUMENTS.get(experiment, []), key=len, reverse=True):
        if middle == inst or middle.startswith(inst + "_"):
            return inst
    return None


def iter_files_for_experiment(experiment: str, interval: str, cruise: str | None = None) -> Iterable[Tuple[str, Path]]:
    """Yield (leg, filepath) for all files of a given interval across all legs for one experiment."""
    end = target_end(interval)
    selected_cruise = resolve_cruise(cruise)
    for leg in LEGS:
        in_dir = exp_folder_path(leg, experiment, cruise=cruise)
        if not in_dir.exists():
            continue
        # Only files for this leg+experiment that end with the interval suffix
        yield from ((leg, p) for p in in_dir.glob(f"{selected_cruise}_LEG{leg}_{experiment}_*{end}"))


CHUNK_ROWS = 500_000
NO_TIME_BUCKET = "no_time"
# Full-resolution combined files are split into numbered parts of at most this
# size ({stem}_1.csv, {stem}_2.csv, ...); other intervals stay one file.
CLEANED_MAX_PART_BYTES = 5_000_000_000
SPLIT_INTERVALS = ("cleaned",)


def combine_and_sort(
    files_with_leg: List[Tuple[str, Path]],
    out_stem: Path,
    time_col: str = "time",
    max_part_bytes: int | None = None,
) -> List[Path]:
    """
    Concatenate the leg files sorted on time into {out_stem}.csv, or into
    {out_stem}_1.csv, _2.csv, ... of at most max_part_bytes each when it is
    set (every part has the header). Returns the written files ([] if no data).

    Never holds the whole cruise in memory: full-resolution files run to tens
    of GB (SXN23 at 10 Hz is ~18 GB of CSV and got the process OOM-killed).
    Pass 1 streams every file in chunks into per-month bucket files on local
    disk; pass 2 loads, sorts and writes one month at a time. Legs can't just
    be stacked because a leg's files may hold rows outside its window (legs
    overlap). Buckets are filled in file order and sorted stably, so the
    result matches a stable sort of all rows at once. Columns empty in every
    file are dropped.
    """
    # Column union (header-only reads), in first-seen order
    columns: List[str] = []
    for _, f in files_with_leg:
        columns += [c for c in pd.read_csv(f, nrows=0).columns if c not in columns]
    columns += ["__leg", "__source_file"]
    has_time = time_col in columns
    if not has_time:
        print(f"Warning: no '{time_col}' column found; leaving unsorted.")

    non_empty: set = set()
    buckets: Dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="combine_") as tmp:
        for leg, f in files_with_leg:
            for chunk in pd.read_csv(f, chunksize=CHUNK_ROWS, low_memory=False):
                if chunk.empty:
                    continue
                non_empty.update(chunk.columns[chunk.notna().any()])
                chunk["__leg"] = leg
                chunk["__source_file"] = f.name
                chunk = chunk.reindex(columns=columns)
                if has_time:
                    # Canonical time format (leg files written before it was
                    # introduced may use another one)
                    t = to_utc(chunk[time_col])
                    chunk[time_col] = t.dt.strftime(TIME_FORMAT)
                    keys = t.dt.strftime("%Y-%m").fillna(NO_TIME_BUCKET)
                else:
                    keys = pd.Series(NO_TIME_BUCKET, index=chunk.index)
                for key, part in chunk.groupby(keys, sort=False):
                    path = buckets.setdefault(key, Path(tmp) / f"{key}.csv")
                    part.to_csv(path, mode="a", header=not path.exists(), index=False)

        if not buckets:
            return []

        keep = [c for c in columns if c in non_empty or c in ("__leg", "__source_file")]
        header = pd.DataFrame(columns=keep).to_csv(index=False).encode()
        # Written as .part files, renamed only once everything succeeded
        written: List[Path] = []
        out = None
        size = 0

        def next_part():
            nonlocal out, size
            if out is not None:
                out.close()
            name = f"{out_stem.name}_{len(written) + 1}.csv" if max_part_bytes else f"{out_stem.name}.csv"
            written.append(out_stem.with_name(name))
            out = open(written[-1].with_name(name + ".part"), "wb")
            out.write(header)
            size = len(header)

        try:
            next_part()
            # Months in order, rows without a parseable time last (as sort_values does)
            for key in sorted(k for k in buckets if k != NO_TIME_BUCKET) + [k for k in buckets if k == NO_TIME_BUCKET]:
                df = pd.read_csv(buckets[key], low_memory=False)[keep]
                if has_time and key != NO_TIME_BUCKET:
                    df = df.iloc[to_utc(df[time_col]).argsort(kind="mergesort")]
                for start in range(0, len(df), CHUNK_ROWS // 5):
                    data = df.iloc[start : start + CHUNK_ROWS // 5].to_csv(index=False, header=False).encode()
                    if max_part_bytes and size > len(header) and size + len(data) > max_part_bytes:
                        next_part()
                    out.write(data)
                    size += len(data)
                del df
        finally:
            out.close()

    # Replace the previous output (single file or any numbered parts)
    for old in out_stem.parent.glob(f"{out_stem.name}*.csv"):
        if re.fullmatch(re.escape(out_stem.name) + r"(_\d+)?\.csv", old.name):
            old.unlink()
    for path in written:
        path.with_name(path.name + ".part").replace(path)
    return written


def combine_one_experiment_instrument(experiment: str, instrument: str, interval: str, cruise: str | None = None) -> List[Path]:
    """
    Create ONE combined file across ALL legs for a given (experiment, instrument, interval),
    using only files that end with _{interval}.csv (with any middle tokens allowed).
    Intervals in SPLIT_INTERVALS are written as numbered parts of at most
    CLEANED_MAX_PART_BYTES instead ({...}_COMBINED_1.csv, _2.csv, ...).
    """
    out_folder = combined_output_folder(interval, cruise=cruise)
    out_folder.mkdir(parents=True, exist_ok=True)

    matched: List[Tuple[str, Path]] = []
    for leg, path in iter_files_for_experiment(experiment, interval, cruise=cruise):
        inst = extract_instrument(path.name, leg, experiment, interval, cruise=cruise)
        if inst == instrument:
            matched.append((leg, path))

    if not matched:
        return []

    out_stem = out_folder / f"{resolve_cruise(cruise)}_{experiment}_{instrument}_{interval}_COMBINED"
    max_bytes = CLEANED_MAX_PART_BYTES if interval in SPLIT_INTERVALS else None
    return combine_and_sort(matched, out_stem, time_col="time", max_part_bytes=max_bytes)


def ensure_outdir(interval: str, cruise: str | None = None) -> None:
    out_folder = combined_output_folder(interval, cruise=cruise)
    out_folder.mkdir(parents=True, exist_ok=True)
    if not out_folder.is_dir():
        raise RuntimeError(f"Output folder is not a directory: {out_folder}")


def combine_all_experiments_instruments_for_interval(
    interval: str,
    cruise: str | None = None,
    only_experiments: List[str] | None = None,
    only_instruments: List[str] | None = None,
) -> Dict[Tuple[str, str], List[Path]]:
    """Write ONE file (or numbered parts) per (experiment, instrument) for a given interval, across the whole cruise."""
    ensure_outdir(interval, cruise=cruise)
    outputs: Dict[Tuple[str, str], List[Path]] = {}

    experiments = EXPERIMENTS
    if only_experiments is not None:
        experiments = [e for e in experiments if e in only_experiments]

    for experiment in experiments:
        instruments = INSTRUMENTS.get(experiment, [])
        if only_instruments is not None:
            instruments = [i for i in instruments if i in only_instruments]

        for instrument in instruments:
            print(f"[{interval}] Combining {experiment} - {instrument}")
            out = combine_one_experiment_instrument(experiment, instrument, interval, cruise=cruise)
            if out:
                outputs[(experiment, instrument)] = out
                if len(out) > 1:
                    print(f"    split into {len(out)} parts of <= {CLEANED_MAX_PART_BYTES / 1e9:g} GB")
    return outputs


def combine_all_intervals(
    intervals: Iterable[str] | None = None,
    cruise: str | None = None,
    only_experiments: List[str] | None = None,
    only_instruments: List[str] | None = None,
) -> Dict[str, Dict[Tuple[str, str], List[Path]]]:
    """Run the full combine process for every interval in INTERVALS."""
    selected_intervals = list(intervals or INTERVALS)
    all_outputs: Dict[str, Dict[Tuple[str, str], List[Path]]] = {}
    for interval in selected_intervals:
        print(f"=== Combining files: {interval} ===")
        outputs = combine_all_experiments_instruments_for_interval(
            interval,
            cruise=cruise,
            only_experiments=only_experiments,
            only_instruments=only_instruments,
        )
        all_outputs[interval] = outputs
        print(f"Wrote {sum(len(v) for v in outputs.values())} combined file(s) to: {combined_output_folder(interval, cruise=cruise)}")
    return all_outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combine processed files for a cruise.")
    parser.add_argument("--cruise", default=None, help="Cruise folder name under processed_data. Defaults to settings.CRUISE.")
    parser.add_argument("--intervals", nargs="+", default=None, help="Intervals to process. Defaults to all supported intervals.")
    parser.add_argument("--only-experiments", nargs="+", default=ONLY_EXPERIMENTS, help="Filter to specific experiment names.")
    parser.add_argument("--only-instruments", nargs="+", default=ONLY_INSTRUMENTS, help="Filter to specific instrument names.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    start = time.time()
    all_outputs = combine_all_intervals(
        intervals=args.intervals,
        cruise=args.cruise,
        only_experiments=args.only_experiments,
        only_instruments=args.only_instruments,
    )
    total = sum(len(files) for outputs in all_outputs.values() for files in outputs.values())
    print(f"\nDone. Wrote {total} combined file(s) across {len(all_outputs)} interval(s) "
          f"to: {combined_output_root(args.cruise)}")
    print(f"Elapsed: {time.time() - start:.1f}s")