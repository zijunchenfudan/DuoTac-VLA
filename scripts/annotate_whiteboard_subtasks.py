"""Add inclusive-boundary subtask annotations without changing task prompts.

Prepare and verify files in a writable staging directory first, then apply the
prepared files with a backup of every original file that will be replaced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SUBTASK_PROMPTS = (
    "Pick up the blue eraser.",
    "Move the blue eraser toward the whiteboard and bring it into contact with the whiteboard.",
    "Erase the writing on the whiteboard with the blue eraser.",
    "Place the blue eraser back beside the whiteboard and release it.",
    "Return the robot arm to its home pose.",
)
NEW_FEATURES = {
    "subtask_index": {"dtype": "int64", "shape": [1], "names": None},
    "subtask_prompt": {"dtype": "string", "shape": [1], "names": None},
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def read_labels(path: Path) -> dict[int, list[int]]:
    labels = {}
    for line_number, line in enumerate(path.read_text().splitlines()[1:], 2):
        if not line.strip():
            continue
        values = [int(value) for value in line.split()]
        if len(values) != 5:
            raise ValueError(f"Label line {line_number}: expected episode and four boundaries")
        episode_number, *boundaries = values
        episode_index = episode_number - 1
        if episode_index in labels:
            raise ValueError(f"Duplicate episode number {episode_number}")
        labels[episode_index] = boundaries
    if set(labels) != set(range(50)):
        raise ValueError("Expected labels for exactly episode numbers 1 through 50")
    return labels


def add_prompts(table: pa.Table, indices: np.ndarray) -> pa.Table:
    prompts = pa.array([SUBTASK_PROMPTS[index] for index in indices], type=pa.string())
    if "subtask_prompt" in table.column_names:
        table = table.set_column(table.schema.get_field_index("subtask_prompt"), "subtask_prompt", prompts)
    else:
        table = table.append_column("subtask_prompt", prompts)
    metadata = dict(table.schema.metadata or {})
    hf = json.loads(metadata.get(b"huggingface", b'{"info":{"features":{}}}'))
    hf["info"]["features"]["subtask_prompt"] = {"dtype": "string", "_type": "Value"}
    metadata[b"huggingface"] = json.dumps(hf, ensure_ascii=False).encode()
    return table.replace_schema_metadata(metadata)


def remove_name_fields(value):
    if isinstance(value, dict):
        return {key: remove_name_fields(item) for key, item in value.items() if key != "subtask_name"}
    if isinstance(value, list):
        return [remove_name_fields(item) for item in value]
    return value


def drop_names(table: pa.Table) -> pa.Table:
    if "subtask_name" in table.column_names:
        table = table.drop(["subtask_name"])
    metadata = dict(table.schema.metadata or {})
    if b"huggingface" in metadata:
        metadata[b"huggingface"] = json.dumps(
            remove_name_fields(json.loads(metadata[b"huggingface"])), ensure_ascii=False
        ).encode()
    return table.replace_schema_metadata(metadata)


def prepare(dataset: Path, labels_path: Path, staging: Path) -> dict:
    if staging.exists():
        raise FileExistsError(staging)
    labels = read_labels(labels_path)
    info = json.loads((dataset / "meta/info.json").read_text())
    episodes = read_jsonl(dataset / "meta/episodes.jsonl")
    stats_rows = read_jsonl(dataset / "meta/episodes_stats.jsonl")
    if info["total_episodes"] != 50 or {ep["episode_index"] for ep in episodes} != set(labels):
        raise ValueError("Dataset episode metadata does not match the 50 labels")
    if len(stats_rows) != 50 or {row["episode_index"] for row in stats_rows} != set(labels):
        raise ValueError("Episode statistics do not match the 50 labels")
    if any(key in info["features"] for key in NEW_FEATURES):
        raise ValueError("Dataset already has subtask features; refusing to overwrite annotations")
    stats_by_episode = {row["episode_index"]: row for row in stats_rows}
    files, records = [], []
    total_counts = np.zeros(5, dtype=np.int64)
    staging.mkdir(parents=True)

    def register(relative: str) -> Path:
        source = dataset / relative
        files.append({"path": relative, "original_sha256": digest(source) if source.exists() else None})
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        return destination

    protected = {relative: digest(dataset / relative) for relative in ("meta/tasks.jsonl", "meta/episodes.jsonl")}
    for episode in sorted(episodes, key=lambda row: row["episode_index"]):
        index, length = episode["episode_index"], episode["length"]
        boundaries = labels[index]
        if not (0 <= boundaries[0] < boundaries[1] < boundaries[2] < boundaries[3] < length - 1):
            raise ValueError(f"Episode {index + 1}: invalid boundaries {boundaries} for length {length}")
        relative = info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        original = pq.read_table(dataset / relative)
        if original.num_rows != length:
            raise ValueError(f"Episode {index}: row count differs from episode metadata")
        np.testing.assert_array_equal(original["frame_index"].to_numpy(), np.arange(length))
        np.testing.assert_array_equal(original["episode_index"].to_numpy(), np.full(length, index))
        if any(key in original.column_names for key in NEW_FEATURES):
            raise ValueError(f"Episode {index} already contains subtask columns")

        # side='left' keeps each boundary itself in the preceding subtask.
        indices = np.searchsorted(boundaries, np.arange(length), side="left").astype(np.int64)
        annotated = original.append_column("subtask_index", pa.array(indices, type=pa.int64()))
        metadata = dict(original.schema.metadata or {})
        hf = json.loads(metadata.get(b"huggingface", b'{"info":{"features":{}}}'))
        hf["info"]["features"].update(
            {
                "subtask_index": {"dtype": "int64", "_type": "Value"},
            }
        )
        metadata[b"huggingface"] = json.dumps(hf, ensure_ascii=False).encode()
        annotated = annotated.replace_schema_metadata(metadata)
        annotated = add_prompts(annotated, indices)
        output = register(relative)
        pq.write_table(annotated, output, compression="snappy")
        restored = pq.read_table(output)
        if not restored.select(original.column_names).equals(original, check_metadata=False):
            raise ValueError(f"Episode {index}: original data changed")
        np.testing.assert_array_equal(restored["subtask_index"].to_numpy(), indices)
        if restored["subtask_prompt"].to_pylist() != [SUBTASK_PROMPTS[value] for value in indices]:
            raise ValueError(f"Episode {index}: subtask prompts failed round-trip")
        for stage, boundary in enumerate(boundaries):
            assert indices[boundary] == stage
            assert indices[boundary + 1] == stage + 1
        counts = np.bincount(indices, minlength=5)
        np.testing.assert_array_equal(counts, np.diff([-1, *boundaries, length - 1]))
        assert np.all(counts > 0)
        total_counts += counts
        stats_by_episode[index]["stats"]["subtask_index"] = {
            "min": [int(indices.min())],
            "max": [int(indices.max())],
            "mean": [float(indices.mean())],
            "std": [float(indices.std())],
            "count": [length],
        }
        starts = [0, *[value + 1 for value in boundaries]]
        ends = [*boundaries, length - 1]
        records.append(
            {
                "episode_number": index + 1,
                "episode_index": index,
                "length": length,
                "boundaries_inclusive": boundaries,
                "subtask_frame_counts": counts.tolist(),
                "segments": [
                    {
                        "subtask_index": stage,
                        "subtask_prompt": SUBTASK_PROMPTS[stage],
                        "start_frame": starts[stage],
                        "end_frame_inclusive": ends[stage],
                    }
                    for stage in range(5)
                ],
            }
        )

    assert int(total_counts.sum()) == info["total_frames"]
    info["features"].update(NEW_FEATURES)
    write_json(register("meta/info.json"), info)
    write_jsonl(register("meta/episodes_stats.jsonl"), stats_rows)
    write_jsonl(
        register("meta/subtasks.jsonl"),
        [{"subtask_index": index, "subtask_prompt": prompt} for index, prompt in enumerate(SUBTASK_PROMPTS)],
    )
    report = {
        "dataset": str(dataset),
        "labels": str(labels_path),
        "labels_sha256": digest(labels_path),
        "episode_mapping": "label episode E maps to episode_index E-1",
        "boundary_rule": "zero-based frame indices; boundary belongs to preceding subtask",
        "total_episodes": len(records),
        "total_frames": int(total_counts.sum()),
        "subtasks": [
            {
                "subtask_index": index,
                "subtask_prompt": prompt,
                "frame_count": int(total_counts[index]),
            }
            for index, prompt in enumerate(SUBTASK_PROMPTS)
        ],
        "original_task_preserved": True,
        "original_columns_verified_unchanged": True,
        "all_200_boundary_pairs_verified": True,
        "episodes": records,
    }
    write_json(register("meta/subtask_annotation.json"), report)
    for item in files:
        item["staged_sha256"] = digest(staging / item["path"])
    write_json(
        staging / "plan.json",
        {
            "dataset": str(dataset),
            "labels": str(labels_path),
            "labels_sha256": digest(labels_path),
            "protected": protected,
            "files": files,
        },
    )
    return report


def prepare_prompts(dataset: Path, labels_path: Path, staging: Path, *, remove_names_only: bool = False) -> dict:
    """Remove legacy Chinese names and optionally add/update English prompts."""
    if staging.exists():
        raise FileExistsError(staging)
    info = json.loads((dataset / "meta/info.json").read_text())
    report = remove_name_fields(json.loads((dataset / "meta/subtask_annotation.json").read_text()))
    if digest(labels_path) != report["labels_sha256"]:
        raise ValueError("Labels differ from the source used for the existing annotations")
    files = []
    staging.mkdir(parents=True)

    def register(relative: str) -> Path:
        source = dataset / relative
        files.append({"path": relative, "original_sha256": digest(source) if source.exists() else None})
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        return destination

    for episode in report["episodes"]:
        index = episode["episode_index"]
        relative = info["data_path"].format(episode_chunk=index // info["chunks_size"], episode_index=index)
        original = pq.read_table(dataset / relative)
        frames = original["frame_index"].to_numpy()
        indices = original["subtask_index"].to_numpy()
        np.testing.assert_array_equal(frames, np.arange(episode["length"]))
        np.testing.assert_array_equal(indices, np.searchsorted(episode["boundaries_inclusive"], frames, side="left"))
        annotated = drop_names(original)
        if not remove_names_only:
            annotated = add_prompts(annotated, indices)
        output = register(relative)
        pq.write_table(annotated, output, compression="snappy")
        restored = pq.read_table(output)
        preserved = [
            key
            for key in original.column_names
            if key != "subtask_name" and (remove_names_only or key != "subtask_prompt")
        ]
        if not restored.select(preserved).equals(original.select(preserved), check_metadata=False):
            raise ValueError(f"Episode {index}: a preserved column changed")
        if "subtask_name" in restored.column_names or b"subtask_name" in (restored.schema.metadata or {}).get(
            b"huggingface", b""
        ):
            raise ValueError(f"Episode {index}: legacy names remain")
        if not remove_names_only and restored["subtask_prompt"].to_pylist() != [
            SUBTASK_PROMPTS[value] for value in indices
        ]:
            raise ValueError(f"Episode {index}: prompt round-trip failed")
        for segment in episode["segments"]:
            if not remove_names_only:
                segment["subtask_prompt"] = SUBTASK_PROMPTS[segment["subtask_index"]]

    info = remove_name_fields(info)
    if not remove_names_only:
        info["features"]["subtask_prompt"] = NEW_FEATURES["subtask_prompt"]
    for subtask in report["subtasks"]:
        if not remove_names_only:
            subtask["subtask_prompt"] = SUBTASK_PROMPTS[subtask["subtask_index"]]
    if not remove_names_only:
        report["prompt_style"] = "English imperative instructions matching the overall task prompt"
        report["subtask_prompts_verified_all_frames"] = True
    report["subtask_name_removed"] = True
    subtasks = remove_name_fields(read_jsonl(dataset / "meta/subtasks.jsonl"))
    if not remove_names_only:
        for subtask in subtasks:
            subtask["subtask_prompt"] = SUBTASK_PROMPTS[subtask["subtask_index"]]
    write_json(register("meta/info.json"), info)
    write_jsonl(register("meta/subtasks.jsonl"), subtasks)
    write_json(register("meta/subtask_annotation.json"), report)
    for item in files:
        item["staged_sha256"] = digest(staging / item["path"])
    write_json(
        staging / "plan.json",
        {
            "dataset": str(dataset),
            "labels": str(labels_path),
            "labels_sha256": digest(labels_path),
            "protected": {
                relative: digest(dataset / relative)
                for relative in ("meta/tasks.jsonl", "meta/episodes.jsonl", "meta/episodes_stats.jsonl")
            },
            "files": files,
        },
    )
    return report


def atomic_copy(source: Path, target: Path) -> None:
    mode = target.stat().st_mode & 0o777 if target.exists() else source.stat().st_mode & 0o777
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        os.close(fd)
        shutil.copyfile(source, temp_name)
        os.chmod(temp_name, mode)
        os.replace(temp_name, target)
    finally:
        Path(temp_name).unlink(missing_ok=True)


def apply(staging: Path) -> dict:
    plan = json.loads((staging / "plan.json").read_text())
    dataset = Path(plan["dataset"])
    if digest(Path(plan["labels"])) != plan["labels_sha256"]:
        raise ValueError("Labels changed after preparation")
    for relative, sha in plan["protected"].items():
        if digest(dataset / relative) != sha:
            raise ValueError(f"Protected metadata changed: {relative}")
    for item in plan["files"]:
        target = dataset / item["path"]
        current = digest(target) if target.exists() else None
        if current != item["original_sha256"] or digest(staging / item["path"]) != item["staged_sha256"]:
            raise ValueError(f"Source/staged file changed: {item['path']}")
    backup_root = dataset / ".subtask_annotation_backups"
    backup_root.mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="before_annotation_", dir=backup_root))
    for item in plan["files"]:
        if item["original_sha256"] is not None:
            path = backup / item["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dataset / item["path"], path)
            assert digest(path) == item["original_sha256"]
    shutil.copy2(staging / "plan.json", backup / "plan.json")
    shutil.copy2(plan["labels"], backup / "label_source.txt")
    changed = []
    try:
        for item in plan["files"]:
            changed.append(item)
            atomic_copy(staging / item["path"], dataset / item["path"])
        for item in plan["files"]:
            assert digest(dataset / item["path"]) == item["staged_sha256"]
        for relative, sha in plan["protected"].items():
            assert digest(dataset / relative) == sha
        assert digest(Path(plan["labels"])) == plan["labels_sha256"]
    except BaseException:
        for item in reversed(changed):
            target = dataset / item["path"]
            if item["original_sha256"] is None:
                target.unlink(missing_ok=True)
            else:
                atomic_copy(backup / item["path"], target)
        raise
    return {"dataset": str(dataset), "backup": str(backup), "verified_files": len(plan["files"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "prepare-prompts", "prepare-remove-names", "apply"))
    parser.add_argument("--dataset", type=Path, default=Path("/home/ps/dataset/VTLA/whiteboard_subtask"))
    parser.add_argument("--labels", type=Path, default=Path("/home/ps/dataset/label.txt"))
    parser.add_argument("--staging", type=Path, required=True)
    args = parser.parse_args()
    if args.mode != "apply":
        if args.mode == "prepare":
            report = prepare(args.dataset.resolve(), args.labels.resolve(), args.staging.resolve())
        else:
            report = prepare_prompts(
                args.dataset.resolve(),
                args.labels.resolve(),
                args.staging.resolve(),
                remove_names_only=args.mode == "prepare-remove-names",
            )
        result = {key: value for key, value in report.items() if key != "episodes"}
    else:
        result = apply(args.staging.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
