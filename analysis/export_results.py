"""Export portable metrics, episode records, and rollout archives from the study run."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def portable(item):
    if isinstance(item, dict):
        return {k: portable(v) for k, v in item.items() if k not in {
            "robot_asset", "paired_robotwin_report", "checkpoint", "parent_adapter",
        }}
    if isinstance(item, list):
        return [portable(v) for v in item]
    return item


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(run, reference, checkpoint, release_dir):
    data = json.loads((run / "summary.json").read_text())
    tasks = data["tasks"]
    trials = [t for task in tasks for t in task["trials"]]
    assert data["completed"] == data["requested"] == len(trials) == 300
    assert len(tasks) == 6 and all(len(task["trials"]) == 50 for task in tasks)
    assert all(len({t["seed"] for t in task["trials"]}) == 50 for task in tasks)
    assert sum(t["success"] for t in trials) == data["successes"]
    original = json.loads(reference.read_text())
    paired = [{
        key: trial[key] for key in ("seed", "variants", "success", "steps")
    } for trial in original["trials"]]
    assert len(paired) == 50 and len({t["seed"] for t in paired}) == 50
    original_by_seed = {t["seed"]: t for t in paired}

    results = ROOT / "results"
    release_dir.mkdir(parents=True, exist_ok=True)
    write_json(results / "summary.json", portable(data))
    write_json(results / "robotwin_rgb_reference.json", {
        "task": original["task"], "mode": original["mode"],
        "adapter_sha256": original["adapter_sha256"], "step_limit": original["step_limit"],
        "ranking_supervisor_version": original["ranking_supervisor_version"],
        "successes": sum(t["success"] for t in paired), "trials": paired,
    })
    columns = ("framework", "task", "seed", "success", "steps", "smolvla_steps", "assisted_steps",
               "instruction", "failure_reasons", "paired_robotwin_success", "video", "action_log")
    with (results / "episodes.csv").open("w", newline="", encoding="utf-8") as file, ZipFile(
        release_dir / "rollout-videos.zip", "w", compression=ZIP_STORED
    ) as videos, ZipFile(release_dir / "action-logs.zip", "w", compression=ZIP_DEFLATED) as logs:
        table = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        table.writeheader()
        for task in tasks:
            report = portable(json.loads((run / task["report"]).read_text()))
            write_json(results / f'{task["task"]}.json', report)
            for trial in task["trials"]:
                sources = trial["steps_by_source"]
                assert trial["steps"] == sources["model"] + sources.get("assist", 0)
                if task["framework"] == "MuJoCo":
                    match = original_by_seed[trial["seed"]]
                    assert trial["paired_robotwin_success"] == match["success"]
                    assert trial["paired_robotwin_steps"] == match["steps"]
                table.writerow({
                    "framework": task["framework"], "task": task["task"], "seed": trial["seed"],
                    "success": int(trial["success"]), "steps": trial["steps"], "smolvla_steps": sources["model"],
                    "assisted_steps": sources.get("assist", 0), "instruction": trial["instruction"],
                    "failure_reasons": "|".join(trial["reasons"]),
                    "paired_robotwin_success": trial.get("paired_robotwin_success", ""),
                    "video": trial["video"], "action_log": trial["action_log"],
                })
                assert trial["video"].endswith(".mp4") and trial["action_log"].endswith(".jsonl")
                videos.write(run / trial["video"], trial["video"])
                logs.write(run / trial["action_log"], trial["action_log"])
        videos.write(run / "optimized_videos.m3u", "optimized_videos.m3u")
        videos.write(ROOT / "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md")

    config = json.loads((checkpoint / "adapter/adapter_config.json").read_text())
    config["base_model_name_or_path"] = "lerobot/smolvla_base"
    report = portable(json.loads((checkpoint / "report.json").read_text()))
    weights = checkpoint / "adapter/adapter_model.safetensors"
    assert sha256(weights) == original["adapter_sha256"]
    with ZipFile(release_dir / "robotwin-rgb-lora.zip", "w", compression=ZIP_DEFLATED) as adapter:
        adapter.writestr("robotwin-rgb-lora/report.json", json.dumps(report, indent=2) + "\n")
        adapter.writestr("robotwin-rgb-lora/adapter/adapter_config.json", json.dumps(config, indent=2) + "\n")
        adapter.write(weights, "robotwin-rgb-lora/adapter/adapter_model.safetensors")
        adapter.write(ROOT / "licenses/Apache-2.0.txt", "robotwin-rgb-lora/LICENSE")
        adapter.writestr("robotwin-rgb-lora/NOTICE", (
            "Study LoRA adapter for SmolVLA base (Hugging Face LeRobot), "
            "revision " + report["revision"] + ".\n"
            "The base model is available under Apache License 2.0 at "
            "https://huggingface.co/lerobot/smolvla_base.\n"
            "This archive contains the study's trained adapter tensors, its configuration, "
            "and the normalization metadata.\n"
        ))
    archives = [release_dir / name for name in ("action-logs.zip", "robotwin-rgb-lora.zip", "rollout-videos.zip")]
    (release_dir / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256(file)}  {file.name}\n" for file in archives), encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--release-dir", required=True, type=Path)
    arguments = parser.parse_args()
    export(arguments.run, arguments.reference, arguments.checkpoint, arguments.release_dir)
