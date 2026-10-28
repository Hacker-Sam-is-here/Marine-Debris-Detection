"""Training and evaluation runner with checkpoint resume and multi-GPU scheduling."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Sequence


@dataclass(frozen=True)
class TrainingJob:
    """Specification for one YOLOv8m training + test evaluation run."""

    name: str
    data_yaml: Path
    imgsz: int = 640
    batch: int = 8
    seed: int = 0
    epochs: int = 100
    weights: str = "yolov8m.pt"
    eval_conf: float = 0.001
    eval_iou: float = 0.70
    save_weights: bool = True
    extra_data_yaml: Path | None = None
    extra_tag: str = ""
    metadata: dict[str, object] | None = None


def _extract_val_metrics(metrics_obj, suffix: str = "") -> dict[str, float]:
    sfx = f"_{suffix}" if suffix else ""
    return {
        f"precision{sfx}": float(metrics_obj.box.p.mean()),
        f"recall{sfx}": float(metrics_obj.box.r.mean()),
        f"f1{sfx}": float(metrics_obj.box.f1.mean()),
        f"map50{sfx}": float(metrics_obj.box.map50),
        f"map50_95{sfx}": float(metrics_obj.box.map),
    }


def run_single_job(
    job: TrainingJob,
    out_dir: str | Path,
    runs_dir: str | Path,
    workers: int = 4,
    device: int | str = 0,
) -> dict[str, object]:
    """Train one YOLOv8 model and evaluate on its test split (plus optional extra test split).

    Skips execution if ``<out_dir>/runs/<job.name>/result.json`` already exists.
    """
    import torch
    from ultralytics import YOLO

    run_out = Path(out_dir) / "runs" / job.name
    result_file = run_out / "result.json"
    if result_file.exists():
        with open(result_file, "r", encoding="utf-8") as f:
            return json.load(f)

    run_out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WANDB_DISABLED", "true")
    os.environ.setdefault("WANDB_MODE", "disabled")

    t0 = time.time()
    model = YOLO(job.weights)
    model.train(
        data=str(job.data_yaml),
        epochs=job.epochs,
        imgsz=job.imgsz,
        batch=job.batch,
        seed=job.seed,
        device=device,
        workers=workers,
        project=str(runs_dir),
        name=job.name,
        exist_ok=True,
        verbose=False,
    )
    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    train_minutes = round((time.time() - t0) / 60.0, 1)

    eval_model = YOLO(str(best_pt))
    main_metrics = eval_model.val(
        data=str(job.data_yaml),
        split="test",
        imgsz=job.imgsz,
        batch=16,
        conf=job.eval_conf,
        iou=job.eval_iou,
        device=device,
        plots=False,
        verbose=False,
    )

    result: dict[str, object] = {
        "run": job.name,
        "imgsz": job.imgsz,
        "seed": job.seed,
        "epochs": job.epochs,
        "eval_conf": job.eval_conf,
        "eval_iou": job.eval_iou,
        "train_minutes": train_minutes,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    if job.metadata:
        result.update(job.metadata)
    result.update(_extract_val_metrics(main_metrics))

    if job.extra_data_yaml is not None:
        extra_metrics = eval_model.val(
            data=str(job.extra_data_yaml),
            split="test",
            imgsz=job.imgsz,
            batch=16,
            conf=job.eval_conf,
            iou=job.eval_iou,
            device=device,
            plots=False,
            verbose=False,
        )
        result.update(_extract_val_metrics(extra_metrics, suffix=job.extra_tag or "extra"))

    if job.save_weights and best_pt.exists():
        shutil.copy2(best_pt, run_out / "best.pt")
    for extra in ("results.csv", "results.png", "args.yaml"):
        src = save_dir / extra
        if src.exists():
            shutil.copy2(src, run_out / extra)

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    del model, eval_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def schedule_jobs(
    jobs: Sequence[TrainingJob],
    out_dir: str | Path,
    runs_dir: str | Path,
    num_gpus: int = 1,
    stagger_seconds: int = 90,
    poll_seconds: int = 20,
) -> tuple[list[dict[str, object]], list[str]]:
    """Run ``jobs`` sequentially (1 GPU) or in parallel across ``CUDA_VISIBLE_DEVICES`` slots."""
    out_path = Path(out_dir)
    if num_gpus <= 1:
        results: list[dict[str, object]] = []
        failed: list[str] = []
        for job in jobs:
            try:
                results.append(run_single_job(job, out_path, runs_dir, workers=4, device=0))
            except Exception as exc:  # noqa: BLE001
                print(f"[FAILED] {job.name}: {exc!r}")
                failed.append(job.name)
        return results, failed

    logs_dir = out_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    pending = [j for j in jobs if not (out_path / "runs" / j.name / "result.json").exists()]
    running: dict[int, tuple[TrainingJob, subprocess.Popen[bytes], object, float]] = {}
    failed = []
    last_launch: float | None = None

    while pending or running:
        for slot in range(num_gpus):
            if slot in running or not pending:
                continue
            if last_launch is not None and (time.time() - last_launch) < stagger_seconds:
                continue
            job = pending.pop(0)
            payload = {
                "name": job.name,
                "data_yaml": str(job.data_yaml),
                "imgsz": job.imgsz,
                "batch": job.batch,
                "seed": job.seed,
                "epochs": job.epochs,
                "weights": job.weights,
                "eval_conf": job.eval_conf,
                "eval_iou": job.eval_iou,
                "save_weights": job.save_weights,
                "extra_data_yaml": str(job.extra_data_yaml) if job.extra_data_yaml else None,
                "extra_tag": job.extra_tag,
                "metadata": job.metadata or {},
            }
            cmd = [
                sys.executable,
                "-c",
                (
                    "import json; from pathlib import Path; "
                    "from marine_debris.training.runner import TrainingJob, run_single_job; "
                    f"p = json.loads({json.dumps(json.dumps(payload))}); "
                    "p['data_yaml'] = Path(p['data_yaml']); "
                    "p['extra_data_yaml'] = Path(p['extra_data_yaml']) if p['extra_data_yaml'] else None; "
                    f"run_single_job(TrainingJob(**p), {json.dumps(str(out_path))}, {json.dumps(str(runs_dir))}, workers=2, device=0)"
                ),
            ]
            log_file = open(logs_dir / f"{job.name}.log", "wb")
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(slot),
                WANDB_DISABLED="true",
                WANDB_MODE="disabled",
            )
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            running[slot] = (job, proc, log_file, time.time())
            last_launch = time.time()
            print(f"[start] {job.name} on GPU {slot}")

        for slot, (job, proc, log_file, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            log_file.close()
            del running[slot]
            res_path = out_path / "runs" / job.name / "result.json"
            if rc == 0 and res_path.exists():
                print(f"[done]  {job.name} on GPU {slot} in {(time.time() - t0) / 60:.1f} min")
            else:
                print(f"[FAILED] {job.name} (exit code {rc})")
                failed.append(job.name)

        if running:
            time.sleep(poll_seconds)

    results = []
    for job in jobs:
        res_path = out_path / "runs" / job.name / "result.json"
        if res_path.exists():
            with open(res_path, "r", encoding="utf-8") as f:
                results.append(json.load(f))
    return results, failed
