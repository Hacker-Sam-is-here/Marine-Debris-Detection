"""YOLOv8m training and multi-GPU job orchestration."""

from marine_debris.training.runner import TrainingJob, run_single_job, schedule_jobs

__all__ = ["TrainingJob", "run_single_job", "schedule_jobs"]
