import threading
import time

from audiolayer.core.store import ProjectStore
from audiolayer.workers.jobs import JobManager


def test_finished_job_is_not_active_while_on_done_runs(settings):
    """Regression: a job that already reports "succeeded" must not block the next step (spurious Conflict)."""
    mgr = JobManager(ProjectStore(settings))
    gate = threading.Event()
    job = mgr.submit("prj_x", "analyze", lambda ctx: {}, on_done=lambda j: gate.wait(5))
    try:
        for _ in range(500):
            if mgr.get(job.id).status == "succeeded":
                break
            time.sleep(0.01)
        assert mgr.get(job.id).status == "succeeded"
        assert mgr.active_for("prj_x") == []  # on_done is still blocked on the gate here
    finally:
        gate.set()
        mgr.shutdown()


def test_running_job_is_active(settings):
    mgr = JobManager(ProjectStore(settings))
    gate = threading.Event()
    job = mgr.submit("prj_y", "export", lambda ctx: gate.wait(5) and {})
    try:
        for _ in range(500):
            if mgr.get(job.id).status == "running":
                break
            time.sleep(0.01)
        assert [j.id for j in mgr.active_for("prj_y")] == [job.id]
    finally:
        gate.set()
        mgr.shutdown()
