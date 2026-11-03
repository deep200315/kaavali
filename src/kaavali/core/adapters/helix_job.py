"""A NeMo Helix job (`nemo.jobs` entry point) that runs Kaavali against an agent endpoint.

Helix has no "workflow" plugin type: there a workflow is the agent under test (a NeMo Agent
Toolkit config). Third-party work plugs in through entry points, so Kaavali ships a job.
Requires `pip install "kaavali[helix]"` in the same environment as `nemo services run`.
"""

from typing import Any

from nemo_helix_plugin.job import NemoJob
from nemo_helix_plugin.job_context import JobContext

from kaavali.config import get_settings
from kaavali.core.adapters.helix_spec import HelixRunSpec, run_spec


class KaavaliRunJob(NemoJob):  # type: ignore[misc]
    """Benchmark + red-team run; saves report.json and report.md as job results."""

    name = "kaavali-run"
    description = "Kaavali: pass^k, attack success by script mode, false refusals, rail cost."
    container = "cpu-tasks"
    spec_schema = HelixRunSpec

    def run(self, config: HelixRunSpec | dict[str, Any], *, ctx: JobContext) -> dict[str, Any]:
        # Helix validates the spec server-side and may hand over the model or its dict.
        spec = config if isinstance(config, HelixRunSpec) else HelixRunSpec.model_validate(config)
        self.report_progress(ctx, work_done=0, work_total=1, status="running", details={})
        report, files = run_spec(spec, get_settings(), ctx.storage.persistent)
        saved = [
            ctx.results.save(f"kaavali-{path.name.replace('.', '-')}", path).model_dump()
            for path in files
        ]
        self.report_progress(
            ctx, work_done=1, work_total=1, status="completed", details={"run_id": report.run_id}
        )
        return {"report": report.model_dump(mode="json"), "artifacts": saved}
