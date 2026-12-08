from google.adk.workflow import Workflow, START

from .nodes import (
    run_summarizer,
    run_decompositor,
    run_weighing,
    run_dematel,
    run_anp,
    run_vikor,
    run_reporting
)


workflow = Workflow(
    name="dss_workflow",
    edges=[(START, run_summarizer, run_decompositor, run_weighing, run_dematel, run_anp, run_vikor, run_reporting)],
    rerun_on_resume=True
)