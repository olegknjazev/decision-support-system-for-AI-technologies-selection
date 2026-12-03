from google.adk.workflow import Workflow, START

from decision_support_system_for_AI_technologies_selection.agents.technical_writer.agent import technical_writer_agent
from decision_support_system_for_AI_technologies_selection.agents.decompositor.agent import decompositor_agent
from decision_support_system_for_AI_technologies_selection.agents.reporting_specialist.agent import reporting_specialist_agent

from decision_support_system_for_AI_technologies_selection.mcdm.dematel import DEMATEL
from decision_support_system_for_AI_technologies_selection.mcdm.anp import ANP
from decision_support_system_for_AI_technologies_selection.mcdm.vikor import VIKOR

from .nodes import run_weighing


workflow = Workflow(
    name="dss_workflow",
    edges=[(START, technical_writer_agent, decompositor_agent, run_weighing, DEMATEL, ANP, VIKOR, reporting_specialist_agent)],
    rerun_on_resume=True
)