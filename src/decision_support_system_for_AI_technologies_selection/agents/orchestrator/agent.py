from google.adk.agents import Agent
from google.adk.apps.app import App
from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin

from ...common.llm import llm_model

from .tools import (
    create_execution_folder
)

from ...workflow.tools import run_workflow


AGENT_NAME="orchestrator"
AGENT_DESCRIPTION="Test"
AGENT_INSTRUCTION="""
Test Agent
"""


root_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
        create_execution_folder,
        run_workflow
    ],
)


app = App(
    name="multiagent_dss",
    root_agent=root_agent,
    plugins=[SaveFilesAsArtifactsPlugin()],
)