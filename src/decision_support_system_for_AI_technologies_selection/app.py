from google.adk.apps import App
from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin

from .workflow.workflow import workflow
from .agents.summarizer import summarizer_agent


app = App(
    name="multiagent_dss",
    root_agent=workflow,
    plugins=[SaveFilesAsArtifactsPlugin()],
)