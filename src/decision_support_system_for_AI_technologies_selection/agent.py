from google.adk.apps import App
from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin
from google.adk.plugins.logging_plugin import LoggingPlugin

from .workflow.workflow import workflow


app = App(
    name="multiagent_dss",
    root_agent=workflow,
    plugins=[
        SaveFilesAsArtifactsPlugin(),
        LoggingPlugin()
    ],
)