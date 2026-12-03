import logging

from google.adk.tools import ToolContext
from google.adk import Context

from .workflow import workflow

from decision_support_system_for_AI_technologies_selection.models.technical_writer import InputArtifact, UserInput


logger = logging.getLogger(__name__)


async def run_workflow(
    ctx: ToolContext,
) -> dict:

    user_text_parts = []

    try:
        session = ctx._invocation_context.session
        for event in reversed(session.events):    
            if event.author == "user":

                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.text:
                            user_text_parts.append(part.text)

                if event.actions and event.actions.artifact_delta:
                    artifacts_names = list(event.actions.artifact_delta.keys())
                
                break

        raw_user_text = "\n".join(user_text_parts)

        input_artifacts = []

        for name in artifacts_names:

            version = event.actions.artifact_delta[name]
            artifact_part = await ctx.load_artifact(filename=name, version=version)
            
            if artifact_part and artifact_part.inline_data:
                blob = artifact_part.inline_data
                input_artifacts.append(
                InputArtifact(
                    name=name,
                    bytes_=blob.data,
                    mime_type=blob.mime_type
                ))

    except Exception as e:
        logger.exception("Query parsing failed")
        return {"status": "failed", "message": str(e)}

    node_input = UserInput(
        user_query=raw_user_text,
        input_artifacts=input_artifacts
    )

    try:
        output = await ctx.run_node(
            workflow,
            node_input=node_input,
            raise_on_wait=True,
        )

    except Exception as error:
        logger.exception("Workflow execution failed")
        return {
            "status": "failed",
            "error": {
                "type": type(error).__name__,
                "message": str(error),
                "node_path": getattr(error, "error_node_path", None),
            },
        }
    
    return {"status": "completed", "output": output}