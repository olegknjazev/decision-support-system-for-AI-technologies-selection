import os
import asyncio
import pandas as pd
from datetime import datetime

from google.adk import Context, Event
from google.adk.workflow import node

from decision_support_system_for_AI_technologies_selection.agents.technical_writer.agent import technical_writer_agent
from decision_support_system_for_AI_technologies_selection.agents.decompositor.agent import decompositor_agent

from decision_support_system_for_AI_technologies_selection.models.technical_writer import InputArtifact, UserInput
from decision_support_system_for_AI_technologies_selection.models.decompositor import DecompositorInput


@node(rerun_on_resume=True)
async def create_execution_folder(base_dir: str = "output"):

    timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
    execution_folder = os.path.join(base_dir, timestamp)

    os.makedirs(execution_folder, exist_ok=True)

    return Event(
        state={"execution_folder": execution_folder}
    )


@node(rerun_on_resume=True)
async def run_summarizer(ctx: Context):

    state = ctx.state

    user_text_parts = []

    session = ctx._invocation_context.session
    for event in reversed(session.events):    
        if event.author == "user":

            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        user_text_parts.append(part.text)

            if event.actions and event.actions.artifact_delta:
                artifacts_delta = event.actions.artifact_delta
            
            break

    user_text = "\n".join(user_text_parts)

    input_artifacts = []
    artifacts_delta = {}

    for artifact_name, artifact_ver in artifacts_delta.items():

        artifact_part = await ctx.load_artifact(
            filename=artifact_name, 
            version=artifact_ver
        )
        
        if artifact_part and artifact_part.inline_data:
            blob = artifact_part.inline_data
            input_artifacts.append(
            InputArtifact(
                name=artifact_name,
                bytes_=blob.data,
                mime_type=blob.mime_type
            ))

    summarization_output = await ctx.run_node(
        technical_writer_agent,
        node_input=UserInput(
            user_query=user_text,
            input_artifacts=input_artifacts
        )
    )

    alternatives_dict = summarization_output.get("alternatives")
    alternatives_frame = pd.DataFrame(alternatives_dict)
    alternatives_frame.to_excel(
        os.path.join(state.get("execution_folder"), "alternaties.xlsx")
    )

    return Event(
        output={
            "goals": summarization_output.goals,
            "parameters_names": summarization_output.parameters_names
        }
    )


@node(rerun_on_resume=True)
async def run_decompositor(ctx: Context, node_input: dict[str, list[str] | str]):

    decompositor_output = await ctx.run_node(
        decompositor_agent,
        node_input=DecompositorInput(**node_input)
    )

    goals = node_input.get("goals")
    sub_goals = [item.get("sub_goal") for item in decompositor_output.get("sub_goals")]
    parameters_groups = {k: v for k, v in decompositor_output.get("parameters_groups").values()}

    clusters = {
        "goals": goals,
        "sub_goals": sub_goals
    }
    clusters.update(parameters_groups)

    experts_tasks = []
    for cluster_i, objects_i in clusters.items():

        for cluster_j, objects_j in clusters.items():

            if cluster_i == "goals" \
                or (cluster_i != "sub_goals" and cluster_j == "goals") \
                    or (cluster_i == "sub_goals" and cluster_j not in ("goals", "sub_goals")):
                continue

            for node_object in objects_j:
                experts_tasks.append({
                    "cluster": cluster_i,
                    "objects_to_compare": objects_i,
                    "node_object": node_object
                })

    return Event(
        output={
            "clusters": clusters,
            "experts_tasks": experts_tasks
        },
        state={"clusters": clusters}
    )        


@node(rerun_on_resume=True, parallel_worker=True)
async def run_weighing(ctx: Context, node_input: dict[str, dict | list[dict]]):

    semaphore = asyncio.Semaphore()
    
    
    yield Event(output={})


@node(rerun_on_resume=True)
async def run_dematel(ctx: Context):

    yield Event(output={})


@node(rerun_on_resume=True)
async def run_anp(ctx: Context):

    yield Event(output={})


@node(rerun_on_resume=True)
async def run_vikor(ctx: Context):

    yield Event(output={})


@node(rerun_on_resume=True)
async def run_reporting(ctx: Context):

    yield Event(output={})