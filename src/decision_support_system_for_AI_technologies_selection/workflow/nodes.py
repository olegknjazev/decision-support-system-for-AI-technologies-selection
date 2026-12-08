import os
import asyncio
import pandas as pd
from datetime import datetime

from google.adk import Context, Event
from google.adk.workflow import node

from ..common.sephamore import DynamicHardwareSemaphore

from ..agents.technical_writer.agent import technical_writer_agent
from ..agents.decompositor.agent import decompositor_agent
from ..agents.cluster_weigher.agent import cluster_weigher_agent
from ..agents.expert.agent import expert_agent
from ..agents.reporting_specialist.agent import reporting_specialist_agent

from ..mcdm.dematel import DEMATEL
from ..mcdm.anp import ANP
from ..mcdm.vikor import VIKOR

from ..models.technical_writer import InputArtifact, UserInput
from ..models.decompositor import DecompositorInput
from ..models.cluster_weigher import ClusterWeigherInput
from ..models.expert import ExpertInput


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

    save_path = os.path.join(state.get("execution_folder"), "alternaties.xlsx")

    raw_alternatives = summarization_output.get("alternatives")
    alternatives_dict = {alt["name"]: alt["parameters"] for alt in raw_alternatives}

    alternatives_frame = pd.DataFrame(alternatives_dict)
    alternatives_frame.to_excel(save_path)

    return Event(
        output={
            "goals": summarization_output.goals,
            "parameters_names": summarization_output.parameters_names
        },
        state={
            "alternatives": alternatives_dict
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


@node(rerun_on_resume=True)
async def run_weighing(ctx: Context, node_input: dict[str, dict | list[dict]]):

    clusters = node_input.get("clusters", {})
    experts_tasks = node_input.get("experts_tasks", [])

    semaphore = DynamicHardwareSemaphore()

    async def run_cluster_weigher():
        async with semaphore:
            return await ctx.run_node(
                cluster_weigher_agent,
                node_input=ClusterWeigherInput(clusters=clusters),
                use_sub_branch=True
            )

    async def run_single_expert(task):
        async with semaphore:
            res = await ctx.run_node(
                expert_agent,
                node_input=ExpertInput(**task),
                use_sub_branch=True
            )
            return res

    tasks = [run_cluster_weigher()]
    tasks.extend(run_single_expert(task) for task in experts_tasks)

    all_results = await asyncio.gather(*tasks)

    influence_matrix = all_results[0].get("influence_matrix")
    priority_vectors = [res.get("priority_vector") for res in all_results[1:]]
    
    return Event(
        output={"influence_matrix": influence_matrix},
        state={
            "influence_matrix": influence_matrix,
            "priority_vectors": priority_vectors
        }
    )


@node(rerun_on_resume=True)
async def run_dematel(ctx: Context, node_input: dict[str, dict[str, float]]):

    state = ctx.state

    influence_matrix_dict = node_input.get("influence_matrix")
    influence_matrix_df = pd.DataFrame(
        data=influence_matrix_dict.values(),
        index=influence_matrix_dict.keys()
    )

    cluster_weights = DEMATEL(influence_matrix_df)

    save_path = os.path.join(state.get("execution_folder"), "cluster_weights.xlsx")
    cluster_weights.to_excel(save_path)

    return Event(
        state={
            "cluster_weights": cluster_weights.to_dict()
        }
    )


@node(rerun_on_resume=True)
async def run_anp(ctx: Context):

    state = ctx.state

    clusters = state.get("clusters")
    cluster_weights = state.get("cluster_weights")
    priority_vectors = state.get("priority_vectors")

    criteria_clusters = [k for k in clusters.keys() if k not in ["goals", "sub_goals"]]

    tuples = [
        (key, val) 
        for key, values in clusters.items() 
        for val in values
    ]

    multi_idx = pd.MultiIndex.from_tuples(tuples, names=['Cluster', 'Element'])

    supermatrix = pd.DataFrame(0.0, index=multi_idx, columns=multi_idx)

    elem_to_cluster = {el: clust for clust, els in clusters.items() for el in els}

    for item in priority_vectors:
        for row_cluster, col_dict in item.items():
            for col_elem, weights in col_dict.items():

                col_cluster = elem_to_cluster[col_elem]
                supermatrix.loc[row_cluster, (col_cluster, col_elem)] = weights

    weights = ANP(
        unweighted_supermatrix=supermatrix,
        cluster_weights=cluster_weights,
        criteria_clusters=criteria_clusters
    )

    save_path = os.path.join(state.get("execution_folder"), "weight.xlsx")
    weights.to_excel(save_path)

    return Event(
        output={"weights": weights.to_dict()},
        state={"weights": weights.to_dict()}
    )


@node(rerun_on_resume=True)
async def run_vikor(ctx: Context, node_input: dict):

    state = ctx.state

    summarization_output = state.get("summarization_output")

    alternatives_dict = state.get("alternatives")
    weights = node_input.get("weights")
    
    v = summarization_output.get("v")
    regime = summarization_output.get("regime")

    final_vedict = VIKOR(
        v=v,
        regime=regime,
        alternatives=pd.DataFrame(
            alternatives_dict.values(),
            index=alternatives_dict.keys()
        ),
        weights=pd.Series(
            weights.values(),
            index=weights.keys()
        )
    )

    tuples = [
        (cat, alt)
        for cat, alts in final_vedict.items()
        for alt in alts.keys()
    ]

    multi_idx = pd.MultiIndex.from_tuples(tuples, names=['Category', 'Alternative'])

    if len(final_vedict.values()) > 1:
        data_dict = final_vedict.values()[0] | final_vedict.values()[1]
    else:
        data_dict = final_vedict.values()
    
    final_vedict_df = pd.DataFrame(data_dict.values(), index=multi_idx)

    save_path = os.path.join(state.get("execution_folder"), "final_verdict.xlsx")
    final_vedict_df.to_excel(save_path)

    return Event(
        state={
            "final_verdict": final_vedict
        }
    )


@node(rerun_on_resume=True)
async def run_reporting(ctx: Context):

    state = ctx.state

    input_data = {
        "summarization_result": state.get("summarization_data"),
        "decomposition_result": state.get("decompositor_output"),
        "final_verdict": state.get("final_verdict")
    }

    report = ctx.run_node(
        reporting_specialist_agent,
        node_input=input_data
    )

    save_path = os.path.join(state.get("execution_folder"), "report.md")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report)

    return Event(message="Workflow is ended")