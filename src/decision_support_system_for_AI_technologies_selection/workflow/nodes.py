import os
import asyncio
import logging
import pandas as pd
from datetime import datetime
from typing import Any

from google.adk import Context, Event
from google.adk.workflow import node

from ..common.sephamore import DynamicHardwareSemaphore

from ..agents.technical_writer import technical_writer_agent
from ..agents.decompositor import decompositor_agent
from ..agents.cluster_weigher import cluster_weigher_agent
from ..agents.expert import expert_agent
from ..agents.reporting_specialist import reporting_specialist_agent

from ..mcdm.dematel import DEMATEL
from ..mcdm.anp import ANP
from ..mcdm.vikor import VIKOR

from ..models.technical_writer import InputArtifact, UserInput
from ..models.decompositor import DecompositorInput
from ..models.cluster_weigher import ClusterWeigherInput
from ..models.expert import ExpertInput


logger = logging.getLogger(__name__)


GOALS = "goals"
SUB_GOALS = "sub_goals"
EXECUTION_FOLDER_KEY = "execution_folder"


def _to_dict(obj: Any) -> Any:

    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return obj


def _get_execution_folder(state: dict) -> str:
    folder = state.get(EXECUTION_FOLDER_KEY)
    if not folder:
        raise RuntimeError(
            "execution_folder не инициализирован в state. "
            "Убедитесь, что узел create_execution_folder включён в workflow перед остальными."
        )
    return folder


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
    execution_folder = _get_execution_folder(state)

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

    input_artifacts: list[InputArtifact] = []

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


    raw_alternatives = summarization_output.get("alternatives") or []
    alternatives_dict = {alt["name"]: alt["parameters"] for alt in raw_alternatives}

    save_path = os.path.join(execution_folder, "alternaties.xlsx")
    pd.DataFrame(alternatives_dict).to_excel(save_path)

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
    if goals is None:
        raise ValueError("run_decompositor: отсутствует 'goals' в node_input")
    
    sub_goals = [sg.get("sub_goal") for sg in (decompositor_output.get("sub_goals") or [])]
    parameters_groups = {
        g["group_name"]: g["parameters"]
        for g in (decompositor_output.get("parameters_groups") or [])
    }

    clusters: dict[str, list[str]] = {
        GOALS: goals if isinstance(goals, list) else [goals],
        SUB_GOALS: sub_goals,
    }
    clusters.update(parameters_groups)

    experts_tasks: list[dict] = []
    for cluster_i, objects_i in clusters.items():
        for cluster_j, objects_j in clusters.items():
            if cluster_i == GOALS:
                continue
            if cluster_i != SUB_GOALS and cluster_j == GOALS:
                continue
            if cluster_i == SUB_GOALS and cluster_j not in (GOALS, SUB_GOALS):
                continue

            for node_object in objects_j:
                experts_tasks.append({
                    "cluster": cluster_i,
                    "objects_to_compare": objects_i,
                    "node_object": node_object,
                })


    return Event(
        output={
            "clusters": clusters,
            "experts_tasks": experts_tasks
        },
        state={
            "clusters": clusters,
            "experts_tasks": experts_tasks,
        }
    )        


@node(rerun_on_resume=True)
async def run_weighing(ctx: Context, node_input: dict[str, dict | list[dict]]):

    clusters = node_input.get("clusters") or ctx.state.get("clusters") or {}
    experts_tasks = node_input.get("experts_tasks") or ctx.state.get("experts_tasks") or []

    if not clusters:
        raise ValueError("run_weighing: 'clusters' пуст")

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

    tasks = [run_cluster_weigher()] + [run_single_expert(t) for t in experts_tasks]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    if isinstance(results[0], Exception):
        raise RuntimeError(f"cluster_weigher упал: {results[0]}") from results[0]
    influence_matrix = results[0].get("influence_matrix")

    priority_vectors: list[dict] = []

    for i, res in enumerate(results[1:], start=1):
        
        if isinstance(res, Exception):
            raise RuntimeError("expert task #%d failed: %s", i, res)
        
        pv = res.get("priority_vector")
        if pv is not None:
            priority_vectors.append(pv)
    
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
    execution_folder = _get_execution_folder(state)

    influence_matrix_dict = node_input.get("influence_matrix")
    if not influence_matrix_dict:
        raise ValueError("run_dematel: 'influence_matrix' пуст")
    
    influence_matrix_df = pd.DataFrame(
        data=influence_matrix_dict.values(),
        index=influence_matrix_dict.keys()
    )

    cluster_weights = DEMATEL(influence_matrix_df)

    save_path = os.path.join(execution_folder, "cluster_weights.xlsx")
    cluster_weights.to_excel(save_path)

    return Event(
        output={
            "cluster_weights": _to_dict(cluster_weights)
        },
        state={
            "cluster_weights": _to_dict(cluster_weights)
        }
    )


@node(rerun_on_resume=True)
async def run_anp(ctx: Context):

    state = ctx.state
    execution_folder = _get_execution_folder(state)

    clusters = state.get("clusters") or {}
    cluster_weights_dict = state.get("cluster_weights") or {}
    priority_vectors = state.get("priority_vectors") or []

    if not clusters:
        raise ValueError("run_anp: 'clusters' пуст")
    if not cluster_weights_dict:
        raise ValueError("run_anp: 'cluster_weights' пуст")

    criteria_clusters = [k for k in clusters if k not in (GOALS, SUB_GOALS)]

    tuples = [
        (key, val) 
        for key, values in clusters.items() 
        for val in values
    ]

    multi_idx = pd.MultiIndex.from_tuples(tuples, names=['Cluster', 'Element'])

    supermatrix = pd.DataFrame(0.0, index=multi_idx, columns=multi_idx)

    elem_to_cluster = {el: clust for clust, els in clusters.items() for el in els}

    cluster_weights = pd.Series(cluster_weights_dict)
    # выравниваем по кластерам суперматрицы
    cluster_weights = cluster_weights.reindex(
        multi_idx.get_level_values(0).unique(), fill_value=1.0
    )

    for pv in priority_vectors:
        for row_cluster, col_dict in pv.items():
            row_elements = clusters.get(row_cluster, [])
            for col_elem, weights in col_dict.items():
                col_cluster = elem_to_cluster.get(col_elem)
                if col_cluster is None:
                    logger.warning("Неизвестный col_elem %r", col_elem)
                    continue
                if len(weights) != len(row_elements):
                    logger.warning(
                        "Длина вектора весов %d != числа элементов кластера %d (%s)",
                        len(weights), len(row_elements), row_cluster,
                    )
                    continue
                for row_elem, w in zip(row_elements, weights):
                    supermatrix.loc[(row_cluster, row_elem), (col_cluster, col_elem)] = float(w)

    weights = ANP(
        unweighted_supermatrix=supermatrix,
        cluster_weights=cluster_weights,
        criteria_clusters=criteria_clusters
    )

    save_path = os.path.join(execution_folder, "criteria_weights.xlsx")
    weights.to_frame("weight").to_excel(save_path)

    return Event(
        output={"weights": weights.to_dict()},
        state={"weights": weights.to_dict()}
    )


@node(rerun_on_resume=True)
async def run_vikor(ctx: Context, node_input: dict):

    state = ctx.state
    execution_folder = _get_execution_folder(state)

    alternatives_dict = state.get("alternatives") or {}
    summarization_output = state.get("summarization_output") or {}
    weights_dict = node_input.get("weights") or state.get("weights") or {}

    if not alternatives_dict:
        raise ValueError("run_vikor: 'alternatives' пуст")
    if not weights:
        raise ValueError("run_vikor: 'weights' пуст")
    
    v = summarization_output.get("v", 0.5)
    regime = summarization_output.get("regime", "alpha")

    alternatives_df = pd.DataFrame(alternatives_dict).T
    weights = pd.Series(weights_dict)

    weights = weights.reindex(alternatives_df.columns)
    if weights.isna().any():
        missing = weights[weights.isna()].index.tolist()
        raise ValueError(f"Для параметров {missing} отсутствуют веса")

    final_verdict = VIKOR(
        v=v,
        regime=regime,
        alternatives=alternatives_df,
        weights=weights,
    )

    rows: list[dict] = []
    for category, alts in final_verdict.items():
        for alt_name, metrics in alts.items():
            rows.append({"category": category, "alternative": alt_name, **metrics})

    save_path = os.path.join(execution_folder, "final_verdict.xlsx")
    pd.DataFrame(rows).to_excel(save_path, index=False)

    return Event(
        state={
            "final_verdict": final_verdict
        }
    )


@node(rerun_on_resume=True)
async def run_reporting(ctx: Context):

    state = ctx.state
    execution_folder = _get_execution_folder(state)

    input_data = {
        "summarization_result": state.get("summarization_data"),
        "decomposition_result": state.get("decompositor_output"),
        "final_verdict": state.get("final_verdict")
    }

    report = await ctx.run_node(
        reporting_specialist_agent,
        node_input=input_data
    )

    save_path = os.path.join(execution_folder, "report.md")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report if isinstance(report, str) else str(report))

    return Event(message="Workflow is ended")