import os
import asyncio
import logging
import numpy as np
import pandas as pd
from datetime import datetime

from google.adk import Context, Event
from google.adk.workflow import node
from google.genai import types

from ..common.sephamore import DynamicHardwareSemaphore
from ..common.keys import GOAL_KEY, CLUSTERS_KEY, EXECUTION_FOLDER_KEY

from ..agents.summarizer import summarizer_agent
from ..agents.clusterer import clusterer_agent
from ..agents.expert import expert_agent
from ..agents.reporter import reporter_agent

from ..mcdm.anp import ANP
from ..mcdm.vikor import VIKOR

from ..models.summarizer import InputArtifact, UserInput
from ..models.clusterer import ClustererInput
from ..models.expert import ExpertInput


logger = logging.getLogger(__name__)


def _get_execution_folder(state: dict) -> str:
    folder = state.get(EXECUTION_FOLDER_KEY)
    if not folder:
        raise RuntimeError(
            "execution_folder не инициализирован в state. "
            "Убедитесь, что узел create_execution_folder включён в workflow перед остальными."
        )
    return folder


def _build_dataframe(dict_: dict, clusters: dict) -> pd.DataFrame:

    goal = clusters[GOAL_KEY]
    df = pd.DataFrame(dict_)
    df.loc[goal] = 0
    df = df.loc[df.columns]
    flat_map = {item: cat for cat, items_list in clusters.items() for item in items_list if cat != CLUSTERS_KEY}
    multi_idx = pd.MultiIndex.from_arrays(
        [df.index.map(flat_map), df.index],
        names=['Кластер', 'Объекты']
    )
    df.index = multi_idx
    df.columns = multi_idx

    return df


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

    user_text_parts: list[str] = []
    artifacts_delta: dict[str, int] = {}
    inline_attachments: list[types.Part] = []

    session = ctx._invocation_context.session
    for event in reversed(session.events):    
        if event.author == "user":

            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        user_text_parts.append(part.text)

                    inline = getattr(part, "inline_data", None)
                    if inline is not None and getattr(inline, "data", None):
                        inline_attachments.append(part)

            delta = getattr(event.actions, "artifact_delta", None) if event.actions else None
            if delta:
                for name, ver in delta.items():
                    artifacts_delta.setdefault(name, ver)
            
            break

    user_text = "\n".join(user_text_parts)

    input_artifacts = [
        InputArtifact(name=name, version=ver)
        for name, ver in artifacts_delta.items()
    ]

    logger.info(
        "run_summarizer: user_text_len=%d artifacts_delta=%r",
        len(user_text), artifacts_delta,
    )
    logger.info(
        "run_summarizer: input_artifacts=%r",
        [(a.name, a.version) for a in input_artifacts],
    )

    summarization_output = await ctx.run_node(
        summarizer_agent,
        node_input=UserInput(
            user_query=user_text,
            input_artifacts=input_artifacts
        )
    )

    raw_alternatives = summarization_output.get("alternaties") or []
    alternatives_dict = {alt["name"]: alt["criterias_values"] for alt in raw_alternatives}

    save_path = os.path.join(execution_folder, "alternaties.xlsx")
    pd.DataFrame(alternatives_dict).T.to_excel(save_path)

    return Event(
        output={
            "goal": summarization_output.get("goal"),
            "criterias_names": summarization_output.get("criterias_names")
        },
        state={
            "alternaties": alternatives_dict
        }
    )


@node(rerun_on_resume=True)
async def run_clusterer(ctx: Context, node_input: dict[str, list[str] | str]):

    state = ctx.state
    summarization_output = state.get("summarization_output") or {}
    criterias_names = node_input.get("criterias_names") or summarization_output["criterias_names"] or []

    goal = node_input.get("goal") or summarization_output["goal"]
    if goal is None:
        raise ValueError("run_decompositor: отсутствует 'goal' в node_input")

    clusterer_output = await ctx.run_node(
        clusterer_agent,
        node_input=ClustererInput(
            criterias_names=criterias_names
        )
    )

    criteria_clusters_names = [item.get("cluster_name") for item in clusterer_output.get("clusters")]
    
    clusters = {GOAL_KEY: [goal], CLUSTERS_KEY: criteria_clusters_names}

    clusters.update({
        g["cluster_name"]: g["criterias_names"]
        for g in (clusterer_output.get("clusters") or [])
    })

    experts_criterias_tasks: list[dict] = []

    for cluster_i, objects_i in clusters.items():
        for cluster_j, objects_j in clusters.items():

            if cluster_i in (GOAL_KEY, CLUSTERS_KEY):
                continue
            if cluster_j == CLUSTERS_KEY:
                continue

            for node_object in objects_j:
                experts_criterias_tasks.append({
                    "compared_cluster": cluster_i,
                    "compared_objects": objects_i,
                    "node_object": node_object,
                    "node_cluster": cluster_j,
                })

    return Event(
        output={
            "clusters": clusters,
            "criteria_clusters_names": criteria_clusters_names,
            "experts_criterias_tasks": experts_criterias_tasks,
        },
        state={
            "clusters": clusters,
            "criteria_clusters_names": criteria_clusters_names,
            "experts_criterias_tasks": experts_criterias_tasks,
        }
    )        


@node(rerun_on_resume=True)
async def run_weighing(ctx: Context, node_input: dict):

    state = ctx.state
    execution_folder = _get_execution_folder(state)

    clusters = node_input.get("clusters") or state.get("clusters") or {}
    criteria_clusters_names = node_input.get("criteria_clusters_names") or state.get("criteria_clusters_names") or []
    experts_criterias_tasks = node_input.get("experts_criterias_tasks") or state.get("experts_criterias_tasks") or []
    experts_clusters_tasks = node_input.get("experts_clusters_tasks") or state.get("experts_clusters_tasks") or []

    semaphore = DynamicHardwareSemaphore()

    async def run_single_expert(task):
        async with semaphore:
            res = await ctx.run_node(
                expert_agent,
                node_input=ExpertInput(**task),
                use_sub_branch=True
            )
            return res

    criterias_tasks = [run_single_expert(t) for t in experts_criterias_tasks]
    criterias_results = await asyncio.gather(*criterias_tasks, return_exceptions=True)

    influence_matrix: dict[str, dict[str, int]] = {}
    unweighted_supermatrix: dict[str, dict[str, float]] = {}

    for i, res in enumerate(criterias_results):
        
        if isinstance(res, Exception):
            raise RuntimeError("expert task #%d failed: %s", i, res)

        pv = res.get("priority_vector")
        node_object = next(iter(pv))

        if pv and node_object not in unweighted_supermatrix:
            unweighted_supermatrix.update(pv)
        else:
            unweighted_supermatrix[node_object].update(pv[node_object])

        iv = res.get("influence_vector")
        if iv and node_object not in influence_matrix:
            influence_matrix.update(iv)
        else:
            influence_matrix[node_object].update(iv[node_object])


    criteria_influence_matrix = _build_dataframe(influence_matrix, clusters)
    criteria_influence_matrix.to_excel(os.path.join(execution_folder, "criteria_influence_matrix.xlsx"))

    cluster_influence_matrix = (
        criteria_influence_matrix.groupby(level=0).max()
        .T.groupby(level=0).max()
        .T
    )
    cluster_influence_matrix.to_excel(os.path.join(execution_folder, "cluster_influence_matrix.xlsx"))

    clusters_weights: dict[str, dict[str, float]] = {}

    if len(criteria_clusters_names) > 1:    

        experts_clusters_tasks: list[dict] = []

        for cluster_i, objects_i in clusters.items():
            for cluster_j, objects_j in clusters.items():
    
                if cluster_i != CLUSTERS_KEY:
                    continue
                if cluster_j not in (CLUSTERS_KEY, GOAL_KEY):
                    continue

                for node_object in objects_j:

                    if cluster_j == GOAL_KEY:
                        influence_vector = cluster_influence_matrix.loc[:, cluster_j]
                    else:
                        influence_vector = cluster_influence_matrix.loc[:, node_object]

                    influence_vector = influence_vector.loc[objects_i]
                    
                    experts_clusters_tasks.append({
                        "compared_cluster": cluster_i,
                        "compared_objects": influence_vector.to_dict(),
                        "node_object": node_object,
                        "node_cluster": cluster_j,
                    })

        clusters_tasks = [run_single_expert(t) for t in experts_clusters_tasks]
        clusters_results = await asyncio.gather(*clusters_tasks, return_exceptions=True)

        for i, res in enumerate(clusters_results):

            if isinstance(res, Exception):
                raise RuntimeError("expert task #%d failed: %s", i, res)

            wv = res.get("priority_vector")
            if wv:
                clusters_weights.update(wv)
    
    return Event(
        output={
            "criteria_clusters": criteria_clusters_names,
            "influence_matrix": influence_matrix,
            "unweighted_supermatrix": unweighted_supermatrix,
            "clusters_weights": clusters_weights,
        },
        state={
            "criteria_clusters": criteria_clusters_names,
            "influence_matrix": influence_matrix,
            "unweighted_supermatrix": unweighted_supermatrix,
            "clusters_weights": clusters_weights,
        }
    )


@node(rerun_on_resume=True)
async def run_anp(ctx: Context, node_input: dict[str, dict[str, float]]):

    state = ctx.state
    execution_folder = _get_execution_folder(state)

    goal = state.get("summarization_output") or None
    clusters = state.get("clusters") or {}
    criteria_clusters = node_input.get("criteria_clusters") or state.get("criteria_clusters") or []
    unweighted_supermatrix = node_input.get("unweighted_supermatrix") or state.get("unweighted_supermatrix") or {}
    cluster_weights = node_input.get("clusters_weights") or state.get("clusters_weights") or {}

    supermatrix = _build_dataframe(unweighted_supermatrix, clusters)

    # Устранение нулевых слотбцов
    zero_cols = np.isclose(supermatrix.abs().sum(axis=0), 0.0)
    row_lvl2 = supermatrix.index.get_level_values(1)
    col_lvl2 = supermatrix.columns.get_level_values(1)
    same_name_mask = row_lvl2.to_numpy()[:, None] == col_lvl2.to_numpy()[None, :]
    final_mask = same_name_mask & zero_cols.to_numpy()[None, :]
    supermatrix.values[final_mask] = 1.0
    
    supermatrix.to_excel(os.path.join(execution_folder, "unweighted_supermatrix.xlsx"))

    if cluster_weights:
        cluster_weights_df = pd.DataFrame(cluster_weights)
        cluster_weights_df.rename(columns={goal: GOAL_KEY})

    weights = ANP(
        unweighted_supermatrix=supermatrix,
        cluster_weights=cluster_weights_df,
        criteria_clusters=criteria_clusters
    )

    save_path = os.path.join(execution_folder, "criteria_weights.xlsx")
    weights.to_frame("weight").to_excel(save_path)

    return Event(
        output=weights.to_dict(),
        state={"weights": weights.to_dict()}
    )


@node(rerun_on_resume=True)
async def run_vikor(ctx: Context, node_input: dict[str, float]):

    state = ctx.state
    execution_folder = _get_execution_folder(state)

    alternatives_dict = state.get("alternatives") or {}
    summarization_output = state.get("summarization_output") or {}
    weights_dict = node_input or state.get("weights") or {}

    if not alternatives_dict:
        raise ValueError("run_vikor: 'alternatives' пуст")
    if not weights_dict:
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
        "decomposition_result": state.get("clusterer_output"),
        "final_verdict": state.get("final_verdict")
    }

    report = await ctx.run_node(
        reporter_agent,
        node_input=input_data
    )

    save_path = os.path.join(execution_folder, "report.md")
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(report if isinstance(report, str) else str(report))

    return Event(message="Workflow is ended")