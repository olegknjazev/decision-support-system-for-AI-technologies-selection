from google.adk import Agent

import numpy as np
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from ..models.clusterer import ClustererInput, ClustererOutput

from ..common.llm import llm_model


EMBED_MODEL = "intfloat/multilingual-e5-base"

@lru_cache
def _get_embed_model():
    model = SentenceTransformer(EMBED_MODEL)
    return model


def get_clusters(
        criterias_names: list[str],
        distance_threshold: float = 0.14,
        linkage_method: str = "average",
    ) -> dict:
    """
    Инструмент для выделения критериев в кластеры по сходству их векторных представлений

    Args:
        criterias_names - список названий критериев.
    Output:
        Словарь, в котором ключи - лейблы выделенных кластеров, значения - списки критериев.
    """
    model = _get_embed_model()
    embeddings = model.encode(
        [f"query: {c}" for c in criterias_names], normalize_embeddings=True
    )
    # Z = linkage(embeddings, method="average", metric="cosine")

    # labels = _auto_cluster_with_singletons(Z)

    # 2. Строим матрицу слияний по косинусному расстоянию (1 - cosine_similarity)
    condensed_dist = pdist(embeddings, metric="cosine")
    Z = linkage(condensed_dist, method=linkage_method)

    # 3. Разрезаем дендрограмму по порогу расстояния
    # Если threshold >= max(Z[:, 2]), все критерии попадут в один кластер
    labels = fcluster(Z, t=distance_threshold, criterion="distance")

    clusters = {}
    for c, lbl in zip(criterias_names, labels):
        clusters.setdefault(str(lbl), []).append(c)

    return clusters


def _get_instruction() -> str:

    intro = """
    Ты - кластеизатор критериев в рамках метода сетевого анализа (ANP).
    Твоя область компетенций - методы многокритеривального принятия решений, в частности ANP.
    Тебе необходимо объединять предоставленный тебе список критериев в кластеры по их смысловому сходству.
    """

    algorithm = """
    Твой алгоритм работы:
        1. Вызываешь `get_clusters` для получения кластеров;
        2. Анализируешь каждый список критериев во всех кластерах и даешь имена кластерам в зависимости от критериев в них входящих;
        3. Если на твой взгляд какие-то критерии были неверно отнесены к какому-то кластеру или в каком-то из кластеров критерии слишком разнородны, то отнеси эти критерии к нужным кластерам. Если инструмент `get_clusters` выдал адекватное разбиение, то ничего не меняй;
        4. Выдаешь ответ.
    """

    basic_rules = """
    Правила:
    - Следуй по алгоритму строго в заданном порядке;
    - Не выдумывай имен критериев, которых нет в переданных тебе данных;
    - Не перечисляй в названиях кластеров их критерии;
    - Инструмент `get_clusters` может ошибиться в отнесении критериев к кластерам. Твой окончательный ответ должен быть сформулирован на основе анализа и правок в разбиении кластеров, если они необходимы, а не на основе сырого вывода инструмента `get_clusters` (смотри пункт 3 алгоритма работы);
    """

    return "\n\n".join([intro, algorithm, basic_rules])


AGENT_NAME="clusterer_agent"
AGENT_DESCRIPTION="The Clusterer Agent that combines criterias into clusters based on semantic "
AGENT_INSTRUCTION=_get_instruction()

clusterer_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
        get_clusters,
    ],
    input_schema=ClustererInput,
    output_schema=ClustererOutput,
    output_key="clusterer_output"
)