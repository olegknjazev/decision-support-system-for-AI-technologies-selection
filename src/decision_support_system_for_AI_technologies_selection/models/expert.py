from typing import Literal
from pydantic import BaseModel, Field


class ExpertInput(BaseModel):

    compared_cluster: str | None = Field(default=None, description="Кластер, объекты из которого сравниваются")

    compared_objects: list[str] = Field(description="Параметры альтернатив, на основе которых эксперту необходимо заполнить матрицу парных сравнений")

    node_object: str = Field(description="Узловой параметр, относительно которого будет производиться сравнение")

    node_cluster: str | None = Field(default=None, description="Кластер, в который входит узловой объект")


class ExpertOutput(BaseModel):

    influence_vector: dict[str, dict[str, Literal[0, 1]]] = Field(description="Вектор, отражающий, какие критерии влияют на узловой критерий")

    priority_vector: dict[str, dict[str, float]] = Field(description="Вектор приоритетов клстера по отношению к узловому объекту, полученный после заполнения матрицы парных сравнений и проверки матрицы на согласованность")