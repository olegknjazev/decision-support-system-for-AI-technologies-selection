from pydantic import BaseModel, Field


class ClusterWeigherInput(BaseModel):

    clusters: dict[str, list[str]] = Field(description="Список выделенных кластеров и входящих в них параметров")


class ClusterWeigherOutput(BaseModel):

    influence_matrix: dict[str, dict[str, float]] = Field(description="Матрица влияния кластеров")