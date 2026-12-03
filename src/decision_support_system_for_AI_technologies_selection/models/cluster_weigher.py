from pydantic import BaseModel, Field


class ClusterWeigherInput(BaseModel):

    clusters: list[str] = Field(description="Список выделенных кластеров")


class ClusterWeigherOutput(BaseModel):

    influence_matrix: list[list[float]] = Field(description="Полученные в веса кластеров")