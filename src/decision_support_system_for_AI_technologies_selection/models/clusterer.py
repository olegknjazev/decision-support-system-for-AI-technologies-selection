from pydantic import BaseModel, Field


class ClustererInput(BaseModel):

    criterias_names: list[str] = Field(description="Критерии альтернатив")


class Cluster(BaseModel):

    cluster_name: str = Field(description="Название выделенного кластера критериев")

    criterias_names: list[str] = Field(description="Критерии данного кластера")


class ClustererOutput(BaseModel):

    clusters: list[Cluster] = Field(description="Список кластеров критериев")
