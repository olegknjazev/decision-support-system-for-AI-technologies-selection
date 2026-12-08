from pydantic import BaseModel, Field


class ExpertInput(BaseModel):

    cluster: str = Field(description="Кластер, объекты из которого сравниваются")

    objects_to_compare: list[str] = Field(description="Параметры альтернатив, на основе которых эксперут необходимо заполнить матрицу парных сравнений")

    node_object: str = Field(description="Узловой параметр, относительно которого будет производиться сравнение")


class ExpertOutput(BaseModel):

    priority_vector: dict[str, dict[str, list[float]]] = Field(description="Вектор приоритетов клстера по отношению к узловому объекту, полученный после заполнения матрицы парных сравнений и проверки матрицы на согласованность")


# class ExpertOutput(BaseModel):

#     cluster: str = Field(description="Кластер, объекты из которого сравнивались")

#     priority_vector: list[float] = Field(description="Вектор приоритетов, полученный после заполнения матрицы парных сравнений и проверки матрицы на согласованность")

#     node_object: str = Field(description="Узловой параметр, относительно которого произвелось сравнение")