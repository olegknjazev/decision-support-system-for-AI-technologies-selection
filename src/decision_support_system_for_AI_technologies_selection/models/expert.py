from pydantic import BaseModel, Field


class ExpertInput(BaseModel):

    criterias: list[str] = Field(description="Параметры альтернатив, на основе которых эксперут необходимо заполнить матрицу парных сравнений")

    node_criteria: str = Field(description="Параметр, относительно которого будет производиться сравнение")


class ExpertOutput(BaseModel):

    vector: list[float] = Field(description="Вектор приоритетов, полученный после заполнения матрицы парных сравнений и проверки матрицы на согласованность")