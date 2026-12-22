from pydantic import BaseModel, Field


class ReporterInput(BaseModel):

    summarization_output: dict = Field(description="Извлеченные цель, альтернативы, критерии, вид результата, информация о некомпенсации критериев")

    clusterer_output: dict = Field(description="Выделенные кластеры критериев")

    influence_matrix: dict = Field(description="Матрица взаимовлияния критериев")

    weights: dict = Field(description="Веса критериев")

    final_verdict: dict = Field(description="Финальная оценка альтернатив")