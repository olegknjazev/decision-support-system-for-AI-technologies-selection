from typing import Literal
from pydantic import BaseModel, Field, field_validator


class InputArtifact(BaseModel):

    name: str = Field(description="Имя артефакта")

    version: int | None = Field(default=None, description="Версия артефакта")


class UserInput(BaseModel):

    user_query: str = Field(description="Текст запроса пользователя")

    input_artifacts:  list[InputArtifact] = Field(description="Список приложенных артефактов", default_factory=list)


class Alternative(BaseModel):

    name: str = Field(description="Название альтернативы")

    criterias_values: dict[str, tuple[float, ...]] = Field(description="Значения параметров альтернативы")


class SummarizationOutput(BaseModel):

    goal: str = Field(description="Цель бизнеса")

    criterias_names: list[str] = Field(description="Названия критериев альтернатив")

    alternatives: list[Alternative] = Field(description="Список альтернатив")

    v: float = Field(default=0.5, description="Параметр для VIKOR, регулирующий компенсацию критериев альтернатив")

    regime: Literal["alpha", "gamma"] = Field(default="alpha", description="Вид результата оценки")

    @field_validator("v")
    @classmethod
    def validate_v(cls, v: float) -> float:
        allowed = {0.0, 0.5, 1.0}
        if v not in allowed:
            raise ValueError(f"v должно быть одним из {allowed}, получено {v}")
        return v