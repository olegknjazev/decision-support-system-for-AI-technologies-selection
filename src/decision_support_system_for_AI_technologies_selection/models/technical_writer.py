from typing import Literal
from pydantic import BaseModel, Field, field_validator


class InputArtifact(BaseModel):

    name: str = Field(description="Имя артефакта")

    bytes_: bytes = Field(description="Сырые байты артефакта")

    mime_type: str = Field(description="Формат артефакта")


class UserInput(BaseModel):

    user_query: str = Field(description="Текст запроса пользователя")

    input_artifacts:  list[InputArtifact] = Field(description="Список приложенных артефактов")


class Alternative(BaseModel):

    name: str = Field(description="Название альтернативы")

    parameters_values: dict[str, tuple[float]] = Field(description="Значения параметров альтернативы")


class SummarizationOutput(BaseModel):

    goals: list[str] = Field(description="Суммаризация цели / целей бизнеса")

    parameters_names: list[str] = Field(description="Названия параметров альтернатив")

    alternatives: list[Alternative] = Field(description="Список альтернатив")

    v: float = Field(default=0.5, description="Параметр для VIKOR, регулирующий компенсацию параметров альтернатив")

    regime: Literal["alpha", "gamma"]

    @field_validator("v")
    @classmethod
    def validate_v(cls, v: float) -> float:
        allowed = {0.0, 0.5, 1.0}
        if v not in allowed:
            raise ValueError(f"v должно быть одним из {allowed}, получено {v}")
        return v