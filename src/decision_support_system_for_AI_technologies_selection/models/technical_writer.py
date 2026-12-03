from typing import Union
from pydantic import BaseModel, Field


class InputArtifact(BaseModel):

    name: str = Field(description="Имя артефакта")

    bytes_: bytes = Field(description="Сырые байты артефакта")

    mime_type: str = Field(description="Формат артефакта")


class UserInput(BaseModel):

    user_query: str = Field(description="Текст запроса пользователя")

    input_artifacts:  list[InputArtifact] = Field(description="Список приложенных артефактов")


class Alternative(BaseModel):

    name: str = Field(description="Название альтернативы")

    parameters_values: dict[str, Union[int, float]] = Field(description="Значения параметров альтернативы")


class SummarizationOutput(BaseModel):

    goals: str | list[str] = Field(description="Суммаризация цели / целей бизнеса")

    parameters_names: list[str] = Field(description="Названия параметров альтернатив")

    alternatives: list[Alternative] = Field(description="Список альтернатив")

    k: Union[0.0, 0.5, 1.0] = Field(description="Параметр для VIKOR, регулирующий компенсацию параметров")