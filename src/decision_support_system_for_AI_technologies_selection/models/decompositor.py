from pydantic import BaseModel, Field


class DecompositorInput(BaseModel):

    goals: str | list[str] = Field(description="Цель или цели бизнеса")

    parameters_names: list[str] = Field(description="Параметры альтернатив")


class SubGoal(BaseModel):

    sub_goal: str = Field(description="Задача, необходимая для достижения целей бизнеса")

    justification: str = Field(description="Обоснование, почему выделена данная задача")


class ParameterGroup(BaseModel):

    group_name: str = Field(description="Название выделенной группы параметров")

    parameters: list[str] = Field(description="Параметры данной группы")


class DecompositorOutput(BaseModel):

    sub_goals: list[SubGoal] = Field(description="Список задач для достижения поставленных целей")

    parameters_groups: list[ParameterGroup] = Field(description="Список групп параметров")
