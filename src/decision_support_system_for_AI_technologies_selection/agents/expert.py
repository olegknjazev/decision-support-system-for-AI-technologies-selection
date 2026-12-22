from google.adk import Agent

from ..common.llm import llm_model


def get_question(
    obj_a: str,
    obj_b: str,
    node_obj: str,
    node_cluster: str,
    ) -> str:

    if node_cluster == "goals":
        return f""



AGENT_NAME="expert_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

expert_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
    ],
)