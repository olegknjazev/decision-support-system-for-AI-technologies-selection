from google.adk import Agent

from ..common.llm import llm_model


AGENT_NAME="cluster_weigher_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

cluster_weigher_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
    ],
)