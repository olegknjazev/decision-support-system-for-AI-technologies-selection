from google.adk import Agent

from ..common.llm import llm_model


AGENT_NAME="reporting_specialist_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

reporting_specialist_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
)