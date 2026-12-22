from google.adk import Agent

from ..models.clusterer import ClustererInput, ClustererOutput

from ..common.llm import llm_model


AGENT_NAME="clusterer_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

clusterer_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    input_schema=ClustererInput,
    output_schema=ClustererOutput,
    output_key="clusterer_output"
)