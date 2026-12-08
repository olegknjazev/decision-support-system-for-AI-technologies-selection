from google.adk import Agent

from ..models.decompositor import DecompositorInput, DecompositorOutput

from ..common.llm import llm_model


AGENT_NAME="decompositor_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

decompositor_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    input_schema=DecompositorInput,
    output_schema=DecompositorOutput,
    output_key="decompositor_output"
)