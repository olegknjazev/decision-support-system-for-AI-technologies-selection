from google.adk import Agent

from ...models.technical_writer import UserInput, SummarizationOutput

from ...common.llm import llm_model


AGENT_NAME="technical_writer_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

technical_writer_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
    ],
    input_schema=UserInput,
    output_schema=SummarizationOutput,
    output_key="technical_writer_output"
)