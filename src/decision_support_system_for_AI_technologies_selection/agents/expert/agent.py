from google.adk import Agent


AGENT_NAME="expert_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

expert_agent = Agent(
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
    ],
)