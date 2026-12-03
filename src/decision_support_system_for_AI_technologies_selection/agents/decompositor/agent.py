from google.adk import Agent


AGENT_NAME="decompositor_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

decompositor_agent = Agent(
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
    ],
)