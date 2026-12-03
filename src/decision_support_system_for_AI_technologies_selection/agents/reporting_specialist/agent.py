from google.adk import Agent


AGENT_NAME="reporting_specialist_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

reporting_specialist_agent = Agent(
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
    ],
)