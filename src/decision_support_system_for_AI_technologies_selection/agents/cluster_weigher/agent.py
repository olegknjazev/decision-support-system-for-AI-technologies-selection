from google.adk import Agent


AGENT_NAME="cluster_weigher_agent"
AGENT_DESCRIPTION=""
AGENT_INSTRUCTION="""

"""

cluster_weigher_agent = Agent(
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
    ],
)