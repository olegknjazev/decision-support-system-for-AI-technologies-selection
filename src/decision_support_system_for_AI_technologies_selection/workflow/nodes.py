import asyncio

from google.adk import Context, Event
from google.adk.workflow import node

from decision_support_system_for_AI_technologies_selection.agents.decompositor.agent import decompositor_agent


@node(rerun_on_resume=True, parallel_worker=True)
async def run_weighing(ctx: Context, node_input: str):

    semaphore = asyncio.Semaphore()
    
    
    yield Event(output={})