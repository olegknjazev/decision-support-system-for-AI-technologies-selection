import asyncio
from pathlib import Path
from kreuzberg import extract_bytes

from google.adk import Agent
from google.adk.tools import ToolContext

from ..models.technical_writer import InputArtifact, UserInput, SummarizationOutput

from ..common.llm import llm_model


_EXT_TO_MIME = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".odt": "application/vnd.oasis.opendocument.text",
    ".ods": "application/vnd.oasis.opendocument.spreadsheet",
    ".odp": "application/vnd.oasis.opendocument.presentation",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}

def _resolve_mime(name: str, mime_type: str) -> str:
    mime = (mime_type or "").split(";", 1)[0].strip().lower()
    if not mime or mime == "application/octet-stream":
        return _EXT_TO_MIME.get(Path(name).suffix.lower(), "application/octet-stream")
    return mime

async def _read_one(
    req: InputArtifact,
    tool_context: ToolContext,
    per_file_chars: int,
    sem: asyncio.Semaphore,
) -> dict:
    part = await tool_context.load_artifact(filename=req.name, version=req.version)
    if not part or not part.inline_data or not part.inline_data.data:
        return {
            "status": "error",
            "name": req.name,
            "version": req.version,
            "message": "Артефакт не найден или пуст.",
        }

    mime = _resolve_mime(req.name, part.inline_data.mime_type or "")
    
    async with sem:
    
        try:
            result = await extract_bytes(part.inline_data.data, mime_type=mime)

        except Exception as exc:
            return {
                "status": "error",
                "name": req.name,
                "version": req.version,
                "mime_type": mime,
                "message": str(exc),
            }

    text = result.content or ""
    return {
        "status": "ok",
        "name": req.name,
        "version": req.version,
        "mime_type": mime,
        "truncated": len(text) > per_file_chars,
        "content": text[:per_file_chars],
    }

async def read_artifacts(
    artifacts: list[InputArtifact],
    tool_context: ToolContext,
    total_max_chars: int = 40_000,
    max_concurrency: int = 4,
) -> list[dict]:
    """
    Загружает артефакты по имени и версии и извлекает текст.
    Args:
        artifacts - список артефактов (их имена и версии)
        tool_context - состояние сессии (не передавать вручную)
        total_max_chars - максимум символов на выходе после прочтения
        max_concurrency - сколько максимум артефактов читать асинхронно
    """
    if not artifacts:
        return []

    per_file_chars = max(2_000, total_max_chars // len(artifacts))
    sem = asyncio.Semaphore(max_concurrency)
    return await asyncio.gather(
        *[_read_one(req, tool_context, per_file_chars, sem) for req in artifacts]
    )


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
        read_artifacts
    ],
    input_schema=UserInput,
    output_schema=SummarizationOutput,
    output_key="summarization_output"
)