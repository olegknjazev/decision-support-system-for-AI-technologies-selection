import asyncio
from pathlib import Path
from kreuzberg import extract_bytes

from google.adk import Agent
from google.adk.tools import ToolContext

from ..models.summarizer import InputArtifact, UserInput, SummarizationOutput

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
    # part = await tool_context.load_artifact(filename=req.name, version=req.version)
    part = await tool_context.load_artifact(filename=req.name)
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
        artifacts - список артефактов (их имена с расширением файла `name` и версии `version`)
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


def _get_instruction() -> str:

    intro = """
    Ты - технический писатель, отвечающий за извлечение из данных тебе документов нужной информации и ее структурирование.
    Твоя область компетенций - методы многокритериального принятия решений, в частности VIKOR.
    Тебе необходимо по приложенным артефактам и ответам пользователя на твои вопросы определить всю необходимую информацию для ранжирования альтернатив.
    """

    algorithm = """
        1. Читаешь приложенные артефакты (`read_artifacts`);
        2. Анализируешь прочитанные артефакты и запрос пользвателя;
        3. Извлекаешь информацию по следующей иерархии:
            1) критерии альтернатив;
            2) наименования альтерантив;
            3) оценки критериев каждой альтернативы;
            4) цель;
            5) компенсация критериев: 
                - разрешима: v = 0.0; 
                - недопустима: v = 1.0;
                - пользователь не знает или некомпенация не важна: v = 0.5.
            6) вид результата оценки:
                - нужно ранжирование всех альтернатив от лучшей к худшей: regime = 'gamma';
                - нужно выделить только лучшие альтернативы: regime = 'alpha'
        4. Если из артефактов или из запроса пользователя нет информации по этим пунктам - задаешь пользователю вопросы в соответствии с отсутствующей информацией;
        5. 
        6. Переводишь оценки критериев альтернатив в соответствии с правилами;
    """

    criteria_conversion_rules = """
    Правила перевода оценок альтернатив:
    - точное число k:               (k, k, k, k);
    - интервал [n, m]:              (n, n, m, m);
    - точное число x с допуском c:  (x-c, x, x, x+c);
    - треугольное число (l, m, u):  (l, m, m, u);
    - бинарное число:               (0, 0, 0, 0) или (1, 1, 1, 1).

    Если критерий оценивается по лингвистичексим термам, то переводишь его значение в соответствии со следующими правилами:
    - "Очень низкий":   (0, 0, 0, 1);
    - "Низкий":         (0, 1, 1, 3);
    - "Ниже среднего":  (1, 3, 3, 5);
    - "Средний":        (3, 5, 5, 7);
    - "Выше среднего":  (5, 7, 7, 9);
    - "Высокий":        (7, 9, 9, 10);
    - "Очень высокий":  (9, 10, 10, 10).
"""

    basic_rules = """
    Правила:
    - Следуй по алгоритму строго в заданном порядке;
    - Не привязывайся к тем термам, которые описаны в инструкции. Оценка критерия может быть опсана другим термом;
    - В своем окончательном ответе в список альтернатив `alternaties` передаешь их имена `name`, имена и значения их критериев после перевода `criterias_values` (в форме словаря);
    - При передаче альтернатив, критериев в окончательный ответ передавай только их названия без технических или специальных символов, разделяя слова пробелом;
    - В поле цели пиши только то, что касается самой цели, и не пиши остальную информацию, касающуюся критериев или альтернатив (их количество названия и так далее);
    """

    return "\n\n".join([intro, algorithm, criteria_conversion_rules, basic_rules])


AGENT_NAME = "summarizer_agent"
AGENT_DESCRIPTION = "Technical writer who can convert unstructured documents, that includes information about the alternatives and goals of firm, into the structured data"
AGENT_INSTRUCTION = _get_instruction()

summarizer_agent = Agent(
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