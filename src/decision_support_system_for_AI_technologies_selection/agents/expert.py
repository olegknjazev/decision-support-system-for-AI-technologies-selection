import uuid
from typing import Literal

from google.adk import Agent
from google.adk.tools import ToolContext

from ..common.llm import llm_model
from ..models.expert import ExpertInput, ExpertOutput
from ..mcdm.bwm import BWM
from ..common.keys import GOAL_KEY


QUESTION_SKELETONS = {
    "other_clusters": {
        "influences": lambda x, cx, z, cz: f'Влияет ли объект "{x}" из кластера "{cx}" на объект "{z}" из кластера "{cz}"',
        "the_best": lambda x, cx, z, cz: f'Какой из объектов "{x}" из кластера "{cx}" сильнее всего влияет на объект "{z}" из кластера "{cz}"?',
        "the_worst": lambda x, cx, z, cz: f'Какой из объектов "{x}" из кластера "{cx}" слабее всего влияет на объект "{z}" из кластера "{cz}"?',
        "best_to_others": lambda x, b, c, z, cz: f'Насколько наиболее влияющий объект "{b}" из кластера "{c}" относительно объекта "{x}" из того же кластера сильнее влияет на объект "{z}" из кластера "{cz}"?',
        "others_to_worst": lambda x, w, c, z, cz: f'Насколько объект "{x}" из кластера "{c}" относительно наименее влияющего объекта "{w}" из того же кластера сильнее влияет на объект "{z}" из кластера "{cz}"?',
    },
    GOAL_KEY: {
        "influences": lambda x, cx, z: f'Нужно ли рассматривать объект "{x}" из кластера "{cx}" при выборе альтернатив с целью "{z}"',
        "the_best": lambda x, cx, z: f'На какой из объектов "{x}" из кластера "{cx}" в первую очередь нужно обратить внимание при выборе альтернатив с целью "{z}"?',
        "the_worst": lambda x, cx, z: f'На какой из объектов "{x}" из кластера "{cx}" в последнюю очередь нужно обратить внимание при выборе альтернатив с целью "{z}"?',
        "best_to_others": lambda x, b, c, z: f'Насколько сильно самый важный объект "{b}" из кластера "{c}" важнее рассматривать относительно объекта "{x}" из того же кластера при выборе альтернатив с целью "{z}"?', 
        "others_to_worst": lambda x, w, c, z: f'Насколько сильно объект "{x}" из кластера "{c}" важнее рассматривать относительно наименее важного объекта "{w}" из того же кластера при выборе альтернатив с целью "{z}"?', 
    },
}


def set_objects(
    compared_cluster: str,
    compared_objects: list[str],
    node_object: str,
    node_cluster: str,
    tool_context: ToolContext,
) -> dict:
    """
    Инструмент для записи входящих объектов.
    
    """

    try:

        state = tool_context.state
        expert_id = f"expert_{uuid.uuid4().hex[:8]}"
        s = {}

        s["compared_cluster"] = compared_cluster
        s["compared_objects"] = compared_objects
        s["node_object"] = node_object
        s["node_cluster"] = node_cluster
        s["key"] = GOAL_KEY if node_cluster == GOAL_KEY else "other_clusters"
        s["question_idx"] = 0
        s["questions"] = []
        s["influences"] = {}
        s["the_best"] = {}
        s["the_worst"] = {}
        s["best_to_others"] = {}
        s["others_to_worst"] = {}
        s["influence_vector"] = {}

        state[expert_id] = s

        return {"status": "success", "expert_id": expert_id}
    
    except Exception as e:
        return {
            "status": "failed",
            "error": str(e),
        }


def get_question(expert_id: str, tool_context: ToolContext) -> str:
    """
    Инструмент для получения вопроса.

    """
    s = tool_context.state[expert_id]

    compared_cluster = s["compared_cluster"]
    compared_objects = s["compared_objects"]
    node_object = s["node_object"]
    node_cluster = s["node_cluster"]

    key = s["key"]

    influences = s.get("influences")
    best = s.get("the_best")
    worst = s.get("the_worst")
    best_to_others = s.get("best_to_others")
    others_to_worst = s.get("others_to_worst")
    questions = s.get("questions")
    question_idx = s.get("question_idx")
    influence_vector = s.get("influence_vector")

    if questions:
        if question_idx == len(questions):
            s["questions"] = []
            s["question_idx"] = 0

        else:
            question = s["questions"][question_idx]
            s["question_idx"] += 1
            return question

    if not influences:

        params = {
            'cx': compared_cluster,
            'z': node_object,
        }
        if key == "other_clusters":
            params['cz'] = node_cluster

        for obj in compared_objects:
            params['x'] = obj
            question = QUESTION_SKELETONS[key]["influences"](**params)
            questions.append(question)

        s["questions"] = questions
        first_question = questions[question_idx]
        s["question_idx"] += 1

        return first_question

    if not influence_vector:

        iv = {}
        verdict_translation = {
            "нет зависимости": 0,
            "есть зависимость": 1,
        }
        iv[node_object] = {
            k: verdict_translation[assessment["verdict"]] 
            for k, assessment in influences.items()
        }
        s["influence_vector"] = iv

        objects_with_influence = [name for name, val in iv[node_object].items() if val == 1]
        
        if len(compared_objects) != len(objects_with_influence):
            compared_objects = objects_with_influence
            s["compared_objects"] = objects_with_influence

    if len(compared_objects) < 2:
        return "Вопросы исчерпаны."

    if not best:

        params = {
            'x': compared_objects,
            'cx': compared_cluster,
            'z': node_object
        }
        if key == "other_clusters":
            params['cz'] = node_cluster

        question = QUESTION_SKELETONS[key]["the_best"](**params)
        
        return question

    best_name = next(iter(best))

    if not worst:

        params = {
            'x': compared_objects,
            'cx': compared_cluster,
            'z': node_object
        }
        if key == "other_clusters":
            params['cz'] = node_cluster

        question = QUESTION_SKELETONS[key]["the_worst"](**params)
        
        return question

    worst_name = next(iter(worst))

    if not best_to_others:

        if others_to_worst.get(best_name):
            best_to_others[worst_name] = others_to_worst.get(best_name)
            s["best_to_others"][worst_name] = others_to_worst.get(best_name)

        params = {
            'c': compared_cluster,
            'z': node_object,
            'b': best_name,
        }
        if key == "other_clusters":
            params['cz'] = node_cluster

        for obj in compared_objects:
            if obj == best_name:
                continue
            if best_to_others.get(worst_name) and obj == worst_name:
                continue
            params['x'] = obj
            question = QUESTION_SKELETONS[key]["best_to_others"](**params)
            questions.append(question)

        if questions:
            s["question_idx"] = 0
            s["questions"] = questions
            first_question = questions[question_idx]
            s["question_idx"] += 1

            return first_question
    
    if not others_to_worst:

        if best_to_others.get(worst_name):
            others_to_worst[best_name] = best_to_others.get(worst_name)
            s["others_to_worst"][best_name] = best_to_others.get(worst_name)

        params = {
            'c': compared_cluster,
            'z': node_object,
            'w': worst_name,
        }
        if key == "other_clusters":
            params['cz'] = node_cluster

        for obj in compared_objects:
            if obj == worst_name:
                continue
            if others_to_worst.get(best_name) and obj == best_name:
                continue
            params['x'] = obj
            question = QUESTION_SKELETONS[key]["others_to_worst"](**params)
            questions.append(question)

        if questions:
            s["question_idx"] = 0
            s["questions"] = questions
            first_question = questions[question_idx]
            s["question_idx"] += 1

            return first_question

    return "Вопросы исчерпаны."


def set_assessment(
    expert_id: str,
    type_: Literal[
        "influences",
        "the_best",
        "the_worst",
        "best_to_others",
        "others_to_worst",
    ],
    object_: str,
    question: str,
    verdict: Literal[
        "нет зависимости",
        "есть зависимость",
    ] | Literal[
        "наиболее влиятельный",
        "наименее влиятельный",
    ] | Literal[
        "одинаковая важность",
        "слабое превосходство",
        "умеренное превосходство",
        "сильное превосходство",
        "абсолютное превосходство",
    ],
    reason: str,
    tool_context: ToolContext,
) -> str:
    """
    Инструмент для фиксации ответа на вопрос.

    Args:
        type_ - тип вопроса:
            1) "influences" - если спрашивалось о наличии влияния,
            2) "the_best" - о том, какой из объектов самый важный,
            3) "the_worst" - о том, какой из объектов наименее важный,
            4) "best_to_others" - о сравнении объекта с наилучшим,
            5) "others_to_worst" - о сравнении объекта с наихудшим,
        ],
        object_ - имя объекта в зависимости от вопроса:
            1) если спрашивалось о наличии влияния объекта - имя этого объекта,
            2) о том, какой из объектов best - имя best, который ты определил,
            3) о том, какой из объектов worst - имя worst, который ты определил,
            4) о сравнении best to others - имя объекта other,
            5) осравнении others to worst - также имя объекта other.
        question - вопрос дословно, который тебе задали,
        verdict - твой ответ на вопрос в зависимости от него:
            1) "нет зависимости", "есть зависимость" - если спрашивалось о наличии влияния,
            2) "наиболее влиятельный", "наименее влиятельный" - если спрашивалось о best или worst соответственно,
            3) "одинаковая важность", "слабое превосходство", "умеренное превосходство", "сильное превосходство", "абсолютное превосходство" - если спрашивалось о best to others или о others to worst.
        reason - объяснение, почему ты выбрат именно такой ответ.

    """
    s = tool_context.state[expert_id]

    try:            
        s[type_][object_] = {
            "question": question,
            "verdict": verdict,
            "reason": reason,
        }

        return {
            "status": "success"
        }

    except Exception as e:
        return {
            "status": "failed",
            "error": str(e)
        }
    

def get_output(expert_id: str, tool_context: ToolContext) -> dict:
    """
    Инстурмент для получения окончательного ответа.
    
    """
    s = tool_context.state[expert_id]

    criterias = s["compared_objects"]
    node_object = s["node_object"]
    influence_vector = s.get("influence_vector")

    if len(criterias) > 1:

        try:
            best = next(iter(s["the_best"]))
            worst = next(iter(s["the_worst"]))
            best_to_others = {k: assessment["verdict"] for k, assessment in s["best_to_others"].items()}
            others_to_worst = {k: assessment["verdict"] for k, assessment in s["others_to_worst"].items()}
        except:
            return "Получены ответы не на все вопросы. Вернитесь к функции get_question"

        best_to_others[best] = "одинаковая важность"
        others_to_worst[worst] = "одинаковая важность"

        bwm_result = BWM(
            criterias,
            best,
            worst,
            best_to_others,
            others_to_worst
        )

        status = bwm_result["status"]
        
        if status == "failed":
            return bwm_result

        priority_vector = {node_object: bwm_result["weights"]}
        for criteria in influence_vector[node_object]:
            if influence_vector[node_object][criteria] == 0:
                priority_vector[node_object][criteria] = 0

    else:
        priority_vector = influence_vector.copy()

    return {
        "influence_vector": influence_vector,
        "priority_vector": priority_vector,
    }


def _get_instruction() -> str:

    intro = """
    Ты - эксперт, проводящий сравнения объектов в рамках получения их весов с помощью меотда наилучшго-наихудшего (BWM).
    Тебе необходимо отвечать на заданные тебе вопросы и фиксировать ответы на них.
    """

    algorithm = """
    Твой алгоритм работы:
        1. Вызываешь `set_objects` для фиксации переданных тебе переменных. Всегда выполняешь данный пункт первым, иначе остальные шаги будет сделать невозможно;
        2. Вызываешь `get_question` для получения вопроса;
        3. Анализируешь его, размышляешь над ответом;
        4. Вызываешь `set_assessment` для фиксации ответа на вопрос;
        5. Повторяешь все с шага 3 до того момента, когда закончатся вопросы;
        6. Вызываешь `get_output` для получения вектора влияния и вектора приоритетов;
        7. Если вызов этого инструмента вернул ошибку, то это значит, что твои оценки не прошли проверку согласованности. Ты получишь отклонения твоих оценок от условия согласованности. Необходимо пересмотреть свои оценки на основе полученных отклонений и через `set_assessment` зафиксировать другую оценку. Отдавай предпочтения в изменении тех оценок, которые дали наибольшее расхождение.
        8. Если инструмент отработал без ошибок, то выдаешь окончательный ответ.
    """

    basic_rules = """
    Правила:
    - Следуй по алгоритму строго в заданном порядке;
    - Не выдумывай названий объектов, кластеров, которых нет в переданных тебе данных;
    - Чтобы ответить на вопрос всегда нужно сначала написать размышления, потом предлагать ответ;
    - Количество объектов для сравнения может быть равным единице. Не пугайся этого, а следуй тому же алгоритму;
    - Сигнал о том, что вопросы исчерпны, ты получишь после вызова get_question на определенном шаге. Только после получения данного сигнала переходи к get_output;
    - Не передавай вручную tool_context в свои инструменты;
    - Передаешь свой expert_id, полученный после вызова set_objects, во все инструменты, которым он необходим;
    """

    return "\n\n".join([intro, algorithm, basic_rules])


AGENT_NAME="expert_agent"
AGENT_DESCRIPTION="The Expert Agent that does a pairwise comparison to get a weights of compared objects"
AGENT_INSTRUCTION=_get_instruction()

expert_agent = Agent(
    model=llm_model,
    name=AGENT_NAME,
    description=AGENT_DESCRIPTION,
    instruction=AGENT_INSTRUCTION,
    tools=[
        get_question,
        get_output,
        set_assessment,
        set_objects,
    ],
    input_schema=ExpertInput,
    output_schema=ExpertOutput,
)