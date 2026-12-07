import json
import re
import requests

from tools import (
    lookup_glossary,
    read_notes,
    search_knowledge,
    TOOLS
)


OLLAMA_URL = "http://localhost:11434/api/chat"
MAX_TOOL_CALLS = 5


def call_model(messages, model, temperature=0.2, tools=None):
    """Отправляет запрос локальной модели Ollama."""

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature
        }
    }

    if tools:
        payload["tools"] = tools

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, dict) or not isinstance(
        data.get("message"), dict
    ):
        raise ValueError("Модель вернула ответ в неизвестном формате.")

    return data["message"]


def execute_tool(name, arguments):
    """Проверяет аргументы и выполняет инструмент базы знаний."""

    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    if not isinstance(arguments, dict):
        return "Ошибка: аргументы инструмента имеют неверный формат."

    if name == "lookup_glossary":
        term = arguments.get("term", "")
        if not isinstance(term, str):
            return "Ошибка: название термина должно быть текстом."
        return lookup_glossary(term)

    if name == "read_notes":
        topic = arguments.get("topic", "")
        if not isinstance(topic, str):
            return "Ошибка: название темы должно быть текстом."
        return read_notes(topic)

    if name == "search_knowledge":
        query = arguments.get("query", "")
        if not isinstance(query, str):
            return "Ошибка: поисковый запрос должен быть текстом."
        return search_knowledge(query)

    return "Неизвестный инструмент."


def run_agent_with_tools(messages, model, max_calls=MAX_TOOL_CALLS):
    """Выполняет цикл вызовов инструментов для агента."""

    steps = []

    for step_number in range(1, max_calls + 1):
        message = call_model(
            messages,
            model,
            temperature=0.2,
            tools=TOOLS
        )

        tool_calls = message.get("tool_calls", [])

        if not tool_calls:
            answer = message.get("content") or (
                "Не удалось сформировать ответ."
            )
            return answer, steps

        # Добавляем сообщение ассистента один раз до обработки вызовов.
        messages.append(message)

        step_tools = []

        for tool_call in tool_calls:
            function = tool_call.get("function", {})
            name = function.get("name", "")
            arguments = function.get("arguments", {})

            try:
                result = execute_tool(name, arguments)
            except (
                ValueError,
                TypeError,
                KeyError,
                json.JSONDecodeError
            ):
                result = "Ошибка: не удалось обработать аргументы инструмента."

            step_tools.append({
                "name": name,
                "args": arguments,
                "result": str(result)
            })

            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": str(result)
            })

        steps.append({
            "step": step_number,
            "tool_calls": step_tools,
            "assistant_content": message.get("content") or ""
        })

    # После пяти шагов просим модель сформировать окончательный ответ.
    message = call_model(
        messages,
        model,
        temperature=0.2
    )

    answer = message.get("content") or (
        "Не удалось завершить формирование ответа."
    )

    return answer, steps


def get_error_message(agent_name, error):
    """Формирует понятное сообщение об ошибке агента."""

    if isinstance(error, requests.exceptions.ConnectionError):
        return f"{agent_name}: нет подключения к Ollama."

    if isinstance(error, requests.exceptions.Timeout):
        return f"{agent_name}: превышено время ожидания ответа модели."

    if isinstance(error, requests.exceptions.HTTPError):
        status_code = (
            error.response.status_code
            if error.response is not None
            else "неизвестен"
        )
        return (
            f"{agent_name}: ошибка HTTP {status_code} "
            "при обращении к модели."
        )

    if isinstance(error, requests.exceptions.RequestException):
        return f"{agent_name}: ошибка при отправке запроса к модели."

    return f"{agent_name}: ошибка обработки данных — {error}"


def answer_agent(question, model):
    """Формирует первоначальный ответ на вопрос пользователя."""

    steps = []

    try:
        knowledge = get_knowledge(question)

        steps.append({
            "step": 0,
            "tool_calls": [{
                "name": "search_knowledge",
                "args": {"query": question},
                "result": knowledge
            }],
            "assistant_content": "Поиск материалов базы знаний."
        })

        messages = [
            {
                "role": "system",
                "content": (
                    "Ты — Ответчик, ИИ-ассистент по психологии.\n"
                    "Дай полноценный ответ на вопрос пользователя "
                    "на русском языке.\n\n"

                    "ОБЯЗАТЕЛЬНЫЕ ПРАВИЛА:\n"
                    "1. Изучи переданные материалы.\n"
                    "2. Отвечай непосредственно на вопрос.\n"
                    "3. Сохраняй смысл определений из глоссария.\n"
                    "4. Не игнорируй сведения из материалов.\n"
                    "5. Не придумывай факты и научные объяснения.\n"
                    "6. Различай возможный фактор, связь и доказанную причину.\n"
                    "7. Если информации недостаточно, укажи это.\n\n"

                    "Структура ответа:\n"
                    "- определение основного понятия, если необходимо;\n"
                    "- объяснение его связи с вопросом;\n"
                    "- важные ограничения и оговорки.\n\n"

                    "Пиши связно, понятно, научно корректно и без повторов."
                )
            },
            {
                "role": "user",
                "content": (
                    f"ВОПРОС:\n{question}\n\n"
                    f"МАТЕРИАЛЫ БАЗЫ ЗНАНИЙ:\n{knowledge}\n\n"
                    "Сформируй законченный ответ."
                )
            }
        ]

        answer, tool_steps = run_agent_with_tools(
            messages,
            model
        )

        steps.extend(tool_steps)

        return {
            "answer": answer,
            "steps": steps
        }

    except (
        requests.exceptions.RequestException,
        ValueError,
        KeyError,
        TypeError
    ) as error:
        return {
            "answer": get_error_message("Ответчик", error),
            "steps": steps
        }


def critic_agent(question, answer, model):
    """Проверяет ответ и сверяет определения с глоссарием."""

    knowledge = get_knowledge(
        question,
        answer,
        max_results=4
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Ты — Критик, отдельный агент проверки научной точности "
                "ответов по психологии.\n\n"

                "Твоя задача — находить фактические ошибки, "
                "противоречия и неподтверждённые утверждения.\n\n"

                "ОБЯЗАТЕЛЬНО используй инструмент lookup_glossary "
                "для проверки определений психологических терминов, "
                "которые присутствуют в ответе.\n"
                "Если определение расходится с глоссарием, укажи:\n"
                "Определение термина «X» расходится с глоссарием:\n"
                "в ответе — «...», в глоссарии — «...».\n\n"

                "Проверь также:\n"
                "1. Соответствие ответа вопросу.\n"
                "2. Противоречия с материалами базы знаний.\n"
                "3. Неподтверждённые утверждения.\n"
                "4. Подмену возможной связи доказанной причиной.\n"
                "5. Чрезмерно категоричные формулировки.\n\n"

                "Не придумывай замечания и не переписывай ответ.\n"
                "Каждое замечание должно относиться к конкретному "
                "утверждению первоначального ответа.\n"
                "Если информации недостаточно, укажи это.\n"
                "Если проблем нет, напиши строго: "
                "«Проблем не найдено»."
            )
        },
        {
            "role": "user",
            "content": (
                f"ВОПРОС:\n{question}\n\n"
                f"ПЕРВОНАЧАЛЬНЫЙ ОТВЕТ:\n{answer}\n\n"
                f"МАТЕРИАЛЫ БАЗЫ ЗНАНИЙ:\n{knowledge}\n\n"
                "Проведи проверку."
            )
        }
    ]

    critique, steps = run_agent_with_tools(
        messages,
        model
    )

    return critique


def corrector_agent(question, answer, critique, model):
    """Исправляет ответ с учётом замечаний Критика."""

    if "проблем не найдено" in critique.lower():
        return answer

    knowledge = get_knowledge(
        question,
        answer,
        max_results=4
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Ты — Корректор ИИ-ассистента по психологии.\n"
                "Подготовь полный окончательный ответ на вопрос.\n\n"

                "ПРАВИЛА:\n"
                "1. Исправляй замечания Критика.\n"
                "2. Сохраняй верные части первоначального ответа.\n"
                "3. Используй материалы базы знаний.\n"
                "4. Не добавляй фактов, которых нет в первоначальном "
                "ответе или материалах проекта.\n"
                "5. Не искажай определения терминов.\n"
                "6. Не превращай возможные связи в доказанные причины.\n"
                "7. Не перечисляй процесс исправления.\n\n"

                "Верни только полный исправленный ответ."
            )
        },
        {
            "role": "user",
            "content": (
                f"ВОПРОС:\n{question}\n\n"
                f"ПЕРВОНАЧАЛЬНЫЙ ОТВЕТ:\n{answer}\n\n"
                f"ЗАМЕЧАНИЯ КРИТИКА:\n{critique}\n\n"
                f"МАТЕРИАЛЫ БАЗЫ ЗНАНИЙ:\n{knowledge}\n\n"
                "Подготовь полный окончательный ответ."
            )
        }
    ]

    message = call_model(
        messages,
        model,
        temperature=0.2
    )

    return message.get("content") or answer


def judge_agent(question, answer, final_answer, model):
    """Сравнивает первоначальный и итоговый ответы."""

    knowledge = get_knowledge(
        question,
        final_answer,
        max_results=4
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Ты — Судья, независимый эксперт по оценке "
                "качества ответов психологического ИИ-ассистента.\n\n"

                "Сравни первоначальный и итоговый ответы.\n"
                "Оцени, насколько итоговый ответ лучше первоначального.\n\n"

                "Используй пять критериев:\n"
                "1. Соответствие вопросу.\n"
                "2. Фактическая точность.\n"
                "3. Соответствие материалам базы знаний.\n"
                "4. Полнота ответа.\n"
                "5. Понятность и логичность.\n\n"

                "Общий балл — от 1 до 10.\n"
                "1–5 баллов — итоговый ответ не стал лучше.\n"
                "6–10 баллов — итоговый ответ стал лучше.\n\n"

                "Верни только JSON следующего вида:\n"
                '{"score": 8, "reason": "Одно предложение с обоснованием"}'
            )
        },
        {
            "role": "user",
            "content": (
                f"ВОПРОС:\n{question}\n\n"
                f"ПЕРВОНАЧАЛЬНЫЙ ОТВЕТ:\n{answer}\n\n"
                f"ИТОГОВЫЙ ОТВЕТ:\n{final_answer}\n\n"
                f"МАТЕРИАЛЫ ДЛЯ ОЦЕНКИ:\n{knowledge}"
            )
        }
    ]

    try:
        message = call_model(
            messages,
            model,
            temperature=0.2
        )

        raw_result = message.get("content") or ""

        cleaned_result = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw_result.strip(),
            flags=re.IGNORECASE
        )

        result = json.loads(cleaned_result)

        score = result.get("score")
        reason = result.get("reason")

        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or not 1 <= score <= 10
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("Неверный формат оценки.")

        return {
            "score": score,
            "reason": reason
        }

    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return {
            "score": 0,
            "reason": raw_result if "raw_result" in locals() else ""
        }