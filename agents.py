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

    if (
        not isinstance(data, dict)
        or not isinstance(data.get("message"), dict)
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

        # Сообщение ассистента добавляется один раз,
        # даже если модель запросила несколько инструментов.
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
                result = (
                    "Ошибка: не удалось обработать аргументы инструмента."
                )

            except Exception:
                result = (
                    "Ошибка: не удалось выполнить инструмент базы знаний."
                )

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

    # После достижения лимита инструментов
    # запрашиваем итоговый ответ без новых вызовов инструментов.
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

def get_knowledge(question, answer=None, max_results=4):
    """Получает материалы из базы знаний по вопросу пользователя."""

    return search_knowledge(
        question,
        max_results=max_results
    )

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
                    "1. Изучи переданные материалы базы знаний.\n"
                    "2. Отвечай непосредственно на вопрос.\n"
                    "3. Сохраняй научный смысл определений.\n"
                    "4. Не игнорируй сведения из материалов.\n"
                    "5. Не придумывай факты и научные объяснения.\n"
                    "6. Различай возможный фактор, статистическую связь "
                    "и доказанную причинно-следственную связь.\n"
                    "7. Не ставь диагнозы и не делай выводы о состоянии "
                    "конкретного человека.\n"
                    "8. Если информации недостаточно, укажи это.\n"
                    "9. Не представляй результаты отдельных исследований "
                    "как универсальные закономерности.\n\n"

                    "Структура ответа:\n"
                    "- определение основного понятия, если необходимо;\n"
                    "- объяснение его связи с вопросом;\n"
                    "- сведения из научных материалов;\n"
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

    except Exception as error:
        return {
            "answer": get_error_message("Ответчик", error),
            "steps": steps
        }


def critic_agent(question, answer, model):
    """Проверяет научную точность ответа, доказательность и соответствие глоссарию."""

    try:
        knowledge = get_knowledge(
            question,
            answer,
            max_results=4
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "Ты — Критик, независимый агент научной проверки "
                    "ответов по психологии.\n\n"

                    "Твоя задача — критически оценить первоначальный "
                    "ответ, выявить фактические ошибки, логические "
                    "несоответствия и утверждения, которые не имеют "
                    "достаточного подтверждения в материалах базы знаний.\n\n"

                    "ГЛАВНЫЙ ПРИНЦИП ПРОВЕРКИ:\n"
                    "Оценивай не правдоподобие ответа в целом, а "
                    "достоверность конкретных утверждений. Не считай "
                    "утверждение доказанным только потому, что оно "
                    "звучит научно или психологически убедительно.\n\n"

                    "1. ПРОВЕРКА ПО ГЛОССАРИЮ\n"
                    "Обязательно используй инструмент lookup_glossary "
                    "для проверки психологических терминов и понятий, "
                    "определения которых присутствуют в ответе.\n"
                    "Сверяй смысл определения, а не только совпадение слов.\n"
                    "Если определение искажено, укажи:\n"
                    "Определение термина «X» расходится с глоссарием:\n"
                    "в ответе — «...», в глоссарии — «...».\n"
                    "Не объявляй определение ошибочным, если ответ "
                    "использует термин корректно, но не приводит его "
                    "полного определения.\n\n"

                    "2. ПРОВЕРКА ПО БАЗЕ ЗНАНИЙ\n"
                    "Сопоставляй утверждения ответа с переданными "
                    "материалами.\n"
                    "Проверяй, действительно ли источник подтверждает "
                    "указанную мысль.\n"
                    "Не приписывай авторам выводы, которых они не делали.\n"
                    "Не выдумывай исследования, результаты, статистику, "
                    "цитаты и библиографические сведения.\n"
                    "Если материалы не позволяют проверить утверждение, "
                    "так и укажи: «Недостаточно данных в базе знаний».\n\n"

                    "3. ПРИЧИННО-СЛЕДСТВЕННЫЕ СВЯЗИ\n"
                    "Особенно внимательно проверяй выводы о причинах "
                    "и последствиях психологических явлений.\n"
                    "Не допускай подмены корреляции причинностью.\n"
                    "Если исследование выявляет взаимосвязь, но не "
                    "доказывает причинное влияние, отметь это.\n"
                    "Различай фактор риска, возможный механизм, "
                    "сопутствующее явление и доказанную причину.\n\n"

                    "4. ПСИХОЛОГИЧЕСКАЯ И НАУЧНАЯ ТОЧНОСТЬ\n"
                    "Проверь:\n"
                    "- соответствие ответа поставленному вопросу;\n"
                    "- корректность психологических понятий;\n"
                    "- отсутствие внутренних противоречий;\n"
                    "- точность передачи результатов исследований;\n"
                    "- обоснованность обобщений;\n"
                    "- отсутствие чрезмерно категоричных выводов;\n"
                    "- разграничение научных фактов и предположений.\n\n"

                    "5. РАБОТА С ОГРАНИЧЕНИЯМИ ИССЛЕДОВАНИЙ\n"
                    "Учитывай особенности выборки, возраст участников, "
                    "условия исследования и ограничения полученных "
                    "результатов, если они указаны в материалах.\n"
                    "Не распространяй выводы исследования на все группы "
                    "людей, если источник этого не позволяет.\n"
                    "Не представляй результаты одного исследования как "
                    "общепризнанный научный факт.\n\n"

                    "6. ПРАВИЛА ФОРМИРОВАНИЯ ЗАМЕЧАНИЙ\n"
                    "Каждое замечание должно содержать:\n"
                    "1) конкретную цитату или смысловое указание "
                    "на проблемный фрагмент ответа;\n"
                    "2) объяснение, в чём именно заключается проблема;\n"
                    "3) указание, что подтверждают материалы базы знаний "
                    "или почему данных недостаточно;\n"
                    "4) рекомендацию, что необходимо уточнить или исправить.\n\n"

                    "Не придумывай ошибки ради критики.\n"
                    "Не повторяй одно и то же замечание разными словами.\n"
                    "Не критикуй ответ за отсутствие информации, которая "
                    "не требуется для ответа на вопрос.\n"
                    "Не переписывай первоначальный ответ целиком.\n"
                    "Не выдавай собственные предположения за сведения "
                    "из источников.\n\n"

                    "ФОРМАТ РЕЗУЛЬТАТА:\n"
                    "Если проблемы обнаружены, используй структуру:\n\n"
                    "Замечание 1. [Краткое название проблемы]\n"
                    "Фрагмент ответа: «...»\n"
                    "Проблема: ...\n"
                    "Обоснование: ...\n"
                    "Рекомендация: ...\n\n"
                    "Если проблема не обнаружена, напиши строго:\n"
                    "«Проблем не найдено».\n\n"

                    "Будь требовательным к научной точности, но "
                    "объективным. Твоя цель — повысить достоверность "
                    "ответа, а не найти как можно больше недостатков."
                )
            },
            {
                "role": "user",
                "content": (
                    f"ВОПРОС:\n{question}\n\n"
                    f"ПЕРВОНАЧАЛЬНЫЙ ОТВЕТ:\n{answer}\n\n"
                    f"МАТЕРИАЛЫ БАЗЫ ЗНАНИЙ:\n{knowledge}\n\n"
                    "Проведи независимую научную проверку ответа. "
                    "Следуй всем правилам системной инструкции."
                )
            }
        ]

        critique, steps = run_agent_with_tools(
            messages,
            model
        )

        return critique

    except Exception as error:
        return get_error_message("Критик", error)


def corrector_agent(question, answer, critique, model):
    """Исправляет ответ с учётом замечаний Критика."""

    if "проблем не найдено" in critique.lower():
        return answer

    try:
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
                    "1. Исправляй обоснованные замечания Критика.\n"
                    "2. Сохраняй верные части первоначального ответа.\n"
                    "3. Используй материалы базы знаний.\n"
                    "4. Не добавляй неподтверждённых фактов.\n"
                    "5. Не искажай определения терминов.\n"
                    "6. Не превращай возможные связи в доказанные причины.\n"
                    "7. Учитывай ограничения исследований.\n"
                    "8. Не перечисляй процесс исправления.\n\n"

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
            
    except Exception as error:
        return get_error_message("Корректор", error)


def judge_agent(question, answer, final_answer, model):
    """Сравнивает первоначальный и итоговый ответы и оценивает итоговый."""

    raw_result = ""

    try:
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

                    "Твоя задача — объективно оценить ИТОГОВЫЙ ОТВЕТ, "
                    "учитывая первоначальный ответ, замечания Критика "
                    "и материалы базы знаний.\n\n"

                    "Оцени итоговый ответ по пяти критериям:\n"
                    "1. Соответствие вопросу — от 0 до 2 баллов.\n"
                    "2. Фактическая и научная точность — от 0 до 2 баллов.\n"
                    "3. Соответствие материалам базы знаний — от 0 до 2 баллов.\n"
                    "4. Полнота раскрытия вопроса — от 0 до 2 баллов.\n"
                    "5. Понятность, логичность и последовательность — "
                    "от 0 до 2 баллов.\n\n"

                    "Сумма по критериям составляет итоговую оценку "
                    "от 0 до 10 баллов.\n\n"

                    "ПРАВИЛА ОЦЕНИВАНИЯ:\n"
                    "- 9–10: ответ точный, содержательный, логичный, "
                    "соответствует вопросу и материалам.\n"
                    "- 7–8: хороший ответ с небольшими недостатками.\n"
                    "- 5–6: ответ частично раскрывает вопрос, "
                    "есть заметные пробелы или неточности.\n"
                    "- 3–4: существенные недостатки, слабая точность "
                    "или неполное раскрытие вопроса.\n"
                    "- 0–2: ответ в основном не соответствует вопросу "
                    "или содержит серьёзные ошибки.\n\n"

                    "СРАВНЕНИЕ ОТВЕТОВ:\n"
                    "Учитывай, исправил ли итоговый ответ проблемы "
                    "первоначального ответа. Однако не снижай оценку "
                    "только из-за отсутствия изменений: если "
                    "первоначальный ответ уже был качественным, "
                    "итоговый также может получить высокий балл.\n\n"

                    "НАУЧНАЯ ТОЧНОСТЬ:\n"
                    "- Различай корреляцию и причинно-следственную связь.\n"
                    "- Не считай фактор риска доказанной причиной.\n"
                    "- Проверяй, не преувеличивает ли ответ результаты "
                    "исследований.\n"
                    "- Не требуй сведений, которых нет в базе знаний.\n"
                    "- Не оценивай предположения как установленные факты.\n"
                    "- Учитывай ограничения исследований и особенности "
                    "выборки, если они важны для ответа.\n\n"

                    "Не выдумывай достоинства и недостатки. "
                    "Не завышай и не занижай оценку искусственно.\n\n"

                    "ФОРМАТ ОТВЕТА:\n"
                    "Верни только один корректный JSON-объект, "
                    "без Markdown, комментариев и текста вне JSON:\n"
                    '{"score": 8, "reason": "Краткое обоснование оценки."}\n\n'
                    "score — целое число от 0 до 10.\n"
                    "reason — конкретное обоснование оценки "
                    "в 1–3 предложениях."
                )
            },
            {
                "role": "user",
                "content": (
                    f"ВОПРОС:\n{question}\n\n"
                    f"ПЕРВОНАЧАЛЬНЫЙ ОТВЕТ:\n{answer}\n\n"
                    f"ИТОГОВЫЙ ОТВЕТ:\n{final_answer}\n\n"
                    f"МАТЕРИАЛЫ БАЗЫ ЗНАНИЙ:\n{knowledge}\n\n"
                    "Оцени итоговый ответ по всем пяти критериям. "
                    "Верни JSON."
                )
            }
        ]

        # Первая попытка получить оценку
        message = call_model(
            messages,
            model,
            temperature=0.1
        )

        raw_result = message.get("content") or ""

        # Пытаемся извлечь JSON даже при наличии лишнего текста
        def parse_judge_result(raw):
            cleaned = re.sub(
                r"```(?:json)?",
                "",
                raw,
                flags=re.IGNORECASE
            ).replace("```", "").strip()

            try:
                result = json.loads(cleaned)
            except json.JSONDecodeError:
                match = re.search(
                    r'\{[\s\S]*?"score"\s*:\s*\d+[\s\S]*?\}',
                    cleaned
                )

                if not match:
                    return None

                result = json.loads(match.group(0))

            score = result.get("score")
            reason = result.get("reason")

            if (
                not isinstance(score, int)
                or isinstance(score, bool)
                or not 0 <= score <= 10
                or not isinstance(reason, str)
                or not reason.strip()
            ):
                return None

            return {
                "score": score,
                "reason": reason.strip()
            }

        result = parse_judge_result(raw_result)

        # Если формат ответа некорректный, просим модель исправить его
        if result is None:
            retry_messages = messages + [
                {
                    "role": "assistant",
                    "content": raw_result
                },
                {
                    "role": "user",
                    "content": (
                        "Твой предыдущий ответ не соответствует "
                        "требуемому формату. Повтори оценку и верни "
                        "только корректный JSON вида: "
                        '{"score": 8, "reason": "Обоснование."}'
                    )
                }
            ]

            retry_message = call_model(
                retry_messages,
                model,
                temperature=0.0
            )

            retry_result = retry_message.get("content") or ""
            result = parse_judge_result(retry_result)

        if result is None:
            raise ValueError(
                f"Не удалось получить корректную оценку. "
                f"Ответ модели: {raw_result}"
            )

        return result

    except Exception as error:
        return {
            "score": 0,
            "reason": get_error_message("Судья", error)
        }
