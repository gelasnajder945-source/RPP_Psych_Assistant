
import json
from pathlib import Path

import requests
import streamlit as st

from multi_agent_core import run_pipeline


st.set_page_config(
    page_title="ИИ-ассистент психолога",
    page_icon="🧠",
    layout="wide"
)


OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"


def get_models():
    """Получает список доступных моделей Ollama."""

    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=5)
        response.raise_for_status()

        models = response.json().get("models", [])
        return [item["name"] for item in models]

    except requests.exceptions.RequestException:
        return []


def load_test_questions():
    """Загружает вопросы для проверки ассистента."""

    path = Path(__file__).parent / "test_questions.json"

    try:
        with open(path, "r", encoding="utf-8") as file:
            questions = json.load(file)

        if not isinstance(questions, list):
            return []

        return questions

    except (FileNotFoundError, json.JSONDecodeError):
        return []


def evaluate_keywords(answer, expected_keywords):
    """Проверяет наличие ожидаемых ключевых слов в ответе."""

    answer_lower = answer.lower()

    found = []
    missing = []

    for keyword in expected_keywords:
        if keyword.lower() in answer_lower:
            found.append(keyword)
        else:
            missing.append(keyword)

    total = len(expected_keywords)

    if total == 0:
        return {
            "score": 0,
            "found": found,
            "missing": missing
        }

    score = round(len(found) / total * 100)

    return {
        "score": score,
        "found": found,
        "missing": missing
    }


def show_tool_steps(steps):
    """Показывает действия инструментов базы знаний."""

    if not steps:
        st.write("Инструменты поиска не использовались.")
        return

    for step in steps:
        st.markdown(f"**Шаг {step.get('step', '')}**")

        for tool in step.get("tool_calls", []):
            st.write(f"Инструмент: {tool.get('name', 'Неизвестен')}")
            st.write(f"Аргументы: {tool.get('args', {})}")
            st.write("Результат:")
            st.write(tool.get("result", ""))

        if step.get("assistant_content"):
            st.write(step["assistant_content"])


st.title("🧠 Мультиагентный ИИ-ассистент психолога")

st.write(
    "Тема проекта: психологические механизмы "
    "и факторы поддержания расстройств пищевого поведения."
)

st.info(
    "Ассистент предназначен для учебных и информационных целей. "
    "Он не ставит диагнозы и не заменяет консультацию специалиста."
)


# Настройки приложения
st.sidebar.header("Настройки")

models = get_models()
is_demo_mode = not models

if models:
    model = st.sidebar.selectbox(
        "Выберите модель ИИ",
        models
    )
else:
    model = st.sidebar.selectbox(
        "Выберите модель ИИ",
        ["qwen2.5:3b", "qwen2.5:7b"]
    )

    st.sidebar.warning(
        "Не удалось получить список моделей Ollama. "
        "Проверьте, запущена ли Ollama."
    )

if is_demo_mode:
    st.warning(
        "Вы используете демо-версию. "
        "Полноценная работа четырёх ИИ-агентов доступна "
        "при локальном запуске с Ollama."
    )

show_steps = st.sidebar.checkbox(
    "Показывать шаги поиска информации",
    value=True
)

show_agents = st.sidebar.checkbox(
    "Показывать работу всех агентов",
    value=True
)

use_judge = st.sidebar.checkbox(
    "Использовать оценку Судьи",
    value=True
)


if st.sidebar.button("Очистить историю"):
    st.session_state.history = []
    st.rerun()


if "history" not in st.session_state:
    st.session_state.history = []


# Вкладки приложения
if is_demo_mode:
    chat_tab = st.tabs(["💬 Чат"])[0]
else:
    chat_tab, evaluation_tab = st.tabs(
        ["💬 Чат", "🧪 Оценка качества"]
    )


# Вкладка чата
with chat_tab:

    for item in st.session_state.history:
        with st.chat_message("user"):
            st.write(item["question"])

        with st.chat_message("assistant"):
            st.write(item["final"])

    question = st.chat_input(
        "Введите вопрос по психологии..."
    )

    if question:

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            if is_demo_mode:
                demo_answer = (
                    "Это демонстрационный ответ. В полной локальной версии "
                    "Ответчик формирует ответ по базе знаний, Критик "
                    "проверяет его точность, Корректор вносит исправления, "
                    "а Судья оценивает качество результата. "
                    "Для получения полноценного ответа запустите проект "
                    "локально с Ollama."
                )

                st.info(demo_answer)

                st.session_state.history.append({
                    "question": question,
                    "final": demo_answer
                })

            else:
                with st.spinner("Агенты обрабатывают вопрос..."):

                    try:
                        result = run_pipeline(
                            question,
                            model,
                            use_judge=use_judge
                        )

                        st.subheader("Итоговый ответ")
                        st.write(result["final"])

                        if show_agents:
                            col1, col2 = st.columns(2)

                            with col1:
                                st.subheader("Ответчик")
                                st.write(result["answer"])

                            with col2:
                                st.subheader("Критик")
                                st.write(result["critique"])

                            st.subheader("Корректор")

                            if result["changed"]:
                                st.success("Ответ был изменён.")
                            else:
                                st.info("Изменения не потребовались.")

                        if show_steps:
                            with st.expander("Шаги поиска информации"):
                                show_tool_steps(result["answer_steps"])

                        if use_judge:
                            st.subheader("Оценка Судьи")

                            score = result["judge"]["score"]

                            if score > 0:
                                st.metric(
                                    "Оценка качества",
                                    f"{score}/10"
                                )
                            else:
                                st.warning("Судья не смог выставить оценку.")

                            st.write(result["judge"]["reason"])

                        st.session_state.history.append(result)

                    except requests.exceptions.ConnectionError:
                        st.error(
                            "Не удалось подключиться к Ollama. "
                            "Проверьте, запущена ли программа."
                        )

                    except requests.exceptions.Timeout:
                        st.error(
                            "Превышено время ожидания ответа модели. "
                            "Попробуйте ещё раз."
                        )

                    except Exception as error:
                        st.error(f"Произошла ошибка: {error}")


# Вкладка оценки качества доступна только при локальном запуске
if not is_demo_mode:
    with evaluation_tab:

        st.header("Проверка работы ассистента")

        st.write(
            "Ассистент отвечает на подготовленные вопросы. "
            "Результат проверяется по ожидаемым ключевым словам "
            "и оценке независимого агента Судьи."
        )

        test_questions = load_test_questions()

        if not test_questions:
            st.warning(
                "Файл test_questions.json не найден "
                "или содержит некорректные данные."
            )

        else:
            st.write(
                f"Количество подготовленных вопросов: {len(test_questions)}"
            )

            if st.button("Запустить оценку"):

                evaluation_results = []

                for index, item in enumerate(test_questions, start=1):

                    question = item.get("question", "")
                    expected_keywords = item.get("expected_keywords", [])

                    if not question:
                        continue

                    st.divider()
                    st.subheader(f"Вопрос {index}")
                    st.write(question)

                    with st.spinner("Агенты обрабатывают вопрос..."):

                        try:
                            result = run_pipeline(
                                question,
                                model,
                                use_judge=use_judge
                            )

                            st.markdown("**Итоговый ответ:**")
                            st.write(result["final"])

                            keyword_result = evaluate_keywords(
                                result["final"],
                                expected_keywords
                            )

                            st.markdown("**Проверка ключевых слов:**")

                            st.metric(
                                "Совпадение с ожидаемыми словами",
                                f"{keyword_result['score']}%"
                            )

                            st.write(
                                "Найдено:",
                                ", ".join(keyword_result["found"])
                                if keyword_result["found"]
                                else "Совпадений нет."
                            )

                            if keyword_result["missing"]:
                                st.write(
                                    "Не найдено:",
                                    ", ".join(keyword_result["missing"])
                                )

                            if use_judge:
                                st.markdown("**Оценка Судьи:**")

                                judge_score = result["judge"]["score"]

                                st.write(f"{judge_score}/10")
                                st.write(result["judge"]["reason"])

                            evaluation_results.append({
                                "question": question,
                                "keyword_score": keyword_result["score"],
                                "judge_score": result["judge"]["score"]
                            })

                        except Exception as error:
                            st.error(
                                f"Не удалось проверить вопрос: {error}"
                            )

                if evaluation_results:
                    st.divider()
                    st.subheader("Общие результаты")

                    average_keywords = round(
                        sum(
                            item["keyword_score"]
                            for item in evaluation_results
                        ) / len(evaluation_results)
                    )

                    st.metric(
                        "Средний показатель совпадения ключевых слов",
                        f"{average_keywords}%"
                    )

                    if use_judge:
                        judged_results = [
                            item["judge_score"]
                            for item in evaluation_results
                            if item["judge_score"] > 0
                        ]

                        if judged_results:
                            average_judge = round(
                                sum(judged_results) / len(judged_results),
                                1
                            )

                            st.metric(
                                "Средняя оценка Судьи",
                                f"{average_judge}/10"
                            )
