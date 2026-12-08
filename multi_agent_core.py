
from agents import (
    answer_agent,
    critic_agent,
    corrector_agent,
    judge_agent
)


def run_pipeline(question, model, use_judge=True):
    """Запускает последовательную работу четырёх ИИ-агентов."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Вопрос не должен быть пустым.")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("Не выбрана языковая модель.")

    if type(use_judge) is not bool:
        raise TypeError("Параметр use_judge должен быть True или False.")

    # Шаг 1. Ответчик формирует первоначальный ответ.
    answer_result = answer_agent(question, model)

    if (
        not isinstance(answer_result, dict)
        or "answer" not in answer_result
        or "steps" not in answer_result
    ):
        raise TypeError("Ответчик вернул результат неверного формата.")

    answer = answer_result["answer"]
    answer_steps = answer_result["steps"]

    if not isinstance(answer, str) or not isinstance(answer_steps, list):
        raise TypeError("Ответчик вернул данные неверного типа.")

    if answer.startswith("Ответчик:"):
        return {
            "question": question,
            "answer": answer,
            "answer_steps": answer_steps,
            "critique": "Проверка не выполнена.",
            "final": answer,
            "judge": {
                "score": 0,
                "reason": "Ответчик не смог сформировать ответ."
            },
            "changed": False
        }

    # Шаг 2. Критик проверяет первоначальный ответ.
    critique = critic_agent(question, answer, model)

    if not isinstance(critique, str):
        raise TypeError("Критик вернул результат неверного формата.")

    if critique.startswith("Критик:"):
        return {
            "question": question,
            "answer": answer,
            "answer_steps": answer_steps,
            "critique": critique,
            "final": answer,
            "judge": {
                "score": 0,
                "reason": "Проверка остановлена: ошибка Критика."
            },
            "changed": False
        }

    # Шаг 3. Корректор исправляет ответ.
    final_answer = corrector_agent(
        question,
        answer,
        critique,
        model
    )

    if not isinstance(final_answer, str):
        raise TypeError("Корректор вернул результат неверного формата.")

    if final_answer.startswith("Корректор:"):
        return {
            "question": question,
            "answer": answer,
            "answer_steps": answer_steps,
            "critique": critique,
            "final": answer,
            "judge": {
                "score": 0,
                "reason": "Проверка остановлена: ошибка Корректора."
            },
            "changed": False
        }

    # Шаг 4. Судья оценивает итоговый ответ.
    if use_judge:
        judge = judge_agent(
            question,
            answer,
            final_answer,
            model
        )
    else:
        judge = {
            "score": 0,
            "reason": "Оценка Судьи отключена."
        }

    return {
        "question": question,
        "answer": answer,
        "answer_steps": answer_steps,
        "critique": critique,
        "final": final_answer,
        "judge": judge,
        "changed": final_answer != answer
    }
