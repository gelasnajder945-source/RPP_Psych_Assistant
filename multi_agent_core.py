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
    # Шаг 1. Ответчик формирует первоначальный ответ.
    answer_result = answer_agent(question, model)

    answer = answer_result["answer"]
    answer_steps = answer_result["steps"]

    # Если Ответчик не справился, остальные агенты не вызываются.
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
    critique = critic_agent(
        question,
        answer,
        model
    )

    # Шаг 3. Корректор исправляет ответ с учётом замечаний.
    final_answer = corrector_agent(
        question,
        answer,
        critique,
        model
    )

    # Шаг 4. Судья оценивает первоначальный и итоговый ответы.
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