
import pytest

import multi_agent_core as core


def make_answer_result(answer="Первоначальный ответ", steps=None):
    """Создаёт корректный результат Ответчика."""

    return {
        "answer": answer,
        "steps": steps if steps is not None else []
    }


def make_judge_result(score=9, reason="Ответ соответствует критериям."):
    """Создаёт корректный результат Судьи."""

    return {
        "score": score,
        "reason": reason
    }


def mock_successful_agents(monkeypatch):
    """Подменяет агентов успешными ответами."""

    monkeypatch.setattr(
        core,
        "answer_agent",
        lambda question, model: make_answer_result(
            steps=["Материалы найдены"]
        )
    )

    monkeypatch.setattr(
        core,
        "critic_agent",
        lambda question, answer, model: "Замечаний нет"
    )

    monkeypatch.setattr(
        core,
        "corrector_agent",
        lambda question, answer, critique, model: "Исправленный ответ"
    )

    monkeypatch.setattr(
        core,
        "judge_agent",
        lambda question, answer, final, model: make_judge_result()
    )


def test_pipeline_success(monkeypatch):
    """Проверяет успешную работу всех четырёх агентов."""

    mock_successful_agents(monkeypatch)

    result = core.run_pipeline(
        "Тестовый вопрос",
        "test-model"
    )

    assert result["question"] == "Тестовый вопрос"
    assert result["answer"] == "Первоначальный ответ"
    assert result["answer_steps"] == ["Материалы найдены"]
    assert result["critique"] == "Замечаний нет"
    assert result["final"] == "Исправленный ответ"
    assert result["judge"] == make_judge_result()
    assert result["changed"] is True


def test_pipeline_stops_after_answer_error(monkeypatch):
    """Проверяет остановку конвейера при ошибке Ответчика."""

    monkeypatch.setattr(
        core,
        "answer_agent",
        lambda question, model: make_answer_result(
            answer="Ответчик: ошибка"
        )
    )

    def unexpected_call(*args, **kwargs):
        pytest.fail("Следующий агент не должен запускаться")

    monkeypatch.setattr(core, "critic_agent", unexpected_call)
    monkeypatch.setattr(core, "corrector_agent", unexpected_call)
    monkeypatch.setattr(core, "judge_agent", unexpected_call)

    result = core.run_pipeline("Тестовый вопрос", "test-model")

    assert result["final"] == "Ответчик: ошибка"
    assert result["changed"] is False
    assert result["judge"]["score"] == 0


def test_pipeline_stops_after_critic_error(monkeypatch):
    """Проверяет остановку конвейера при ошибке Критика."""

    monkeypatch.setattr(
        core,
        "answer_agent",
        lambda question, model: make_answer_result()
    )

    monkeypatch.setattr(
        core,
        "critic_agent",
        lambda question, answer, model: "Критик: ошибка"
    )

    def unexpected_call(*args, **kwargs):
        pytest.fail("Следующий агент не должен запускаться")

    monkeypatch.setattr(core, "corrector_agent", unexpected_call)
    monkeypatch.setattr(core, "judge_agent", unexpected_call)

    result = core.run_pipeline("Тестовый вопрос", "test-model")

    assert result["final"] == "Первоначальный ответ"
    assert result["changed"] is False
    assert result["judge"]["score"] == 0


def test_pipeline_handles_corrector_error(monkeypatch):
    """Проверяет сохранение исходного ответа при ошибке Корректора."""

    monkeypatch.setattr(
        core,
        "answer_agent",
        lambda question, model: make_answer_result()
    )

    monkeypatch.setattr(
        core,
        "critic_agent",
        lambda question, answer, model: "Есть замечания"
    )

    monkeypatch.setattr(
        core,
        "corrector_agent",
        lambda question, answer, critique, model: "Корректор: ошибка"
    )

    def unexpected_call(*args, **kwargs):
        pytest.fail("Судья не должен запускаться после ошибки Корректора")

    monkeypatch.setattr(core, "judge_agent", unexpected_call)

    result = core.run_pipeline("Тестовый вопрос", "test-model")

    assert result["final"] == "Первоначальный ответ"
    assert result["changed"] is False
    assert result["judge"]["score"] == 0
    assert "Корректор" in result["judge"]["reason"]


def test_pipeline_without_judge(monkeypatch):
    """Проверяет работу конвейера без Судьи."""

    mock_successful_agents(monkeypatch)

    def unexpected_call(*args, **kwargs):
        pytest.fail("Судья не должен запускаться")

    monkeypatch.setattr(core, "judge_agent", unexpected_call)

    result = core.run_pipeline(
        "Тестовый вопрос",
        "test-model",
        use_judge=False
    )

    assert result["final"] == "Исправленный ответ"
    assert result["judge"]["score"] == 0
    assert result["judge"]["reason"] == "Оценка Судьи отключена."


def test_pipeline_rejects_empty_question():
    """Проверяет отклонение пустого вопроса."""

    with pytest.raises(ValueError):
        core.run_pipeline("", "test-model")


def test_pipeline_rejects_empty_model():
    """Проверяет отклонение пустого названия модели."""

    with pytest.raises(ValueError):
        core.run_pipeline("Тестовый вопрос", "")


def test_pipeline_rejects_invalid_answer_result(monkeypatch):
    """Проверяет обработку результата Ответчика неверного формата."""

    monkeypatch.setattr(
        core,
        "answer_agent",
        lambda question, model: "Некорректный результат"
    )

    with pytest.raises(TypeError):
        core.run_pipeline("Тестовый вопрос", "test-model")


def test_pipeline_rejects_invalid_use_judge():
    """Проверяет проверку типа параметра use_judge."""

    with pytest.raises(TypeError):
        core.run_pipeline(
            "Тестовый вопрос",
            "test-model",
            use_judge="да"
        )
