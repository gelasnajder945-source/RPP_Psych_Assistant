
import multi_agent_core


# Проверка 1. Пустой вопрос
try:
    multi_agent_core.run_pipeline("", "qwen2.5:3b")
    assert False, "Пустой вопрос должен вызывать ошибку."
except ValueError as error:
    assert "вопрос" in str(error).lower()


# Проверка 2. Не выбрана языковая модель
try:
    multi_agent_core.run_pipeline("Что такое алекситимия?", "")
    assert False, "Отсутствие модели должно вызывать ошибку."
except ValueError as error:
    assert "модель" in str(error).lower()


print("Все 2 проверки конвейера успешно пройдены!")
