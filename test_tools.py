from tools import lookup_glossary, read_notes, search_knowledge


# Проверка 1. Поиск существующего термина
result = lookup_glossary("алекситимия")
assert "алекситимия" in result.lower()

# Проверка 2. Поиск отсутствующего термина
result = lookup_glossary("несуществующий термин")
assert "не найден" in result.lower()

# Проверка 3. Пустой запрос
result = lookup_glossary("")
assert "не найден" in result.lower()

# Проверка 4. Чтение существующей заметки
result = read_notes("definition")
assert "Пищевое поведение" in result

# Проверка 5. Чтение отсутствующей заметки
result = read_notes("несуществующая_тема")
assert "не найдено" in result.lower()

# Проверка 6. Поиск информации в базе знаний
result = search_knowledge("алекситимия")
assert "алекситимия" in result.lower()

# Проверка 7. Поиск информации, которой нет в базе
result = search_knowledge("космический корабль")
assert "не найдено" in result.lower()

print("Все 7 тестов успешно пройдены!")