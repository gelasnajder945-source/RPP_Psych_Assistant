
from tools import lookup_glossary, read_notes, search_knowledge


def test_existing_glossary_term():
    result = lookup_glossary("алекситимия")
    assert "алекситимия" in result.lower()


def test_missing_glossary_term():
    result = lookup_glossary("несуществующий термин")
    assert "не найден" in result.lower()


def test_empty_glossary_query():
    result = lookup_glossary("")
    assert "не найден" in result.lower()


def test_read_existing_note():
    result = read_notes("definition")
    assert "Пищевое поведение" in result


def test_read_missing_note():
    result = read_notes("несуществующая_тема")
    assert "не найдено" in result.lower()


def test_search_knowledge():
    result = search_knowledge("алекситимия")
    assert "алекситимия" in result.lower()


def test_search_missing_information():
    result = search_knowledge("космический корабль")
    assert "не найдено" in result.lower()


def test_search_processed_article():
    result = search_knowledge("страх негативной оценки внешности")
    assert "cpp_2024_n3_Polskaya_Yakubovskaya_et_al.txt" in result
    assert "страх негативной оценки" in result.lower()


def test_remove_ageenko_references():
    from tools import remove_references_section

    text = (
        "Заключение статьи. "
        "1. Малкина-Пых И. Г. Терапия расстройств пищевого поведения."
    )

    result = remove_references_section(text)

    assert "Заключение статьи." in result
    assert "Малкина-Пых" not in result


if __name__ == "__main__":
    tests = [
        test_existing_glossary_term,
        test_missing_glossary_term,
        test_empty_glossary_query,
        test_read_existing_note,
        test_read_missing_note,
        test_search_knowledge,
        test_search_missing_information,
        test_search_processed_article,
    ]

    for test in tests:
        test()

    print(f"Успешно пройдено тестов: {len(tests)}")
