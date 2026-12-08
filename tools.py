
import json
import re
from pathlib import Path


# Пути к данным проекта
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
NOTES_DIR = DATA_DIR / "notes"
GLOSSARY_PATH = DATA_DIR / "glossary.json"
PROCESSED_DIR = DATA_DIR / "processed"


# Ограничения поиска
DEFAULT_RESULTS = 4
MAX_RESULTS = 10
MAX_CHUNK_LENGTH = 1200


# Слова, не несущие самостоятельной поисковой нагрузки.
# Отрицания намеренно не удаляются.
STOP_WORDS = {
    "и", "а", "но", "или", "в", "во", "на", "по", "с", "со",
    "к", "ко", "из", "у", "о", "об", "от", "до", "за", "для",
    "при", "как", "что", "это", "этот", "эта", "эти", "так",
    "ли", "же", "бы", "то", "его", "ее", "её", "их", "мне",
    "моя", "мой", "может", "могут", "также", "какой", "какая",
    "какие", "почему", "каким", "каких", "быть", "является",
    "являются", "такое", "такая", "такие"
}


def tokenize(text):
    """Разбивает текст на слова, сохраняя значимые отрицания."""

    if not isinstance(text, str):
        return []

    words = re.findall(r"[а-яёa-z0-9]+", text.lower())

    return [
        word for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]


def normalize_term(text):
    """Нормализует текст для сравнения."""

    return " ".join(tokenize(text))


def load_glossary():
    """Загружает глоссарий и проверяет его структуру."""

    with open(GLOSSARY_PATH, "r", encoding="utf-8") as file:
        glossary = json.load(file)

    if not isinstance(glossary, dict):
        raise ValueError("Глоссарий должен быть JSON-объектом.")

    for term, definition in glossary.items():
        if (
            not isinstance(term, str)
            or not term.strip()
            or not isinstance(definition, str)
            or not definition.strip()
        ):
            raise ValueError(
                "Каждый термин и его определение "
                "должны быть непустыми строками."
            )

    return glossary


def lookup_glossary(term):
    """Ищет определение психологического термина."""

    if not isinstance(term, str) or not term.strip():
        return "Термин не найден в глоссарии."

    try:
        glossary = load_glossary()
        normalized_term = normalize_term(term)

        if not normalized_term:
            return "Термин не найден в глоссарии."

        # Сначала ищем точное совпадение
        for name, definition in glossary.items():
            if normalize_term(name) == normalized_term:
                return f"{name}: {definition}"

        # Затем ищем совпадение по части названия
        matches = []

        for name, definition in glossary.items():
            normalized_name = normalize_term(name)

            if (
                normalized_term in normalized_name
                or normalized_name in normalized_term
            ):
                matches.append((name, definition))

        if matches:
            return "\n".join(
                f"{name}: {definition}"
                for name, definition in matches
            )

        return f"Термин «{term}» не найден в глоссарии."

    except FileNotFoundError:
        return "Файл глоссария не найден."

    except (json.JSONDecodeError, OSError, ValueError):
        return "Не удалось корректно загрузить глоссарий."


def read_notes(topic):
    """Читает заметку по названию файла."""

    if not isinstance(topic, str) or not topic.strip():
        return "Заметок по теме не найдено."

    topic = topic.strip().lower()

    # Разрешаем только названия файлов без путей
    if not re.fullmatch(r"[а-яёa-z0-9_-]+", topic):
        return "Некорректное название темы."

    note_path = NOTES_DIR / f"{topic}.txt"

    try:
        content = note_path.read_text(encoding="utf-8")

        if not content.strip():
            return f"Заметка по теме {topic} пуста."

        return content

    except FileNotFoundError:
        return f"Заметок по теме {topic} не найдено."

    except OSError:
        return f"Не удалось прочитать заметку по теме {topic}."


def split_long_text(text):
    """Делит длинный текст на части, стараясь сохранять предложения."""

    if len(text) <= MAX_CHUNK_LENGTH:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        # Очень длинное предложение делим по границам слов
        if len(sentence) > MAX_CHUNK_LENGTH:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = ""

            words = sentence.split()
            part = ""

            for word in words:
                if len(word) > MAX_CHUNK_LENGTH:
                    if part:
                        chunks.append(part)
                        part = ""

                    for start in range(0, len(word), MAX_CHUNK_LENGTH):
                        chunks.append(
                            word[start:start + MAX_CHUNK_LENGTH]
                        )

                elif len(part) + len(word) + 1 <= MAX_CHUNK_LENGTH:
                    part = f"{part} {word}".strip()

                else:
                    if part:
                        chunks.append(part)
                    part = word

            if part:
                chunks.append(part)

            continue

        if (
            current_chunk
            and len(current_chunk) + len(sentence) + 1
            > MAX_CHUNK_LENGTH
        ):
            chunks.append(current_chunk)
            current_chunk = sentence
        else:
            current_chunk = f"{current_chunk} {sentence}".strip()

    if current_chunk:
        chunks.append(current_chunk)

    return chunks



def remove_repeated_headers(content):
    """Удаляет титульные сведения и повторяющиеся колонтитулы статьи."""

    if not isinstance(content, str):
        return ""

    # Удаляем блок с названием статьи и сведениями об авторах.
    title_pattern = re.compile(
        r"Эмоциональная\s+дисрегуляция\s+"
        r"и\s+неудовлетворенность\s+телом\s+"
        r"в\s+женской\s+популяции.*?"
        r"(?=Введение\b)",
        flags=re.IGNORECASE | re.DOTALL
    )

    content = title_pattern.sub("", content, count=1)

    # Удаляем повторяющиеся колонтитулы.
    header_pattern = re.compile(
        r"Кирюхина\s+Н\.?\s*А\.?\s*,?\s*Польская\s+Н\.?\s*А\.?\s*"
        r"Эмоциональная\s+дисрегуляция\s+и\s+неудовлетворенность\s+телом\s*"
        r"в\s+женской\s+популяции\s*"
        r"Клиническая\s+и\s+специальная\s+психология\s*"
        r"2021\.?\s*Том\s+10\.?\s*№\s*3\.?\s*С\.?\s*126\s*[–—-]\s*147\.?",
        flags=re.IGNORECASE
    )

    content = header_pattern.sub("", content)

    # Удаляем отдельные строки с номерами страниц.
    content = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", content)

    return content



def remove_references_section(content):
    """Удаляет библиографический список из текста статьи."""

    if not isinstance(content, str):
        return ""

    # Особый случай: библиография статьи Агеенко.
    # В исходном тексте она начинается сразу после заключения,
    # без отдельного заголовка.
    reference_marker = "1. Малкина-Пых И. Г."
    reference_position = content.find(reference_marker)

    if reference_position != -1:
        content = content[:reference_position].rstrip()

    headings = [
        "список литературы",
        "библиографический список",
        "список использованных источников",
        "references",
        "литература",
    ]

    lines = content.splitlines()

    # Удаляем библиографию, если она начинается с отдельного заголовка.
    for index, line in enumerate(lines):
        normalized_line = normalize_term(line)

        if normalized_line in headings:
            return "\n".join(lines[:index]).strip()

    return content.strip()


def split_into_chunks(content):
    """Разделяет текст на смысловые фрагменты."""

    if not isinstance(content, str):
        return []

    content = remove_repeated_headers(content)
    content = remove_references_section(content)

    paragraphs = re.split(r"\n\s*\n", content.strip())
    chunks = []

    for paragraph in paragraphs:
        paragraph = paragraph.strip()

        if paragraph:
            chunks.extend(split_long_text(paragraph))

    return chunks


def score_document(query, content, filename, glossary_term=None):
    """Оценивает соответствие фрагмента поисковому запросу."""

    query_words = tokenize(query)
    content_words = tokenize(content)

    if not query_words or not content_words:
        return 0

    query_set = set(query_words)
    content_set = set(content_words)

    matched_words = query_set & content_set
    score = len(matched_words) * 3

    normalized_query = normalize_term(query)
    normalized_content = normalize_term(content)

    if normalized_query and normalized_query in normalized_content:
        score += 6

    if glossary_term:
        normalized_glossary_term = normalize_term(glossary_term)

        if normalized_glossary_term == normalized_query:
            score += 15
        elif (
            normalized_glossary_term
            and normalized_glossary_term in normalized_query
        ):
            score += 10

    if filename == "glossary.json" and matched_words:
        score += 1

    score += len(matched_words) / len(query_set)

    # Снижаем приоритет фрагментов со служебными сведениями.
    lower_content = content.lower()

    metadata_markers = [
        "для цитирования",
        "для цитаты",
        "список литературы",
        "references",
        "issn:",
        "orcid:",
        "e-mail:",
        "cc by-nc",
    ]

    metadata_count = sum(
        marker in lower_content
        for marker in metadata_markers
    )

    if metadata_count >= 3:
        score *= 0.5
    elif metadata_count >= 1:
        score *= 0.8

    return score


def search_knowledge(query, max_results=4):
    """
    Ищет релевантные фрагменты в научных статьях,
    заметках и глоссарии.
    """

    if not isinstance(query, str) or not query.strip():
        return "Введите вопрос для поиска."

    if (
        isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or max_results < 1
    ):
        max_results = DEFAULT_RESULTS

    max_results = min(max_results, MAX_RESULTS)

    if not NOTES_DIR.exists() and not PROCESSED_DIR.exists():
        return "Папки с базой знаний не найдены."

    documents = []

    # Загружаем обработанные научные статьи
    if PROCESSED_DIR.exists():
        for path in sorted(PROCESSED_DIR.glob("*.txt")):
            try:
                content = path.read_text(encoding="utf-8")

                for index, chunk in enumerate(
                    split_into_chunks(content), start=1
                ):
                    documents.append({
                        "filename": path.name,
                        "content": chunk,
                        "chunk": index,
                        "glossary_term": None
                    })

            except OSError:
                continue

    # Загружаем заметки и разделяем их на фрагменты
    if NOTES_DIR.exists():
        for path in sorted(NOTES_DIR.glob("*.txt")):
            try:
                content = path.read_text(encoding="utf-8")

                for index, chunk in enumerate(
                    split_into_chunks(content), start=1
                ):
                    documents.append({
                        "filename": path.name,
                        "content": chunk,
                        "chunk": index,
                        "glossary_term": None
                    })

            except OSError:
                continue

    # Загружаем определения из глоссария
    try:
        glossary = load_glossary()

        for term, definition in glossary.items():
            documents.append({
                "filename": "glossary.json",
                "content": f"{term}: {definition}",
                "chunk": None,
                "glossary_term": term
            })

    except FileNotFoundError:
        pass

    except (json.JSONDecodeError, OSError, ValueError):
        return "Не удалось корректно загрузить глоссарий для поиска."

    if not documents:
        return "В базе знаний нет доступных материалов."

    # Оцениваем релевантность каждого фрагмента
    scored_documents = []

    for document in documents:
        score = score_document(
            query,
            document["content"],
            document["filename"],
            document["glossary_term"]
        )

        if score > 0:
            scored_documents.append({
                "score": score,
                "filename": document["filename"],
                "content": document["content"],
                "chunk": document["chunk"]
            })

    # Сортируем по оценке релевантности
    scored_documents.sort(
        key=lambda item: (
            -item["score"],
            item["filename"],
            item["chunk"] or 0
        )
    )

    if not scored_documents:
        return "В базе знаний не найдено подходящей информации."

    results = []

    for document in scored_documents[:max_results]:
        source = document["filename"]

        if document["chunk"] is not None:
            source += f", фрагмент {document['chunk']}"

        results.append(
            f"Источник: {source}\n"
            f"{document['content']}"
        )

    return "\n\n---\n\n".join(results)


# Описание инструментов для вызова языковой моделью
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": (
                "Находит определение психологического термина "
                "в глоссарии проекта. Используй для проверки понятий."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Название психологического термина."
                    }
                },
                "required": ["term"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": (
                "Читает тематические заметки проекта. "
                "Доступные темы: definition, examples, research, criticism."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Название файла без расширения."
                    }
                },
                "required": ["topic"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Ищет релевантные фрагменты в научных статьях, "
                "заметках и глоссарии для подготовки и проверки "
                "психологического ответа."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Вопрос или ключевые слова для поиска."
                    }
                },
                "required": ["query"]
            }
        }
    }
]
