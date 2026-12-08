from pathlib import Path
from pypdf import PdfReader


BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def parse_pdfs():
    """Извлекает текст из всех PDF-файлов в папке data/raw."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print("В папке data/raw не найдены PDF-файлы.")
        return

    for pdf_path in pdf_files:
        try:
            reader = PdfReader(pdf_path)
            pages = []

            for page in reader.pages:
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(text)

            full_text = "\n\n".join(pages).strip()

            if len(full_text) < 5000:
                print(f"Предупреждение: в {pdf_path.name} извлечено мало текста.")

            output_path = PROCESSED_DIR / f"{pdf_path.stem}.txt"
            output_path.write_text(full_text, encoding="utf-8")

            print(f"Обработан файл: {pdf_path.name}")

        except Exception as error:
            print(f"Не удалось обработать {pdf_path.name}: {error}")


if __name__ == "__main__":
    parse_pdfs()