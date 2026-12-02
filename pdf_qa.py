import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
import anthropic

load_dotenv()


def extract_pdf_text(pdf_path: Path) -> tuple[str, int]:
    
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {pdf_path.name}")

    reader = PdfReader(str(pdf_path))
    pages_text = []
    for index, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        pages_text.append(f"--- Page {index} ---\n{extracted.strip()}")

    full_text = "\n\n".join(pages_text).strip()
    return full_text, len(reader.pages)


def answer_question_from_pdf(
    client: anthropic.Anthropic,
    document_text: str,
    question: str,
    model: str = "claude-haiku-4-5",
    max_chars: int = 120_000,
) -> str:
    
    if not document_text:
        return (
            "No extractable text was found in this PDF. It may be a scanned image "
            "without an embedded text layer."
        )

    trimmed_text = document_text[:max_chars]
    truncated_note = (
        f"\n\n[Note: Document truncated to the first {max_chars:,} characters for this query.]"
        if len(document_text) > max_chars
        else ""
    )

    prompt = (
        "Answer the user's question using ONLY the provided PDF document content. "
        "If the answer is not clearly supported by the document, state that clearly.\n\n"
        f"DOCUMENT:\n{trimmed_text}{truncated_note}\n\n"
        f"QUESTION:\n{question}"
    )

    response = client.messages.create(
        model=model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about a PDF document using Claude."
    )
    parser.add_argument("pdf_file", help="Path to the input PDF file")
    parser.add_argument(
        "-q",
        "--question",
        help="Question to ask about the PDF. If omitted, starts an interactive Q&A loop.",
    )
    parser.add_argument(
        "--model",
        default="claude-haiku-4-5",
        help="Anthropic model to use (default: claude-haiku-4-5)",
    )
    args = parser.parse_args()

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print(
            "Error: ANTHROPIC_API_KEY not found. Add it to your .env file or environment.",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        doc_text, page_count = extract_pdf_text(Path(args.pdf_file))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    print(f"Loaded '{args.pdf_file}' ({page_count} pages, {len(doc_text):,} characters).")

    if args.question:
        answer = answer_question_from_pdf(client, doc_text, args.question, model=args.model)
        print(f"\nAnswer:\n{answer}")
        return

    print("Enter your questions below (type 'exit' or 'quit' to stop).\n")
    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        answer = answer_question_from_pdf(client, doc_text, question, model=args.model)
        print(f"\n{answer}\n")


if __name__ == "__main__":
    main()