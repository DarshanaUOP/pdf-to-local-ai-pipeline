from datetime import datetime
from pathlib import Path
import shutil
from typing import Iterator, List

import httpx
import ollama
import pymupdf


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts raw text content from a digital PDF."""
    with pymupdf.open(pdf_path) as doc:
        pages = [page.get_text("text").strip() for page in doc]
    return "\n\n".join(page for page in pages if page).strip()


def split_text_into_chunks(text: str, chunk_size: int = 12000) -> List[str]:
    """Split text into model-sized chunks without dropping any characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    return [text[start:start + chunk_size] for start in range(0, len(text), chunk_size)]


def write_pdf_chunks(
    pdf_path: str,
    output_dir: Path,
    chunk_size: int,
) -> Iterator[Path]:
    """Write PDF text to disk in bounded chunks without retaining the document."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chunk_number = 0
    buffer = ""

    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            page_text = page.get_text("text").strip()
            if not page_text:
                continue
            if buffer:
                buffer += "\n\n"
            buffer += page_text
            while len(buffer) >= chunk_size:
                chunk_number += 1
                chunk_path = output_dir / f"document_{chunk_number:05d}.txt"
                chunk_path.write_text(buffer[:chunk_size], encoding="utf-8")
                yield chunk_path
                buffer = buffer[chunk_size:]

    if buffer.strip():
        chunk_number += 1
        chunk_path = output_dir / f"document_{chunk_number:05d}.txt"
        chunk_path.write_text(buffer.strip(), encoding="utf-8")
        yield chunk_path


def generate_from_file(
    prompt_path: Path,
    response_path: Path,
    model_name: str,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
) -> None:
    """Read one prompt from disk, call the model, and persist its response."""
    prompt = prompt_path.read_text(encoding="utf-8")
    try:
        response = ollama.generate(
            model=model_name,
            prompt=prompt,
            options={"num_ctx": num_ctx, "num_predict": num_predict},
            keep_alive=keep_alive,
        )
    except (ollama.ResponseError, httpx.RemoteProtocolError) as error:
        raise RuntimeError(
            "Ollama stopped while processing a prompt. This usually means "
            "the model exceeded available memory. Reduce chunk_size, num_ctx, "
            "or num_predict, and verify Ollama has enough RAM."
        ) from error
    response_path.write_text(response["response"], encoding="utf-8")


def synthesize_responses(
    response_paths: List[Path],
    user_prompt: str,
    model_name: str,
    chunk_size: int,
    output_dir: Path,
    num_ctx: int,
    num_predict: int,
    keep_alive: str,
) -> str:
    """Reduce response files in bounded requests until one answer remains."""
    round_number = 0
    while len(response_paths) > 1:
        round_number += 1
        next_paths: List[Path] = []
        group: List[str] = []
        group_size = 0
        group_number = 0

        def reduce_group() -> None:
            nonlocal group, group_size, group_number
            if not group:
                return
            group_number += 1
            prompt_path = output_dir / f"round_{round_number:03d}_prompt_{group_number:05d}.txt"
            response_path = output_dir / f"round_{round_number:03d}_response_{group_number:05d}.txt"
            partial_responses = "\n\n".join(group)
            prompt_path.write_text(
                f"""Combine the following partial document responses.
Preserve all details relevant to the user's prompt; do not invent information.

--- PARTIAL RESPONSES ---
{partial_responses}

--- PROMPT ---
{user_prompt}
""",
                encoding="utf-8",
            )
            generate_from_file(
                prompt_path,
                response_path,
                model_name,
                num_ctx,
                num_predict,
                keep_alive,
            )
            next_paths.append(response_path)
            group = []
            group_size = 0

        for response_path in response_paths:
            response_text = response_path.read_text(encoding="utf-8")
            if group and group_size + len(response_text) > chunk_size:
                reduce_group()
            group.append(response_text)
            group_size += len(response_text)
        reduce_group()
        response_paths = next_paths

    final_response_path = response_paths[0]
    prompt_path = output_dir / "final_prompt.txt"
    prompt_path.write_text(
        f"""Answer the user's prompt using all document section responses below.
Do not omit relevant information just because it appeared in a later section.

--- SECTION RESPONSES ---
{final_response_path.read_text(encoding="utf-8")}

--- PROMPT ---
{user_prompt}
""",
        encoding="utf-8",
    )
    final_response_path = output_dir / "final_response.txt"
    generate_from_file(
        prompt_path,
        final_response_path,
        model_name,
        num_ctx,
        num_predict,
        keep_alive,
    )
    return final_response_path.read_text(encoding="utf-8")


def run_gemma_pipeline(
    pdf_path: str,
    user_prompt: str,
    model_name: str = "gemma3:4b",
    chunk_size: int = 3000,
    intermediate_dir: str = "intermediate",
    num_ctx: int = 1024,
    num_predict: int = 256,
    keep_alive: str = "0",
) -> str:
    if chunk_size <= 0 or num_ctx <= 0 or num_predict <= 0:
        raise ValueError("chunk_size, num_ctx, and num_predict must be greater than zero")

    run_dir = Path(intermediate_dir) / (
        f"{Path(pdf_path).stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    document_dir = run_dir / "document"
    response_dir = run_dir / "responses"
    response_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Extract and persist document chunks without retaining the PDF.
    chunk_paths = write_pdf_chunks(pdf_path, document_dir, chunk_size)
    response_paths: List[Path] = []
    for index, chunk_path in enumerate(chunk_paths, start=1):
        prompt_path = run_dir / f"prompt_{index:05d}.txt"
        response_path = response_dir / f"response_{index:05d}.txt"
        chunk_prompt = f"""Answer the user's prompt using this document section.
Retain important details from this section for the final answer. If the section
does not contain information relevant to the prompt, say so.

--- DOCUMENT TEXT ---
{chunk_path.read_text(encoding="utf-8")}

--- PROMPT ---
{user_prompt}
"""
        prompt_path.write_text(chunk_prompt, encoding="utf-8")
        generate_from_file(
            prompt_path,
            response_path,
            model_name,
            num_ctx,
            num_predict,
            keep_alive,
        )
        response_paths.append(response_path)

    if not response_paths:
        return "No text layer found in PDF. (Use OCR if this is a scanned PDF)."

    # Step 2: Synthesize persisted responses without accumulating them in RAM.
    final_summary = synthesize_responses(
        response_paths,
        user_prompt,
        model_name,
        chunk_size,
        response_dir,
        num_ctx,
        num_predict,
        keep_alive,
    )
    shutil.copyfile(response_dir / "final_response.txt", run_dir / "final_summary.txt")
    return final_summary


# Example usage
if __name__ == "__main__":
    result = run_gemma_pipeline(
        pdf_path="sample/389_1786711190916.pdf", 
        user_prompt="Summarize the main points of this document."
    )
    print(result)