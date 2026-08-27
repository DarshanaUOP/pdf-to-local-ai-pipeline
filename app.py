from typing import List

import fitz  # PyMuPDF
import ollama


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts raw text content from a digital PDF."""
    with fitz.open(pdf_path) as doc:
        pages = [page.get_text("text").strip() for page in doc]
    return "\n\n".join(page for page in pages if page).strip()


def split_text_into_chunks(text: str, chunk_size: int = 12000) -> List[str]:
    """Split text into model-sized chunks without dropping any characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    return [text[start:start + chunk_size] for start in range(0, len(text), chunk_size)]


def synthesize_responses(
    responses: List[str],
    user_prompt: str,
    model_name: str,
    chunk_size: int,
) -> str:
    """Reduce section responses in bounded requests until one answer remains."""
    combined = "\n\n".join(responses)
    while len(combined) > chunk_size:
        response_chunks = split_text_into_chunks(combined, chunk_size)
        reduced_responses: List[str] = []
        for response_chunk in response_chunks:
            reduction_prompt = f"""Combine the following partial document responses.
Preserve all details relevant to the user's prompt; do not invent information.

--- PARTIAL RESPONSES ---
{response_chunk}

--- PROMPT ---
{user_prompt}
"""
            response = ollama.generate(
                model=model_name,
                prompt=reduction_prompt,
                options={"num_ctx": 8192},
            )
            reduced_responses.append(response["response"])
        combined = "\n\n".join(reduced_responses)

    synthesis_prompt = f"""Answer the user's prompt using all document section responses below.
Do not omit relevant information just because it appeared in a later section.

--- SECTION RESPONSES ---
{combined}

--- PROMPT ---
{user_prompt}
"""
    response = ollama.generate(
        model=model_name,
        prompt=synthesis_prompt,
        options={"num_ctx": 8192},
    )
    return response["response"]


def run_gemma_pipeline(
    pdf_path: str,
    user_prompt: str,
    model_name: str = "gemma3:4b",
    chunk_size: int = 12000,
) -> str:
    # Step 1: Extract text from PDF
    pdf_text = extract_text_from_pdf(pdf_path)

    if not pdf_text:
        return "No text layer found in PDF. (Use OCR if this is a scanned PDF)."

    # Step 2: Process the complete document in bounded requests so the model
    # context window cannot truncate the beginning or end of the PDF.
    chunks = split_text_into_chunks(pdf_text, chunk_size)
    chunk_responses: List[str] = []
    for index, chunk in enumerate(chunks, start=1):
        chunk_prompt = f"""Answer the user's prompt using document section {index} of {len(chunks)}.
Retain important details from this section for the final answer. If the section
does not contain information relevant to the prompt, say so.

--- DOCUMENT TEXT ---
{chunk}

--- PROMPT ---
{user_prompt}
"""
        response = ollama.generate(
            model=model_name,
            prompt=chunk_prompt,
            options={"num_ctx": 8192},
        )
        chunk_responses.append(response["response"])

    # Step 3: Combine every section response into the final answer.
    return synthesize_responses(chunk_responses, user_prompt, model_name, chunk_size)


# Example usage
if __name__ == "__main__":
    result = run_gemma_pipeline(
        pdf_path="sample/a.pdf", 
        user_prompt="Summarize the main points of this document."
    )
    print(result)