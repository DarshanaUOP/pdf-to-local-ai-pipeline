import fitz  # PyMuPDF
import ollama

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts raw text content from a digital PDF."""
    doc = fitz.open(pdf_path)
    extracted_text = ""
    for page in doc:
        extracted_text += page.get_text("text") + "\n"
    return extracted_text.strip()

def run_gemma_pipeline(pdf_path: str, user_prompt: str, model_name: str = "gemma3:4b"):
    # Step 1: Extract text from PDF
    pdf_text = extract_text_from_pdf(pdf_path)
    
    if not pdf_text:
        return "No text layer found in PDF. (Use OCR if this is a scanned PDF)."

    # Step 2: Combine context and query
    full_prompt = f"""Use the following document text to answer the prompt.

--- DOCUMENT TEXT ---
{pdf_text}

--- PROMPT ---
{user_prompt}
"""

    # Step 3: Feed to local Gemma 3
    response = ollama.generate(
        model=model_name,
        prompt=full_prompt
    )
    
    return response["response"]

# Example usage
if __name__ == "__main__":
    result = run_gemma_pipeline(
        pdf_path="sample/a.pdf", 
        user_prompt="Summarize the main points of this document."
    )
    print(result)