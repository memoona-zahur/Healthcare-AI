import pdfplumber # type: ignore
from agents import function_tool

@function_tool
def extract_pdf_data(file_path: str) -> str:
    """
    Extract raw text content from a healthcare-related PDF document.

    Parameters:
        file_path (str): The absolute or relative path to the input PDF file.

    Returns:
        str: Plain, unstructured text extracted from all pages of the PDF,
             suitable for downstream processing like named entity recognition,
             information extraction, or conversion into structured JSON.

    Example Input:
        file_path = "patients_data.pdf"

    Example Output:
        "Patient Name: John Doe\nDOB: 01/01/2001\nDiagnosis: Hypertension..."
    """
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text