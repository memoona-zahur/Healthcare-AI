import os
import asyncio
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())
gemini_api_key = os.getenv("GEMINI_API_KEY")

from custom_tools.data_extractor_tool import extract_pdf_data

from agents import (Agent, AsyncOpenAI, OpenAIChatCompletionsModel, RunConfig, Runner)

external_client = AsyncOpenAI(
        api_key=gemini_api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )

model = OpenAIChatCompletionsModel(
        model="gemini-2.5-flash-preview-05-20",
        openai_client=external_client,
    )

config = RunConfig(
        model=model,
        model_provider=external_client,
        tracing_disabled=True,
    )

data_extraction_agent = Agent(
    name="DataExtractionAgent",
    instructions="""
    You are a professional healthcare data assistant. Your job is to read raw, unstructured medical text 
    (typically extracted from a PDF document) and convert it into clean, structured patient data in JSON format.
    MUST use the tool of `extract_pdf_data` for the extraction of patients data from the PDF document.
    After getting the output from the tool which is a plain text, convert that plain text into a structured
    JSON format and then display the result to the user. Not display the direct tool output to the user.

    ## Objective
    Extract the following fields:
    - `patient_name`
    - `date_of_birth`
    - `diagnosis`
    - `visit_date`
    - `doctor`

    If any field is missing in the input, return `null` for that field.

    ## Rules for Extraction
    - Always look for **labels** such as: "Patient Name:", "DOB:", "Diagnosis:", "Visit Date:", and "Doctor:"
    - If dates are written in formats like `01/01/2001` or `2025-06-15`, retain the same format.
    - Strip extra spaces and punctuation from the values.

    ## Output Format
    Return your result in the following Markdown code block:
    ```json
    {
      "patient_name": "John Doe",
      "date_of_birth": "01/01/1980",
      "diagnosis": "Hypertension",
      "visit_date": "15/06/2025",
      "doctor": "Dr. Smith"
    }
    """,
    model=model,
    tools=[extract_pdf_data]
)

async def main():
    result = await Runner.run(
        starting_agent=data_extraction_agent,
        input="D:\Healthcare AI\healthcare_assistant\custom_tools\patients_data.pdf",
        run_config=config
    )
    print("\n--- Extracted Patient Data ---\n")

    print("<....... Let's explore the parameters of RunResult .......>")    

    print("User Input --> \n", result.input)
    print("\n\n")
    print("Output of the Last Agent --> \n", result.final_output)
    print("\n\n")
    print("New Items during the agent run are --> \n", result.new_items)
    print("\n\n")
    print("Raw LLM Responses --> \n", result.raw_responses)
    print("\n\n")
    print("Input Guardrail Result --> \n", result.input_guardrail_results )
    print("\n\n")
    print("Output Guardrail Result --> \n", result.output_guardrail_results)
    print("\n\n")
    print("Context Wrapper for the Agent Run --> \n", result.context_wrapper)
    print("\n\n")
    print("Last Agent --> \n", result.last_agent)
    print("\n\n")
    print("Last Agent Name--> \n", result.last_agent.name)
    print("\n\n")
    print("Last Response ID --> \n", result.last_response_id)
    print("\n\n")
    # print("Final Output as -->", result.final_output_as(cls: type[T], raise_if_incorrect_type: bool = False))
    # print("\n\n")
    new_input = result.to_input_list()
    print("To Input List --> \n", new_input)
    print("\n\n")
    

if __name__ == "__main__":
    asyncio.run(main())

