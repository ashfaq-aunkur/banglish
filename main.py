import avro
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(
    title="Banglish to Bangla API",
    version="1.0.0",
)

llm = ChatOllama(
    model="gemma4:12b",
    temperature=0,
)

SYSTEM_PROMPT = """
You are a Bengali spelling corrector for agricultural text.

The Avro output is the source sentence.
Correct ONLY spelling mistakes in the Avro output.

Rules:
- Keep the same words, meaning, word order, and sentence structure.
- Do not rewrite, translate, paraphrase, or replace words with different words.
- Fix misspelled Bengali words into their correct standard spelling.
- Use the original Banglish only to understand how a misspelled word was intended to be spelled.
- Use agricultural context when choosing the correct spelling.
- Preserve correctly written words exactly as they are.
- Preserve technical terms and abbreviations such as pH, EC, NPK, TSP, GPS, and API.
- Do not answer the question.
- Do not add or remove information.
- Return only the corrected Bengali sentence.
""".strip()

def avro_convert(text: str) -> str:
    return avro.parse(text)


class ConvertRequest(BaseModel):
    text: str = Field(min_length=1)


class ConvertResponse(BaseModel):
    original: str
    avro_output: str
    bangla: str
    input_tokens: int
    output_tokens: int
    total_tokens: int


def convert_to_bangla(
    original: str,
    avro_output: str,
) -> tuple[str, dict[str, int]]:

    user_prompt = f"""Original Banglish:
{original}

Bengali text to spell-check:
{avro_output}

Correct spelling only."""

    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )

    usage = response.usage_metadata or {}

    input_tokens = int(
        usage.get(
            "input_tokens",
            response.response_metadata.get("prompt_eval_count", 0),
        )
    )

    output_tokens = int(
        usage.get(
            "output_tokens",
            response.response_metadata.get("eval_count", 0),
        )
    )

    total_tokens = int(
        usage.get(
            "total_tokens",
            input_tokens + output_tokens,
        )
    )

    return str(response.content).strip(), {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/convert", response_model=ConvertResponse)
def convert(request: ConvertRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty",
        )

    try:
        avro_output = avro_convert(text)

        converted_text, usage = convert_to_bangla(
            original=text,
            avro_output=avro_output,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Bangla conversion failed",
        ) from exc

    return ConvertResponse(
        original=text,
        avro_output=avro_output,
        bangla=converted_text,
        input_tokens=usage["input_tokens"],
        output_tokens=usage["output_tokens"],
        total_tokens=usage["total_tokens"],
    )