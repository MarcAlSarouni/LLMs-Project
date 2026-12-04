# Adapted from the course repository: src/llms_course/utils/llms.py
# The course helper builds ChatOpenAI models; the course README uses Google Gemini (free tier),
# so this version builds Gemini models with the same two helper functions:
#   get_llm(...)                       -> a chat model
#   get_structured_output_llm(schema)  -> a chat model in Structured Output Mode (Pydantic)
# plus get_embeddings() for the vector database (adapted from P4_VectorDBInit.py).

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel

load_dotenv()

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")


def _api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Rename .env.template to .env and set your Gemini API key "
            "(https://aistudio.google.com/app/apikey)."
        )
    return api_key


def get_llm(model: str = DEFAULT_MODEL, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """
    Creates a Gemini chat model.

    Args:
        model (str): The model to use. Default is GEMINI_MODEL from .env or "gemini-3.5-flash".
        temperature (float): The sampling temperature (0.0 = near-deterministic).

    Returns:
        ChatGoogleGenerativeAI: The Gemini LLM.
    """
    llm = ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=_api_key(),
        max_retries=3,  # retry automatically on transient errors / free-tier rate limits
    )
    return llm


def get_structured_output_llm(schema: type[BaseModel], model: str = DEFAULT_MODEL, temperature: float = 0.0):
    """
    Creates a Gemini chat model in Structured Output Mode.

    Args:
        schema (BaseModel): The Pydantic schema the output must follow.
        model (str): The model to use.
        temperature (float): The sampling temperature.

    Returns:
        Runnable: A model whose .invoke() returns an instance of `schema`.
    """
    llm = get_llm(model=model, temperature=temperature)
    structured_output_llm = llm.with_structured_output(schema)
    return structured_output_llm


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """
    Creates the Gemini embedding model used to build and search the vector database.

    Returns:
        GoogleGenerativeAIEmbeddings: The embedding model.
    """
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=_api_key())
