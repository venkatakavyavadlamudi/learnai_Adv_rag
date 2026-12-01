
from langchain_core.output_parsers import StrOutputParser

from src.config import llm

from src.prompts import (
    intent_prompt,
    contextualize_prompt,
    answer_prompt,
    database_prompt,
    hybrid_prompt,
    history_prompt,
    general_prompt
)


# Intent classification
intent_chain = (
    intent_prompt
    | llm
    | StrOutputParser()
)


# Question rewriting
contextualize_chain = (
    contextualize_prompt
    | llm
    | StrOutputParser()
)


# Document answer
document_answer_chain = (
    answer_prompt
    | llm
    | StrOutputParser()
)


# Database answer
database_answer_chain = (
    database_prompt
    | llm
    | StrOutputParser()
)


# Hybrid answer
hybrid_answer_chain = (
    hybrid_prompt
    | llm
    | StrOutputParser()
)


# Conversation history
history_answer_chain = (
    history_prompt
    | llm
    | StrOutputParser()
)


# General conversation
general_chain = (
    general_prompt
    | llm
    | StrOutputParser()
)
