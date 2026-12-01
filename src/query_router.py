

from src.db_retrieval import get_database_context


def retrieve_database(question, role, user_id):

    return get_database_context(
        question=question,
        role=role,
        user_id=user_id
    )
