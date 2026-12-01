
from src.rag_pipeline import rag_chain


roles = {
    "1": "Student",
    "2": "Trainer",
    "3": "Mentor",
    "4": "Admin"
}


print("===== LearnAI Advanced RAG =====")
print("Available roles:")

for key, role in roles.items():
    print(f"{key}. {role}")


choice = input("Select role (1-4): ").strip()

if choice not in roles:
    print("Invalid role")
    raise SystemExit


role = roles[choice]

user_id = input(
    "Enter Supabase Auth User UUID: "
).strip()


print(f"\nWelcome to LearnAI, {role}!")
print("Type exit to stop.\n")


chat_history = []


while True:

    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    try:

        answer = rag_chain.invoke({
            "input": question,
            "chat_history": chat_history,
            "role": role,
            "user_id": user_id
        })

        print("\nLearnAI:", answer, "\n")

        chat_history.append(
            ("human", question)
        )

        chat_history.append(
            ("assistant", answer)
        )

    except Exception as e:

        print("Error:", str(e))
