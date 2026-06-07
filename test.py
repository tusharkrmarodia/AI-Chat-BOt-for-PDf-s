from src.rag import answer_question

while True:

    question = input("\nAsk: ")

    if question.lower() == "exit":
        break

    answer = answer_question(question)

    print("\nAnswer:")
    print(answer)