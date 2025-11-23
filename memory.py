from langchain.memory import ConversationBufferMemory

def make_memory():
    return ConversationBufferMemory(
        memory_key="chat_history",
        input_key="input",
        output_key="output",
        return_messages=True,
    )
