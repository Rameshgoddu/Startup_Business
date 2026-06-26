_chatbot = None


def _get_chatbot():
    global _chatbot
    if _chatbot is None:
        try:
            from transformers import pipeline
            _chatbot = pipeline(
                "text-generation",
                model="Qwen/Qwen2.5-1.5B-Instruct",
                device_map="auto",
                torch_dtype="auto",
                trust_remote_code=True
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize the chat model. "
                "This can happen if the model is too large for available memory. "
                "Try increasing your paging file or using a smaller model."
            ) from exc
    return _chatbot


def ask_ai(question):

    chatbot = _get_chatbot()

    prompt = f"""
You are an intelligent startup advisor and business consultant.

Answer the following question naturally.

Question:
{question}

Answer:
"""

    response = chatbot(
        prompt,
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7
    )

    output = response[0]["generated_text"]

    return output.replace(prompt, "").strip()