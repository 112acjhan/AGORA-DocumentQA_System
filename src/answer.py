import os
from google import genai

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def format_context(retrieved_segments):
    context_blocks = []

    for i, segment in enumerate(retrieved_segments, start=1):
        block = f"""
        [Source {i}]
        Document: {segment['official_name']}
        Segment ID: {segment['segment_id']}
        Authority: {segment['authority']}
        Date: {segment['activity_date']}
        Source Link: {segment['source_link']}

        Text:
        {segment['text']}

        """

        context_blocks.append(block)

    return "\n\n".join(context_blocks)


def generate_answer(question, retrieved_segments):
    context = format_context(retrieved_segments)

    prompt = f"""
    You are answering questions over an AI governance document corpus.
    Use only the information from the provided context to answer the question. 
    If the answer does not contain enough evidence, say 
    "I do not have enough evidence in the retrieved documents to answer this confidently."

    Do not use outside knowledge or make assumptions.
    Always include citations using document name and segment ID.

    Context:
    {context}

    Question: {question}

    Return the final output in this format:

    Answers:
    ...

    Reference:
        1.  Document:
            Authority:
            Segment:
        2.  Document:
            Authority:
            Segment:

    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text
