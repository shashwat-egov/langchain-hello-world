# Imports 
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

# Load environment variables from .env file
load_dotenv()


def main():
    information = """The Village Library

In a small village nestled between two hills, there was a library that no one visited anymore. Years ago, it had been the heart of the community—children would run in after school to borrow storybooks, farmers would stop by to read newspapers, and elders would gather to share folktales. But with the rise of mobile phones and television, the library slowly emptied out.

One day, Meera, a young schoolteacher who had just moved to the village, passed by the locked wooden doors of the library. She asked the village head why it was shut. He replied with a sigh, “No one comes here anymore, so we stopped keeping it open.”

Determined to change this, Meera requested the keys. She spent her weekends dusting off old books, arranging the shelves, and even painting the faded signboard outside. Then, she came up with an idea: every Sunday evening, she would hold a “Story Hour” at the library.

At first, only a few children showed up. But Meera read aloud with such excitement that the children went home and told their friends. Slowly, more children came, bringing their parents along. Soon, the library became alive again—farmers dropped in after work, mothers brought toddlers to listen, and elders shared their wisdom during discussions.

Within a year, the library was once again the pride of the village. The dusty building had transformed into a place of laughter, learning, and togetherness. Meera smiled whenever she saw the crowd, knowing that stories had the power to rebuild not just a library, but also the spirit of a community."""

    summary_template = """
given the information: {information}, I'd like you to provide -
1. A concise summary of the information in 2-3 sentences.
2. Lessons that can be learned from the information in bullet points."""

    summary_prompt_template = PromptTemplate(input_variables=["information"], template=summary_template)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    #llm = ChatOllama(model="gemma3:270m", temperature=0)

    # Create a chain using LangChain Expression Language (LCEL), this is a runnable object
    chain = summary_prompt_template | llm
    
    # Invoke the chain with the input data
    response = chain.invoke({"information": information})

    print(response.content)


if __name__ == "__main__":
    main()