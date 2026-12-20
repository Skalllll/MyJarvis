from openai import OpenAI
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # charge le fichier .env

client = OpenAI(
    base_url=os.environ["LLM_URL"],
    api_key=os.environ["LLM_API_KEY"],
)

reponse = client.chat.completions.create(
    model="qwen",  # llama.cpp ignore ce champ, mais il est obligatoire
    messages=[{"role": "user", "content": "Salut, présente-toi en une phrase."}],
)

print(reponse.choices[0].message.content)