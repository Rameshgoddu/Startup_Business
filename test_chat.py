import sys
from pathlib import Path

root_dir = Path(__file__).resolve().parent
sys.path.append(str(root_dir))

from src.chat_service import ask_ai

question = "What is business?"

answer = ask_ai(question)

print(answer)