"""command line demo of the HR Policy assistant"""

import sys

from langchain_core.tracers.langchain import wait_for_all_tracers

from hr_assistant.pipeline import ask_hr_assistant, build_hr_assistant

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def main():
    """Main function to run the HR Policy assistant demo."""
    # Build the HR assistant agent
    agent = build_hr_assistant()
    print("HR Policy Assistant is ready to answer your questions!")

    # Command line interface loop
    print("Welcome to the HR Policy Assistant! Type 'exit' to quit.")
    demo_questions = [
        "What is the company's leave policy?",
        "How do I apply for maternity leave?",
        "What are the working hours?",
        "What is the company's policy on remote work?",
        "How do I report workplace harassment?"
    ]

    for question in demo_questions:
        print("=" * 60)
        print(f"You: {question}")
        print("=" * 60)
        print("HR Assistant is thinking...")
        answer = ask_hr_assistant(agent, question)
        print("=" * 60)
        print(f"HR Assistant: {answer}")

if __name__ == "__main__":
    try:
        main()
    finally:
        wait_for_all_tracers()