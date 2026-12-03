""" Run the correctness evaluation and upload results to langsmith.
Run with: python evaluate.py """


from hr_assistant.evaluation import run_evaluation

def main():
    print("Running the HR evaluation assistant...")
    results = run_evaluation()
    print(f"Evaluation completed: {results}")


if __name__ == "__main__":
    main()
