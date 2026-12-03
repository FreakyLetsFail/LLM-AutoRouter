from dotenv import load_dotenv

load_dotenv()

from time import perf_counter
from classifier import Classifier


def process_prompt(classifier, prompt):
    start = perf_counter()
    result = classifier.predict(prompt)
    end = perf_counter()

    selection = result["answers"]["model_selection"]

    print(f"\n[INFO] Ausgewähltes Modell: {selection['choice']}")

    for model_name, probability in selection["probabilities"].items():
        print(f"Model {model_name}: {probability * 100:.2f}%")

    print(f"Inference Time: {end - start:.2f}s\n")


def main():
    print("[INFO] *** Start LLM-Router ***")

    classifier = Classifier()

    while True:
        prompt = input("Dein Prompt: ")

        if prompt.strip().lower() == "exit":
            break

        process_prompt(classifier, prompt)

    print("[INFO] *** Stop LLM-Router ***")


if __name__ == "__main__":
    main()