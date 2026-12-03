from dotenv import load_dotenv

load_dotenv()

from time import perf_counter
from classifier import Classifier
from evaluation import Evaluation


def process_prompt(classifier, prompt):
    start = perf_counter()
    result = classifier.predict(prompt)
    end = perf_counter()

    selection = result["answers"]["model_selection"]

    print(f"\n[INFO] Ausgewähltes Modell: {selection['choice']}")

    for model_name, probability in selection["probabilities"].items():
        print(f"Model {model_name}: {probability * 100:.2f}%")

    print(f"Inference Time: {end - start:.2f}s\n")


def start_processing():
    print("[INFO] *** Start LLM-Router ***")

    classifier = Classifier()

    while True:
        prompt = input("Dein Prompt: ")

        if prompt.strip().lower() == "exit":
            break

        process_prompt(classifier, prompt)

    print("[INFO] *** Stop LLM-Router ***")


def process_test_prompts(classifier, test_prompt):

    result_test_prompts = classifier.predict(test_prompt)
    #print(result_test_prompts)

    return result_test_prompts

def start_processing_test_prompt():
    print("[INFO] *** Start Processing Test Prompts***")

    classifier = Classifier()
    evaluation = Evaluation()

    data = evaluation.read_json()

    for test_case in data:
        processed_data = process_test_prompts(classifier, test_case["prompt"])
        selection = processed_data["answers"]["model_selection"]
        test_case["actual_model"] = selection['choice']
        test_case["probabilities"] = selection['probabilities']

    evaluation.write_json(data)
    print("[INFO] *** Stop LLM-Router ***")

def evaluation_test():
    evaluation = Evaluation()

    evaluation.read_json()

def main():

    #evaluation_test()
    #start_processing()
    start_processing_test_prompt()


if __name__ == "__main__":
    main()