from dotenv import load_dotenv
load_dotenv()

from time import perf_counter
from classifier import Classifier


def main():
    print("[INFO] *** Start LLM-Router ***")
    classifier = Classifier()


    prompt = "Analyze the security architecture of a distributed microservice application running on Kubernetes. Identify potential vulnerabilities in authentication, network segmentation, and secret management, and propose a secure architecture that mitigates these risks."


    time_to_decide_start = perf_counter()
    model = classifier.predict(prompt)
    time_to_decide_end = perf_counter()

    print("[INFO] Ausgewähltes Model:")
    for model_name,probability in model["answers"]["model_selection"]["probabilities"].items():
        print(f"Model {model_name}: {probability*100:.2f}%")
    print(f"Inference Time: {time_to_decide_end - time_to_decide_start:.2f}s")
    


if __name__ == "__main__":
    main()