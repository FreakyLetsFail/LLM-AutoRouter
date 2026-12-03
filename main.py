from router import Router
from classifier import Classifier
from dotenv import load_dotenv


def main():
    classifier = Classifier()
    router = Router()
    load_dotenv()

    prompt = input("Analyze the security architecture of a distributed microservice application running on Kubernetes. Identify potential vulnerabilities in authentication, network segmentation, and secret management, and propose a secure architecture that mitigates these risks.")



    model = classifier.predict(prompt)

    print(f"Ausgewähltes Modell: {model}")


if __name__ == "__main__":
    main()