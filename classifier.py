from laya import Router

questions = {
    "model_selection": {
        "type": "choice",
        "instructions": "Which LLM should do this Work?",
        "criteria": {
            "opus": (
                "Complex software engineering, advanced programming, "
                "software architecture, security analysis, complex debugging, "
                "multi-step reasoning, and tasks requiring deep analytical "
                "thinking or understanding of multiple interconnected systems."
            ),
            "chatgpt5.6": (
                "General conversation, everyday questions, standard programming "
                "tasks, basic debugging, educational explanations, creative "
                "writing, brainstorming, technical documentation, and "
                "moderately complex reasoning tasks."
            ),
            "mini": (
                "Simple and clearly defined tasks, basic financial calculations, "
                "data extraction, text classification, summarization, "
                "translation, formatting, and straightforward factual questions "
                "that do not require advanced reasoning."
            )
        }
    }

}

class Classifier:
    def __init__(self):
        self.router = Router()

    def predict(self, prompt):
        return self.router.predict(prompt, questions)
        
