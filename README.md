# LLM AutoRouter

A personal learning project focused on automatic LLM selection using a locally running classification model.

The goal is to select a suitable LLM based on the complexity and requirements of a user prompt while optimizing response quality, cost, and latency.

## Current Status

The project currently uses [Laya](https://huggingface.co/convaiinnovations/laya) as a local classification model.

Implemented features:

- Local prompt classification
- Automatic model selection between Opus, ChatGPT 5.6, and Mini
- Configurable routing criteria
- Interactive command-line interface
- Model probability distribution
- Inference time measurement
- Automated evaluation using JSON test datasets
- Export of evaluation results to JSON
- English and German prompt support

The current evaluation dataset contains 60 test prompts, equally distributed across three model categories and two languages.

## Roadmap

- [x] Local classifier integration
- [x] Basic model selection
- [x] Interactive CLI
- [x] Automated test prompt processing
- [x] JSON result export
- [ ] Automated accuracy and performance metrics
- [ ] Improve multilingual classification
- [ ] Optimize routing criteria
- [ ] Confidence-based fallback strategy
- [ ] OpenRouter API integration
- [ ] Cost and token tracking
- [ ] Model calibration and fine-tuning
- [ ] REST API using FastAPI
- [ ] Unit and integration tests
- [ ] Docker containerization
- [ ] CI/CD using GitHub Actions
- [ ] Automated security and dependency scanning

## Tech Stack

- Python
- Laya
- Hugging Face
- JSON
- Git

## Project Status

Early development / experimental.

The router currently performs model selection only. Forwarding requests to external LLM providers is not yet implemented. Routing accuracy and multilingual classification still require improvement.

This project is primarily intended for learning and experimenting with AI engineering, model evaluation, software architecture, and DevSecOps.