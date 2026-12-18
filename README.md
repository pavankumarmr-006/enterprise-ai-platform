# Enterprise AI Customer Intelligence & Operations Platform

## Project Overview

The Enterprise AI Customer Intelligence & Operations Platform is an end-to-end AI-powered application designed to help businesses analyze customer data, predict customer churn, understand support tickets, search company documents, and automate business operations with human approval.

## Modules

### Module 1 – Data Engineering & Exploratory Data Analysis
- Generated sample customer and support ticket datasets.
- Cleaned and processed data using Pandas and NumPy.
- Performed exploratory data analysis.
- Created visualizations to understand customer trends.

### Module 2 – Machine Learning
- Customer churn prediction.
- Revenue prediction using regression.
- Customer segmentation using clustering.
- Model training and evaluation.

### Module 3 – NLP & Deep Learning
- Natural language processing for support ticket intelligence.
- Text classification and information extraction.
- Transformer and LLM-based document understanding.

### Module 4 – Retrieval-Augmented Generation (RAG)
- Processed company policy documents.
- Split documents into text chunks.
- Generated embeddings.
- Stored and retrieved vectors using Qdrant.
- Implemented semantic search and cited question answering.
- Evaluated answer faithfulness using RAGAS.

### Module 5 – Dashboard Development
- Developed an interactive web dashboard.
- Integrated customer analytics and predictions.
- Added an AI knowledge assistant.
- Integrated support ticket and document intelligence.

### Module 6 – AI Business Operations Agent
- Implemented business operation requests.
- Added action validation and risk classification.
- Implemented Human-in-the-Loop approval.
- Added audit logging for agent activities.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- FastAPI
- HTML, CSS and JavaScript
- OpenRouter API
- OpenAI-compatible embedding models
- Qdrant Vector Database
- RAGAS
- Pytest

## Project Structure

```text
enterprise_ai_platform_new/
│
├── data/
├── docs/
├── outputs/
├── static/
├── app.py
├── create_sample_data.py
├── customer_segmentation.py
├── data_loader.py
├── document_processor.py
├── embedding_generator.py
├── evaluate_rag.py
├── rag_pipeline.py
├── semantic_search.py
├── text_chunker.py
├── train_models.py
├── vector_database.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/pavankumarmr-006/enterprise-ai-platform.git
cd enterprise-ai-platform
```

2. Create a virtual environment:

```bash
python -m venv .venv
```

3. Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Configure your environment variables in `.env` using `.env.example` as a reference. Never commit API keys.

6. Start the application:

```bash
python -m uvicorn app:app --reload
```

7. Open the application:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

## Evaluation

The project includes:
- Machine learning model evaluation.
- RAG answer faithfulness evaluation using RAGAS.
- Customer analytics.
- Agent approval and audit logging.

RAGAS evaluation results are saved under `outputs/`.

## Security

- API key authentication.
- Input validation.
- Agent action restrictions.
- Risk classification.
- Human approval for business operations.
- Audit logging.

## Future Improvements

- Improve RAG faithfulness to the target score above 0.85.
- Expand automated test coverage.
- Integrate real CRM and email services with appropriate approval controls.
- Deploy the application to a cloud environment.

## Author

Enterprise AI Customer Intelligence & Operations Platform – Project implementation and development.