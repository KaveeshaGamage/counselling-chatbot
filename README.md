# Ontology-enhanced RAG student support chatbot

A counselling support chatbot for KDU undergraduates. It gives preliminary
guidance only and is not a replacement for a qualified counsellor.

## Setup

1. Install Python 3.10+ and Ollama (https://ollama.com).
2. `ollama pull gemma3:12b` and `ollama pull nomic-embed-text`
3. `pip install -r requirements.txt`
4. `streamlit run app.py`
5. `python evaluate.py` runs the tests and writes `results.csv`.

## Files

- `app.py`: chat interface
- `rag.py`: document indexing, retrieval, ontology rules and answer generation
- `ontology.ttl`: concerns, resources and referral services
- `docs/`: knowledge documents (`uni_` files are KDU information)
- `evaluate.py`: test queries

## Adding documents

Put .txt or .pdf files in `docs/`. For each new one, add a GuidanceDocument in
`ontology.ttl` whose `:source` is the file name, and link it to a concern.
Restart the app afterwards.

## Limitations

Crisis detection uses English keyword matching and can miss other wording.
The knowledge base is small, and service details and helpline numbers can change.
