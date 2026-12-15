# V1 Requirements

V1 is an Azure-native multi-agentic RAG system.

## Azure-first rule

All major components must have an Azure execution path:

- FastAPI backend
- Streamlit UI
- Python scripts
- Evaluation jobs
- Logging
- Deployment workflow

## Approved index fields

V1 reads only the fields listed in `APPROVED_INDEX_FIELDS`
(`backend/constants.py`). Any other fields in the index are ignored.
