# services/imaging/

Python image service (FastAPI + OpenCV + NumPy + reedsolo). Built in Phase 3.

- `POST /mark`: takes a PDF and recipients, returns marked PDFs and shift patterns.
- `POST /trace`: takes photo(s) and candidate patterns, returns the matched copy, confidence and reason (or "no reliable match").
- `GET /health`

Code here comes from proven research in `research/`.
