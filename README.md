# AI Support Agent: Render Final Review

## Deployment
Upload the extracted files to a private GitHub repository root. Render Python service: build `pip install -r requirements.txt`, start `uvicorn main:app --host 0.0.0.0 --port $PORT`, Python 3.11.11. Link your Render Environment Group; use distinct long `DEMO_API_TOKEN` and `REVIEW_TOKEN` secrets. Initially set `LIVE_RAG=false`, `LIVE_GEMINI=false`, `ENABLE_LIVE_DRAFT_EVALUATION=false`.

## Knowledge ingestion
Place the **synthetic** `Synthetic_Customer_Support_Knowledge_Base.docx` in `knowledge/`. The actual document is not bundled in this ZIP; add it from your approved source. The parser requires `KB-### | Title` headings and explicitly checks that KB-008 is present. Run from a trusted local Python environment or one-off job using the same Pinecone environment settings:

`python ingest_knowledge.py --file knowledge/Synthetic_Customer_Support_Knowledge_Base.docx`

Check the dry-run source IDs, then deliberately upsert once:

`python ingest_knowledge.py --file knowledge/Synthetic_Customer_Support_Knowledge_Base.docx --apply`

Do not run ingestion on every Render web-service startup. Old KB-SAMPLE-001 vectors are not deleted automatically.

## Testing
Run `python tests/test_review.py` for tool-registry, auth, memory, HITL and ticket consistency. Run `python evaluate.py --out evaluation_results_after.csv` with live credentials for 24 actual retrieval observations. Reviewer relevance, completeness and groundedness fields must be assessed manually. No test is marked successful merely from an HTTP 200 or a source quotation match.

## API examples
POST `/support`, header `x-demo-token`: `{"thread_id":"final-order-001","user_id":"alice","query":"Where is ORD-100?"}`

POST `/support` for HITL: `{"thread_id":"final-hitl-001","user_id":"alice","query":"My account was hacked"}`

POST `/approve`, header `x-reviewer-token`: `{"thread_id":"final-hitl-001","user_id":"alice","approved":true}`

GET `/evaluation/tickets/{request_id}`, header `x-reviewer-token`: use `request_id` from the approval response's `tool_result` to verify ticket consistency.

POST `/evaluation/live-draft`, header `x-reviewer-token`: `{"query":"How can I dispute an invoice?"}`

## Important boundaries
The customer-facing live RAG path remains review-only. Reviewer drafts are never customer-deliverable. Routing activation deliberately remains disabled pending regression gating. Render Free SQLite is ephemeral. Demo tokens are not production authentication. This web service uses pre-indexed knowledge; document ingestion is a separate one-off script.
