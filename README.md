# Campus Ops Assistant

Ask about equipment availability, access, checkout, and maintenance using a synthetic campus inventory and policy corpus. For a demo, try “Can I check out EQ-102 during maintenance?” The answer combines an exact inventory lookup with a retrieved policy, then displays both sources.

## Run in two minutes

Requires Python 3.12. Extract the ZIP, open a terminal in the project folder, and run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python eval.py
python -m uvicorn app:app --port 8080
```

Open http://127.0.0.1:8080. Use the examples for a combined answer, a document-only answer, and a separate out-of-scope question such as “What is the capital of Mars?” Demo mode uses deterministic lexical vectors and extracts source text. It uses no paid services, external vector database, or live LLM.

## Design

- **Structured data** — Load equipment CSV into a read-only in-memory SQLite table at startup. Resolve inventory by known item name or equipment ID through parameterized SQL. This demo does not implement arbitrary natural-language SQL or inventory aggregation.
- **Unstructured data** — Each synthetic policy is a short text passage. Cloud mode embeds passages with Vertex AI and stores vectors plus source IDs in Qdrant. The index name is derived from dataset and model configuration; the embedded snapshot is replaced by a new collection when the corpus changes.
- **Answers** — Retrieve the top three cloud passages and send them alongside matched SQL records to Gemini. Validate returned citation IDs against the supplied evidence. Citation validation confirms that an ID was supplied, and the evaluator separately checks expected facts. The app does not verify every statement semantically.
- **Operations** — Cloud Run IAM gates access to the whole demo. Structured application logs emit request ID, latency, mode, and citation count. Responses include model token usage when supplied by Vertex AI. The demo has one corpus and one access level.

## Deploy a private Cloud Run pilot

Start with a billing-enabled GCP project and an HTTPS Qdrant cluster, or arrange access to existing instances. These services can incur charges. Run commands from the project directory in a shell with `gcloud`. The deployer needs permission to enable APIs, create service accounts and secrets, set IAM, and deploy Cloud Run. If you lack those permissions, use a project administrator's existing runtime account, build account, and secret.

```bash
gcloud auth login
export PROJECT_ID="YOUR_GCP_PROJECT_ID"
export REGION="us-central1"
export QDRANT_URL="https://YOUR_QDRANT_ENDPOINT"
export RUNTIME_SA="campus-ops-run@${PROJECT_ID}.iam.gserviceaccount.com"
gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com aiplatform.googleapis.com secretmanager.googleapis.com
gcloud iam service-accounts create campus-ops-run --display-name="Campus Ops runtime"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:$RUNTIME_SA" --role=roles/aiplatform.user
```

Create a Secret Manager secret named `campus-ops-qdrant-key` with the Qdrant key as its value. Give the runtime account Secret Accessor on just this secret:

```bash
gcloud secrets add-iam-policy-binding campus-ops-qdrant-key \
  --member="serviceAccount:$RUNTIME_SA" --role=roles/secretmanager.secretAccessor

gcloud run deploy campus-ops --source . --region "$REGION" \
  --service-account "$RUNTIME_SA" --no-allow-unauthenticated \
  --max-instances 2 --timeout 60 \
  --set-env-vars="APP_MODE=cloud,GOOGLE_CLOUD_PROJECT=$PROJECT_ID,QDRANT_URL=$QDRANT_URL,GEMINI_MODEL=gemini-3.8-flash" \
  --set-secrets="QDRANT_API_KEY=campus-ops-qdrant-key:latest"
```

If the source build fails on IAM, grant the actual source build identity Cloud Run Builder (`roles/run.builder`) per Google's source deployment docs. If the model is unavailable in the project, set `GEMINI_MODEL` and `GEMINI_REGION` to a supported model and location. The runtime needs Qdrant permissions to create a collection, upsert points, and read from it.

With Cloud Run Invoker access, run a local authenticated proxy in a second terminal and evaluate against it:

```bash
gcloud run services proxy campus-ops --region us-central1 --port 8080
```

```bash
python eval.py --url http://127.0.0.1:8080 --output cloud-evaluation.json
```

The report records expected citations, simple fact checks, invalid/missing evidence behavior, p95 HTTP latency across ten examples, and provider usage per answer when available. This is a smoke evaluation. Add questions written by an actual pilot user before reporting answer quality on a broader workload.

## Shortest path to credible evidence

1. Run locally, read `Engine.lookup`, `Engine.retrieve`, and `Engine.ask`, and change an inventory record or policy. Rerun the evaluation and explain any result that changed.
2. Deploy and capture your actual Cloud Run revision and evaluation report. Keep the service private. Grant an agreed reviewer Cloud Run Invoker only if needed.
3. Ask one real user to try a workflow using approved data. Write down their requirement, the issue they found, and your before/after result. Use synthetic data until you have permission to use anything else.
4. Describe your personal contribution accurately. The starter was AI-generated. A run against local fixtures supports a local demo claim. A successful deployment supports a cloud deployment claim. Usage, production outcomes, and operational reliability require evidence from the actual pilot.

### Verification included

- Ten local end-to-end cases in `local-evaluation.json`.
- Cloud request flow checked with mocked responses. Live Cloud Run, Vertex AI, and Qdrant provisioning require your accounts. The included sample inventory and policy corpus are synthetic.

### References

- [Cloud Run source deployment](https://docs.cloud.google.com/run/docs/deploying-source-code)
- [Cloud Run build service account](https://docs.cloud.google.com/run/docs/configuring/services/build-service-account)
- [Google Cloud text embeddings](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/get-text-embeddings)
- [Google Cloud model lifecycle](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions)
- [Qdrant Query API](https://api.qdrant.tech/api-reference/search/query-points)
