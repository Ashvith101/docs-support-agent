# Deployment

**Status (2026-12-18).** Both images build. Docker Compose was run: database,
API and web containers start, and ingest and search work inside the containers.
The Kubernetes manifests were applied to a local single-node cluster (OrbStack's
built-in Kubernetes): all pods became ready and the ingest job ran from the
CronJob. Not tested: a multi-node cluster, a cloud provider, an ingress.

One fix came out of the first run: on a fresh cluster the API started before
Postgres and crashed about three times until the database was up. The API pod
now has an init container that waits for the database.

Image sizes: API 2.0 GB (Python, ONNX Runtime and the embedding model), web 951 MB.
Both can be made smaller; that work is not done.

## Docker Compose

```bash
cp .env.example .env            # add GROQ_API_KEY
docker compose up --build -d
docker compose run --rm api uv run --no-sync python -m app.ingest.run   # about 10 minutes the first time
open http://localhost:3000
```

## Kubernetes (kind, or OrbStack's built-in cluster)

```bash
kind create cluster --name docs-agent
docker build -t docs-agent-api:local backend
docker build -t docs-agent-web:local frontend
kind load docker-image docs-agent-api:local docs-agent-web:local --name docs-agent

kubectl create namespace docs-agent
kubectl -n docs-agent create secret generic docs-agent \
  --from-literal=GROQ_API_KEY="$GROQ_API_KEY" --from-literal=POSTGRES_PASSWORD="$(openssl rand -hex 16)"
kubectl apply -f deploy/k8s/app.yaml
kubectl -n docs-agent rollout status deploy/api

kubectl -n docs-agent create job first-ingest --from=cronjob/ingest     # load the docs once
kubectl -n docs-agent port-forward svc/api 8000:8000 &
kubectl -n docs-agent port-forward svc/web 3000:3000 &
```

What the manifests contain: a Postgres StatefulSet with a persistent volume, an
API Deployment (2 replicas, readiness and liveness probes on `/health`), a web
Deployment, Services, a ConfigMap, a Secret reference, and a nightly CronJob
that re-ingests changed pages and rebuilds the analytics rollup.
