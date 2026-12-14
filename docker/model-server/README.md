# Model server (Release Agent target)

Matches `release_agent.k8s.manifests`:

- Port **8080**
- `GET /ready`
- Env: `MODEL_URI`, `MLFLOW_TRACKING_URI`, optional `MLFLOW_RUN_ID`, `PROCESSED_DATASET_ID`
- `POST /predict` with `records` or `instances`

## Build into Minikube (preferred when Docker Desktop is unstable)

```powershell
minikube image build -t mlops-model-server:local ./docker/model-server
```

## Tracking URI from Minikube pods

Compose MLflow on the host is reachable as:

```text
http://host.minikube.internal:5000
```

MLflow `--allowed-hosts` must include `host.minikube.internal` (see
`docker/mlflow/entrypoint.sh`). Set `RELEASE_MLFLOW_TRACKING_URI` accordingly
before `release_model`.

Driver note: this cluster uses Minikube `driver=docker` + `runtime=containerd`.
Prefer `minikube image build` / `minikube image load` over assuming Docker
Desktop alone is healthy.
