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

Set `RELEASE_MLFLOW_TRACKING_URI` accordingly before `release_model`.

### DNS: CoreDNS preferred, optional host alias

Pods do not inherit the Minikube node `/etc/hosts` entry. Prefer cluster
**CoreDNS** resolving `host.minikube.internal` when available.

If CoreDNS does not resolve the name, set optional
`RELEASE_K8S_HOST_ALIAS_IP` to a valid IPv4 (often the Docker Desktop host
gateway on Windows). The Release Agent then emits Deployment `hostAliases`
for `host.minikube.internal` only. Leave the variable **unset** in
environments that do not need it — there is no default IP in code.

Docker Desktop gateway addresses are environment-specific; do not commit them.

### MLflow allowed-hosts

MLflow `--allowed-hosts` must include `host.minikube.internal` (see
`docker/mlflow/entrypoint.sh`). After pulling entrypoint changes, rebuild:

```powershell
docker compose up -d --build mlflow
```

Driver note: this cluster often uses Minikube `driver=docker` +
`runtime=containerd`. Prefer `minikube image build` / `minikube image load`
over assuming Docker Desktop alone is healthy.
