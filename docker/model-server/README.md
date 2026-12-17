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
`http://127.0.0.1:5000` reaches MLflow on the host, not from a Pod.

## Image reference

`RELEASE_K8S_CONTAINER_IMAGE` defaults to `mlops-model-server:local` with
`imagePullPolicy: IfNotPresent`. A local Minikube node does not see the host
Docker images; load the image with `minikube image build` or `minikube image load`.

A public GHCR tag can be passed as the same variable, for example
`ghcr.io/<owner>/universal-mlops/mlops-model-server:<git-sha>`. The manifests
do not add `imagePullSecrets` and do not contain registry tokens. A private
package will not pull until a secret is created outside this agent.

## What the Release Agent checks

After `kubectl apply`, the agent waits for `kubectl rollout status` (default
120s, `RELEASE_K8S_ROLLOUT_TIMEOUT_SECONDS`). It then probes `GET /ready`
through the Kubernetes API service proxy. `POST /predict` is optional and
requires an explicit JSON payload (`records` or `instances`); the agent cannot
invent one for every model.

These checks are unit-tested with a fake kubectl runner and a fake HTTP
transport. One local Minikube run also executed them with `KubectlDeployer`:
rollout, `GET /ready`, and `POST /predict` succeeded in `mlops-release-test`.
Cold loading of that model took about 3.5 minutes, so the 120-second default
was not enough for the first start. That cluster did not resolve
`host.minikube.internal` from a Pod until the optional host alias was set;
leave `RELEASE_K8S_HOST_ALIAS_IP` unset where CoreDNS already resolves the
name. Champion promotion did not run because the candidate had no registered
model version. Live rollback was not tested.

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
