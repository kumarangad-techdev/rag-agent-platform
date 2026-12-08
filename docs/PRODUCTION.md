# Production deployment

The supported production target is one Docker Compose app instance with one persistent data
volume. The production profile requires a shared bearer token and an explicit host allowlist.
It does not provide individual user accounts, role-based access, horizontal scaling, TLS
termination or managed backups.

## Start the service

From the repository root:

1. Copy `.env.example` to `.env`.
2. Generate a token with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and set
   `RAG_ACCESS_TOKEN` in `.env`.
3. Set `RAG_TRUSTED_HOSTS` to a JSON list containing the public hostname and the local probe hosts,
   for example `RAG_TRUSTED_HOSTS=["rag.example.com","127.0.0.1","localhost"]`.
4. Run `docker compose up --build -d`.

Compose refuses to start without a token. The app also validates production settings at startup.
Keep `.env` out of source control. For managed container platforms, inject the token from the
platform's secret manager instead of storing it in a file.

The app listens on `127.0.0.1:8000` on the Docker host. Configure a host-level reverse proxy to
serve HTTPS and forward requests to that port while preserving the original `Host` header. The
proxy should cap request bodies to the configured combined upload size plus multipart overhead;
the default application limits are 10 MB per file, 25 MB per request and 10 files. Apply
connection and request rate limits at the proxy as well.

The first start downloads the embedding model from Hugging Face into the persistent volume, so
allow outbound access during initialization or prepopulate the model cache. Live mode also needs
outbound access to its configured model provider; web search needs outbound access when enabled.

The UI prompts for the shared token and keeps it in browser memory only. A page reload requires
signing in again. Every holder has full read, upload and delete access to the shared document
collection. Rotate the token by changing `RAG_ACCESS_TOKEN` and recreating the app container.
Use HTTPS whenever a token crosses a network.

## Health and runtime

* `GET /healthz` is an unauthenticated liveness check.
* `GET /readyz` checks that the local vector store can answer a count query. Docker uses this for
  its health status.
* `GET /api/health` returns mode and collection counts and requires the access token in production.

The image runs as an unprivileged user with a read-only root filesystem, drops Linux capabilities,
and only writes application data under `/data`. Compose keeps `/data` in the `ragdata` named
volume and adds a writable temporary filesystem at `/tmp`. Leave the app at one replica: its
ChromaDB `PersistentClient` uses local filesystem storage and this app has no distributed vector
store or cross-process coordination layer.

Python dependency declarations are version ranges rather than a complete lockfile. Build and
promote one image artifact, record its digest, and avoid rebuilding an existing production tag
during deployment.

## Backups and upgrades

Back up the entire `ragdata` volume, including both `/data/rag` and `/data/hf`. Stop the app before
copying the volume so ChromaDB and SQLite are quiescent, then restart it after the backup. Store
backups outside the Docker host and periodically verify that a copy can be restored. A restore
replaces the volume contents; keep the app stopped during restore.

Before upgrading, take a backup and deploy the newly built image. Keep the backup until the new
version has passed its health check and a document query. ChromaDB compatibility across major
dependency upgrades is not guaranteed by this application; restore the backup or follow the
upstream ChromaDB migration guidance if an upgrade cannot open the existing store.

## Python deployment

For a non-container deployment, set `RAG_ENVIRONMENT=production`, `RAG_ACCESS_TOKEN` and an
explicit JSON `RAG_TRUSTED_HOSTS` value before starting `python -m rag_agent_platform`. Keep the
server on a private interface behind a TLS reverse proxy. The default CLI bind is loopback; use
`--host 0.0.0.0` only when a firewall or private container network prevents direct public access.

Production mode is a security baseline for a single trusted team or private installation. It does
not include a request-rate limiter, audit trail, per-user identity, metrics endpoint, or managed
storage. Put those controls in the surrounding platform when the deployment requires them.
