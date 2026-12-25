# Deploying to DigitalOcean (Ports 80/443 with Docker)

This guide matches the **Production Deployment** band of the architecture diagram.

## 1. Build & Test Locally with Docker

```bash
# Build image
docker build -t enterprise-incident-copilot:latest .

# Run locally with your .env and persistent volume
docker compose up --build -d

# Check health
curl http://127.0.0.1:8000/api/health
```

## 2. Push Image (Optional — DigitalOcean Container Registry / Docker Hub)

```bash
docker tag enterprise-incident-copilot:latest <your-registry>/enterprise-incident-copilot:latest
docker push <your-registry>/enterprise-incident-copilot:latest
```

## 3. Provision a DigitalOcean Droplet

1. Create an **Ubuntu 24.04 LTS** Droplet (2 vCPU / 2–4 GB RAM is plenty to start).
2. Allow inbound ports **22** (SSH), **80** (HTTP), and **443** (HTTPS) in the DigitalOcean Cloud Firewall.
3. SSH in and install Docker Engine + Compose plugin.
4. Copy this project (or pull your image) onto the Droplet and create `.env` with your production keys (`chmod 600 .env`).
   - Use **Pinecone + OpenAI** for cloud vector storage & `gpt-5-mini`, **or** keep **Groq + Local SQLite Hybrid** to minimize cost.
   - Add **`TAVILY_API_KEY`** to enable live web search fallback.

## 4. Expose Ports 80/443 Safely with Caddy

Ready-to-use files are included: [Caddyfile](Caddyfile) and [docker-compose.prod.yml](../docker-compose.prod.yml).

```bash
# Point your DNS A record to the Droplet IP, then start both app + Caddy TLS:
DOMAIN=copilot.yourdomain.com docker compose -f docker-compose.prod.yml up --build -d
```

Caddy automatically provisions and renews Let's Encrypt HTTPS certificates on ports 80 and 443 and proxies to the internal FastAPI container on port `8000`.

### Optional: Batch Ingest Runbooks Inside Docker
```bash
docker compose -f docker-compose.prod.yml exec incident-copilot python scripts/ingest_runbooks.py data/sample_runbooks
```

## 5. Security Checklist

- Rotate any API key that was ever shared in chat or committed to Git.
- Keep `.env` out of Docker images (enforced by `.dockerignore`) and set `LANGGRAPH_STRICT_MSGPACK=true`.
- Note: SQLite is ideal for single-instance Droplets. If you scale horizontally to multiple replicas later, swap `AsyncSqliteSaver` for `langgraph-checkpoint-postgres` and use Pinecone for the vector store.
