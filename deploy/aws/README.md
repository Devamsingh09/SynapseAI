# Deploying the Synapse AI backend on AWS EC2

One EC2 instance runs two containers: the FastAPI backend and Caddy, which
serves HTTPS with a free Let's Encrypt certificate. The SQLite databases live
in a Docker volume, so they survive rebuilds. The frontend stays on Vercel,
which proxies the API paths to this server (`vercel.json`).

Cost: a t3.small is about $15 a month. The public IPv4 address (Elastic IP) adds about $3.60 a month. Stop the instance when you aren't using it.

## 1. Create the server (AWS console)

1. **EC2 → Launch instance**
   - AMI: **Ubuntu Server 24.04 LTS**
   - Type: **t3.small** (2 GB RAM) at least. A t3.micro (1 GB) runs out of memory loading PyTorch.
     The voice models add about 360 MB. If memory runs short, add `VOICE_ENABLE_SENSEVOICE=false`
     to `backend/.env`. This saves about 300 MB; tone then comes only from voice analysis and words.
   - Key pair: create one (e.g. `synapse`, .pem) and keep the file safe.
   - Storage: **30 GB** gp3.
   - Security group inbound rules: SSH 22 from **My IP**; HTTP 80 and HTTPS 443 from **Anywhere**.
2. **EC2 → Elastic IPs → Allocate**, then **Associate** it with the instance.
   Your host name is that IP with dashes plus `.sslip.io`, e.g. `13.233.10.20` → `13-233-10-20.sslip.io`.

## 2. Prepare the server

```bash
ssh -i synapse.pem ubuntu@<ELASTIC_IP>

# 2 GB swap as a safety net for model loading
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile \
  && sudo swapon /swapfile && echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Docker + compose plugin
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu && exit     # log out so the group change applies
```

Log in again and get the code:

```bash
ssh -i synapse.pem ubuntu@<ELASTIC_IP>
git clone https://github.com/Devamsingh09/SynapseAI.git
```

`backend/faiss_ethics_ch10/index.pkl` is stored with Git LFS, so a plain clone
only gets a small pointer file, and the app then crashes with
`UnpicklingError: invalid load key, 'v'`. Get the real file, either by
`sudo apt-get install -y git-lfs && cd SynapseAI && git lfs pull`, or by copying
it from your PC:

```powershell
scp -i synapse.pem backend\faiss_ethics_ch10\index.pkl ubuntu@<ELASTIC_IP>:~/SynapseAI/backend/faiss_ethics_ch10/
```

## 3. Secrets

From your PC (PowerShell, in the `SynapseAI` folder):

```powershell
scp -i synapse.pem backend\.env ubuntu@<ELASTIC_IP>:~/SynapseAI/backend/.env
```

On the server, run `nano ~/SynapseAI/backend/.env` and change the lines marked `[AWS]`:

```
FRONTEND_ORIGIN=https://<your-vercel-domain>
COOKIE_SECURE=true
```

`FRONTEND_ORIGIN` must be the exact Vercel address. The voice WebSocket only accepts that origin,
because the browser connects to this server directly: Vercel can't forward WebSockets.

(`DATA_DIR=/data`, `KEEPALIVE_ENABLED=false` and `VOICE_PUBLIC_WS_URL` are already set by docker-compose.yml.)

## 4. Start

```bash
cd ~/SynapseAI/deploy/aws
echo "SITE_ADDRESS=<ip-with-dashes>.sslip.io" > .env
docker compose up -d --build        # first build takes ~5-10 min, plus ~250 MB of voice models
docker compose logs -f backend      # wait for "Application startup complete"
```

Test it from anywhere:

```bash
curl https://<ip-with-dashes>.sslip.io/health
```

## 5. Point the frontend at it

In `vercel.json`, replace `thakurdev09-synapse-ai-backend.hf.space` with
`<ip-with-dashes>.sslip.io` in all rewrites, then push. Vercel redeploys.

## Updating later

```bash
cd ~/SynapseAI && git pull
cd deploy/aws && docker compose up -d --build
```

Back up the databases: `docker compose cp backend:/data ./data-backup`

Check that the voice models loaded: `curl https://<ip-with-dashes>.sslip.io/voice/config` shows
`server_voice` and the status of each model. Memory: `docker stats --no-stream`.
