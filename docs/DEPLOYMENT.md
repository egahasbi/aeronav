# Deploying AeroNav

## 1 GB RAM VPS Deployment (Docker Compose + Reverse Proxy)

```bash
git clone https://github.com/egahasbi/aeronav.git aeronav
cd aeronav
# Optional: fetch yolov8n.onnx before starting
python3 scripts/fetch_model.py
docker compose up -d --build
```

`docker-compose.yml` enforces `mem_limit: 256m`, `memswap_limit: 512m`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, single `uvicorn --workers 1`, and binds `8085:8000` (configurable via `AERONAV_PORT`).

### Example Caddy Reverse Proxy (`https://aeronav.ehrdev.my.id`)

```caddyfile
aeronav.ehrdev.my.id {
    reverse_proxy 127.0.0.1:8085
}
```

### Example Nginx Reverse Proxy (WebSocket Enabled)

```nginx
server {
    listen 80;
    server_name aeronav.ehrdev.my.id;

    client_max_body_size 3M;

    location / {
        proxy_pass http://127.0.0.1:8085;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## Optional Local ROS 2 Humble & PX4 SITL Stack

On a local Linux or WSL2 machine (not on the 1 GB VPS):

```bash
docker compose -f docker-compose.ros2.yml up
```

To stream an exported QGroundControl `.plan` mission directly to PX4 SITL over UDP:

```bash
python px4_bridge/mavlink_offboard_sitl.py --connect udp:127.0.0.1:14540 --plan aeronav_mission.plan
```
