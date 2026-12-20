# Public demo from the laptop (Cloudflare quick tunnel)

Costs nothing: no cloud account, no card. Benchmarks come from the laptop anyway, so the demo runs there too.

```
internet -> Cloudflare -> cloudflared -> filter (Caddy) -> api:8000
```

`filter` forwards only `/health` and `/predict/*`; everything else (`/metrics`, `/admin/*`, `/docs`, `/openapi.json`) is a 404. Neither `filter` nor `cloudflared` publishes a host port, and Redis, Prometheus and Grafana are never behind the tunnel.

## Prerequisites

- Docker Desktop running; a `.env` at the repo root (copy `.env.example`): set `GRAFANA_ADMIN_PASSWORD` and `FERRY_ADMIN_TOKEN`.
- Set `FERRY_RATE_LIMIT_PER_MIN` (for example `30`) in `.env`: it is the per-IP limit on `/predict`. Empty or 0 turns it off, which is fine locally but not for a public run.

## Start

```
docker compose --profile public up -d --build
docker compose logs cloudflared | grep trycloudflare.com     # the public URL
```

Plain `docker compose up` does not start the tunnel. Port 8000 is published on `127.0.0.1` only, so it is not reachable from the LAN.

## Smoke tests

```
URL=https://<random>.trycloudflare.com
curl -i $URL/health                                              # 200
curl -H "Content-Type: application/json" -d '{"text":"great"}' $URL/predict/distilbert   # 200
curl -i $URL/metrics; curl -i $URL/admin/models; curl -i $URL/docs   # all 404
for i in $(seq 1 40); do curl -s -o /dev/null -w "%{http_code} " -H "Content-Type: application/json" -d '{"text":"x"}' $URL/predict/distilbert; done   # 429 once past the limit
```

Short Locust run against the public URL (a few users, 30 s; the rate limit will trigger 429s, raise it for this run):

```
uv run locust -f loadtest/locustfile.py --headless -u 5 -r 5 -t 30s --host $URL
```

## Stop

```
docker compose --profile public down
```

## How the client IP is found

Every tunnelled request reaches the api from the `filter` container, with Cloudflare's `CF-Connecting-IP` header set to the visitor. The api believes that header only when the connection's peer is the address `FERRY_TRUSTED_PROXY` (`filter`, a Compose hostname) resolves to; any other peer, such as a direct client on port 8000, is keyed by its own address, so a forged header does nothing. The filter is reachable only from the Compose network, and Cloudflare sets the header at its edge (a request that sends its own `CF-Connecting-IP` through the tunnel gets a 403 from Cloudflare). IPv6 clients are keyed by their /64, since one client can pick any address in it.

## Limits

- The URL changes each time the tunnel starts.
- Online only while the laptop (and Docker) is running.
- Quick tunnels are meant for testing and demos: no uptime guarantee.
- The rate limit is in memory, one window per minute, one worker. A fixed window lets a client send up to 2x the limit across a minute boundary (end of one minute, start of the next), and a burst that straddles the boundary may see no 429 at all, so the smoke-test loop above can come back all 200: run it again.
- After the `filter` container is recreated it can get a new address, which the api re-resolves at most every 30 s; until then every tunnelled visitor is keyed by the filter's address and shares one bucket.

## Optional upgrades

- Stable URL: a free Cloudflare account, a domain, and a named tunnel (`cloudflared tunnel create`; ingress rules with `path:` per allowed route instead of the filter, or keep the filter).
- Always-on API-only demo: a Hugging Face Space (free) running the container, without Grafana.
