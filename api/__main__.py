import uvicorn

import config

if __name__ == "__main__":
    s = config.settings()
    # Disable Uvicorn's forwarded-header rewriting (never use forwarded_allow_ips="*"):
    # api.server._client_ip inspects the real TCP peer IP and trusts X-Real-IP / X-Forwarded-For
    # strictly from Caddy on loopback / RFC1918 / ULA proxy networks.
    uvicorn.run("api.server:app", host=s.api_host, port=s.api_port, proxy_headers=False)
