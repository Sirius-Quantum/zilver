"""TLS policy for the Zilver network: TLS 1.3 only, on both ends.

Every SSLContext the node, registry and clients use comes from here, so the
floor is set in one place.
"""

from __future__ import annotations

import ssl

MIN_TLS = ssl.TLSVersion.TLSv1_3


def client_context(verify: bool | str = True) -> ssl.SSLContext:
    """Client context, TLS 1.3 minimum.

    verify=True  : system / certifi CA store
    verify=<path>: trust exactly that CA or self-signed node certificate (pinning)
    verify=False : no certificate check (still TLS 1.3); only for a node you
                   reach over a link you already trust
    """
    if isinstance(verify, str):
        ctx = ssl.create_default_context(cafile=verify)
    else:
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        if verify is False:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
    ctx.minimum_version = MIN_TLS
    return ctx


def run_uvicorn(app: object, *, host: str, port: int, log_level: str,
                ssl_keyfile: str | None, ssl_certfile: str | None) -> None:
    """uvicorn.run, with the server context raised to TLS 1.3."""
    import uvicorn
    config = uvicorn.Config(app, host=host, port=port, log_level=log_level,
                            ssl_keyfile=ssl_keyfile, ssl_certfile=ssl_certfile)
    config.load()
    if config.ssl is not None:
        config.ssl.minimum_version = MIN_TLS
    uvicorn.Server(config).run()
