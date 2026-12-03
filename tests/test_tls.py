"""TLS 1.3 floor on every Zilver connection."""

from __future__ import annotations

import datetime as dt
import socket
import ssl
import threading

import pytest

from zilver._tls import MIN_TLS, client_context, run_uvicorn


@pytest.mark.parametrize("verify", [True, False])
def test_client_context_floor(verify: bool) -> None:
    ctx = client_context(verify)
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_3
    assert (ctx.verify_mode == ssl.CERT_REQUIRED) is verify


def test_node_and_registry_clients_use_floor() -> None:
    from zilver.client import NodeClient, RegistryClient
    for cls in (NodeClient, RegistryClient):
        c = cls("https://127.0.0.1:1")
        ctx = c._client._transport._pool._ssl_context
        assert ctx.minimum_version == ssl.TLSVersion.TLSv1_3


def _cert(tmp):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    k = ec.generate_private_key(ec.SECP256R1())
    n = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = dt.datetime.now(dt.timezone.utc)
    c = (x509.CertificateBuilder().subject_name(n).issuer_name(n).public_key(k.public_key())
         .serial_number(1).not_valid_before(now - dt.timedelta(minutes=1))
         .not_valid_after(now + dt.timedelta(hours=1))
         .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), False)
         .sign(k, hashes.SHA256()))
    cp, kp = tmp / "c.pem", tmp / "k.pem"
    cp.write_bytes(c.public_bytes(serialization.Encoding.PEM))
    kp.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                   serialization.NoEncryption()))
    return str(cp), str(kp)


def _handshake(server_ctx: ssl.SSLContext, cafile: str) -> str:
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    port = srv.getsockname()[1]

    def serve() -> None:
        conn, _ = srv.accept()
        try:
            with server_ctx.wrap_socket(conn, server_side=True) as s:
                s.recv(1)
        except (ssl.SSLError, OSError):
            pass

    t = threading.Thread(target=serve, daemon=True); t.start()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
            with client_context(cafile).wrap_socket(raw, server_hostname="localhost") as s:
                v = s.version(); s.sendall(b"x"); return v
    finally:
        t.join(5); srv.close()


def test_pinned_node_cert_tls13_and_tls12_refused(tmp_path) -> None:
    cert, key = _cert(tmp_path)
    good = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); good.load_cert_chain(cert, key)
    assert _handshake(good, cert) == "TLSv1.3"
    old = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); old.maximum_version = ssl.TLSVersion.TLSv1_2
    old.load_cert_chain(cert, key)
    with pytest.raises(ssl.SSLError):
        _handshake(old, cert)


def test_run_uvicorn_hardens_server(tmp_path, monkeypatch) -> None:
    import uvicorn
    cert, key = _cert(tmp_path)
    seen = {}
    monkeypatch.setattr(uvicorn.Server, "run", lambda self, *a, **k: seen.setdefault("ctx", self.config.ssl))
    run_uvicorn(lambda *a: None, host="127.0.0.1", port=0, log_level="warning",
                ssl_keyfile=key, ssl_certfile=cert)
    assert seen["ctx"].minimum_version == MIN_TLS


def test_pin_accepts_its_cert_and_rejects_a_lookalike(tmp_path) -> None:
    from zilver._tls import node_context, pinned_context
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    cert_a, key_a = _cert(tmp_path / "a")
    cert_b, _ = _cert(tmp_path / "b")          # same CN and SAN, different key
    srv = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); srv.load_cert_chain(cert_a, key_a)
    pem_a = open(cert_a).read(); pem_b = open(cert_b).read()

    def shake(ctx: ssl.SSLContext) -> str:
        s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1)
        port = s.getsockname()[1]

        def serve() -> None:
            conn, _ = s.accept()
            try:
                with srv.wrap_socket(conn, server_side=True) as w:
                    w.recv(1)
            except (ssl.SSLError, OSError):
                pass
        t = threading.Thread(target=serve, daemon=True); t.start()
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
                with ctx.wrap_socket(raw, server_hostname="anything") as w:
                    w.sendall(b"x"); return w.version()
        finally:
            t.join(5); s.close()

    assert shake(pinned_context(pem_a)) == "TLSv1.3"
    with pytest.raises(ssl.SSLCertVerificationError):
        shake(pinned_context(pem_b))
    assert node_context(True, pem_a).verify_mode == ssl.CERT_REQUIRED
    assert node_context(True, None).check_hostname              # CA path when no pin
    assert not node_context(False, pem_a).check_hostname        # explicit opt-out wins
