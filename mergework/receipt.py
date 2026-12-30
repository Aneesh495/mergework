"""Sign canonical migration receipts under an operator-selected Ed25519 key."""
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .files import Error, canonical, fields, parse, require, unhex

DOMAIN = b"Mergework migration v1\x00"


def sign(receipt, key):
    require(len(key) == 32, "expected 32-byte private key")
    private = Ed25519PrivateKey.from_private_bytes(key)
    signature = private.sign(DOMAIN + canonical(receipt))
    return canonical(dict(receipt=receipt, signature=signature.hex()))


def verify(signed, public):
    require(len(public) == 32, "expected 32-byte trusted key")
    obj = fields(parse(signed), "receipt signature")
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(
            unhex(obj["signature"]), DOMAIN + canonical(obj["receipt"]))
    except InvalidSignature as exc:
        raise Error("signature", "invalid signature") from exc
    return obj["receipt"]
