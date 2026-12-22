"""Sign-in for farmers, experts and admins. A farmer makes their own account and sees only their own plots.

Passwords: PBKDF2-HMAC-SHA256, a random 16-byte salt per user, 240,000 rounds.
Tokens:    "<payload>.<signature>", payload = base64 JSON {u, r (role), exp}; signed with HMAC-SHA256 using a
           random secret kept in the database (meta "auth"), so every server accepts the same tokens. 12 hours.
Wrong passwords: 5 for one user name (or 20 from one address) within 15 minutes blocks that name or address
           for the rest of the 15 minutes. Counted in the database, so it holds across servers.
The default admin is created from ADMIN_PASSWORD (user name ADMIN_USER, default "admin") on first start.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time

from . import db

ROUNDS = 240_000
TOKEN_HOURS = 12
FARMER_HOURS = 30 * 24                  # a farmer opens the app every few days; 12 hours would mean a new sign-in each time
WINDOW_S = 15 * 60
MAX_PER_USER = 5
MAX_PER_ADDR = 20
MAX_SIGNUPS = 15                         # new accounts from one address in an hour (a village or class may share one)
ROLES = ("admin", "expert", "farmer")
STAFF = ("admin", "expert")


# ------------------------------------------------------------------ passwords
def hash_password(pw: str, salt: bytes | None = None, rounds: int = ROUNDS) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, rounds)
    return f"pbkdf2_sha256${rounds}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def check_password(pw: str, stored: str) -> bool:
    try:
        algo, rounds, salt, dk = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        got = hashlib.pbkdf2_hmac("sha256", pw.encode(), base64.b64decode(salt), int(rounds))
        return hmac.compare_digest(got, base64.b64decode(dk))
    except Exception:
        return False


# ------------------------------------------------------------------ users
def _users():
    return db.get()["users"]


def create_user(username: str, password: str, role: str = "expert") -> dict:
    if role not in ROLES:
        raise ValueError("role must be admin, expert or farmer")
    username = username.strip().lower()
    if not username or len(password) < 8:
        raise ValueError("a user name and a password of at least 8 characters are needed")
    doc = dict(username=username, role=role, password=hash_password(password), created=time.time())
    _users().insert_one(doc)
    db.saved()
    return {"username": username, "role": role}


def sign_up(username: str, password: str, name: str, village: str = "", addr: str = "", now: float | None = None) -> dict:
    """A farmer's own account. ValueError for bad input, KeyError for a taken name, TooManyAttempts for a flood."""
    from pymongo.errors import DuplicateKeyError
    now = now or time.time()
    username, name, village = username.strip().lower(), " ".join(name.split())[:60], " ".join(village.split())[:60]
    if not name:
        raise ValueError("Enter your name.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,23}", username):
        raise ValueError("User name: 3 to 24 letters or numbers, no spaces.")
    if not 8 <= len(password) <= 200:
        raise ValueError("Password: at least 8 characters.")
    if username in ("admin", "expert", (os.environ.get("ADMIN_USER") or "admin").strip().lower()):
        raise KeyError("That user name is taken.")
    seen = db.get()["signups"]
    if addr and seen.count_documents({"addr": addr, "ts": {"$gte": now - 3600}}) >= MAX_SIGNUPS:
        raise TooManyAttempts(3600, "Too many new accounts from this network. Try again in an hour.")
    if _users().find_one({"username": username}, {"_id": 1}):
        raise KeyError("That user name is taken.")
    try:
        _users().insert_one(dict(username=username, role="farmer", name=name, village=village,
                                 password=hash_password(password), created=now))
    except DuplicateKeyError:
        raise KeyError("That user name is taken.")
    seen.insert_one({"addr": addr, "ts": now})
    seen.delete_many({"ts": {"$lt": now - 3600}})
    db.saved()
    return session(username, "farmer", name, village, now)


def session(username: str, role: str, name: str | None = None, village: str | None = None, now: float | None = None) -> dict:
    hours = FARMER_HOURS if role == "farmer" else TOKEN_HOURS
    return {"token": make_token(username, role, hours, now), "username": username, "role": role,
            "name": name or username, "village": village or "", "expires_in": hours * 3600}


def farmers() -> list[dict]:
    return list(_users().find({"role": "farmer"}, {"_id": 0, "username": 1, "name": 1, "village": 1, "created": 1}).sort("created", -1))


def setup_steps(d):
    """Part of the first-start setup (runs under the database lock): indexes, token secret, default admin."""
    d["users"].create_index("username", unique=True)
    d["login_fails"].create_index("ts")
    if not d["meta"].find_one({"_id": "auth"}):
        d["meta"].insert_one({"_id": "auth", "secret": secrets.token_hex(32)})
    pw = os.environ.get("ADMIN_PASSWORD", "")
    name = (os.environ.get("ADMIN_USER") or "admin").strip().lower()
    if pw and not d["users"].find_one({"role": "admin"}):
        d["users"].insert_one(dict(username=name, role="admin", password=hash_password(pw), created=time.time()))
        print(f"[auth] created the admin user '{name}' from ADMIN_PASSWORD")


def ensure_admin_from_env():
    """The admin follows ADMIN_PASSWORD: created if missing, and given the new password when the value on
    the server changes (how a forgotten password is reset). The same value again changes nothing."""
    pw = os.environ.get("ADMIN_PASSWORD", "")
    if not pw:
        return
    meta, name = db.get()["meta"], (os.environ.get("ADMIN_USER") or "admin").strip().lower()
    seen = meta.find_one({"_id": "admin_env"})
    if seen and has_admin() and check_password(pw, seen["password"]):
        return
    h, u = hash_password(pw), _users().find_one({"username": name})
    if u:
        _users().update_one({"username": name}, {"$set": {"role": "admin", "password": h}})
        if not check_password(pw, u["password"]):
            print(f"[auth] '{name}' now has the new ADMIN_PASSWORD")
    else:
        from pymongo.errors import DuplicateKeyError
        try:
            _users().insert_one(dict(username=name, role="admin", password=h, created=time.time()))
        except DuplicateKeyError:
            pass
    meta.update_one({"_id": "admin_env"}, {"$set": {"password": h}}, upsert=True)
    db.saved()


def has_admin() -> bool:
    return _users().find_one({"role": "admin"}) is not None


# ------------------------------------------------------------------ tokens
def _secret() -> bytes:
    m = db.get()["meta"].find_one({"_id": "auth"})
    if not m:                                     # set up by setup_steps; this only guards odd states
        db.get()["meta"].update_one({"_id": "auth"}, {"$setOnInsert": {"secret": secrets.token_hex(32)}}, upsert=True)
        m = db.get()["meta"].find_one({"_id": "auth"})
    return m["secret"].encode()


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_token(username: str, role: str, hours: float = TOKEN_HOURS, now: float | None = None) -> str:
    body = _b64(json.dumps({"u": username, "r": role, "exp": int((now or time.time()) + hours * 3600)}).encode())
    sig = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def read_token(token: str, now: float | None = None) -> dict | None:
    """{username, role} for a valid, unexpired token whose user still exists; else None."""
    try:
        body, sig = token.split(".")
        good = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, good):
            return None
        p = json.loads(_unb64(body))
        if p["exp"] < (now or time.time()):
            return None
        u = _users().find_one({"username": p["u"]}, {"_id": 0, "role": 1, "name": 1, "village": 1})
        if not u:
            return None
        return {"username": p["u"], "role": u["role"], "name": u.get("name") or p["u"], "village": u.get("village") or ""}   # the role as it is now, not when the token was made
    except Exception:
        return None


# ------------------------------------------------------------------ sign in with a limit on wrong passwords
class TooManyAttempts(Exception):
    def __init__(self, wait_s: int, text: str | None = None):
        super().__init__(text or f"Too many wrong passwords. Try again in {max(1, wait_s // 60)} min.")
        self.wait_s = wait_s


def _blocked(username: str, addr: str, now: float) -> int:
    fails = db.get()["login_fails"]
    since = now - WINDOW_S
    by_user = list(fails.find({"username": username, "ts": {"$gte": since}}, {"_id": 0, "ts": 1}))
    by_addr = fails.count_documents({"addr": addr, "ts": {"$gte": since}}) if addr else 0
    if len(by_user) >= MAX_PER_USER:
        return int(min(f["ts"] for f in by_user) + WINDOW_S - now) or 1
    if by_addr >= MAX_PER_ADDR:
        return WINDOW_S // 2
    return 0


def login(username: str, password: str, addr: str = "", now: float | None = None) -> dict | None:
    """Token and user for the right password; None for a wrong one; raises TooManyAttempts when blocked."""
    now = now or time.time()
    username = (username or "").strip().lower()
    wait = _blocked(username, addr, now)
    if wait:
        raise TooManyAttempts(wait)
    u = _users().find_one({"username": username}, {"_id": 0})
    if u and check_password(password or "", u["password"]):
        db.get()["login_fails"].delete_many({"username": username})
        db.saved()
        return session(username, u["role"], u.get("name"), u.get("village"), now)
    if not u:
        check_password(password or "", hash_password("x", rounds=ROUNDS))   # same time for unknown names
    fails = db.get()["login_fails"]
    fails.insert_one({"username": username, "addr": addr, "ts": now})
    fails.delete_many({"ts": {"$lt": now - WINDOW_S}})
    db.saved()
    return None
