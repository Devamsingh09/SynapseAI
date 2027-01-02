"""Sign in with Google: token checks (google_auth.py), account rules (auth.py)
and the route. Tokens are signed with a test key standing in for Google's."""
import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

import google_auth
from test_otp import auth_db, client, main_module  # noqa: F401  (fixtures)

CLIENT_ID = "test-client.apps.googleusercontent.com"
GOOGLE_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(autouse=True)
def google(monkeypatch):
    monkeypatch.setattr(google_auth, "client_id", lambda: CLIENT_ID)   # not the one in .env
    monkeypatch.setattr(google_auth, "_keys", SimpleNamespace(
        get_signing_key_from_jwt=lambda token: SimpleNamespace(key=GOOGLE_KEY.public_key())))


def token(key=GOOGLE_KEY, algorithm="RS256", **changes):
    now = int(time.time())
    claims = {"iss": "https://accounts.google.com", "aud": CLIENT_ID, "sub": "g-1", "email": "Me@gmail.com",
              "email_verified": True, "iat": now, "exp": now + 3600, **changes}
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm=algorithm)


def sign_in(client, **changes):
    return client.post("/auth/google", json={"credential": token(**changes)})


def test_first_use_creates_an_account_and_signs_in(client):
    r = sign_in(client)
    assert r.status_code == 200 and r.json()["email"] == "me@gmail.com"
    assert client.get("/auth/me").json() == r.json()
    assert client.sent == []                       # no verification email needed
    assert sign_in(client).json()["id"] == r.json()["id"]
    # same Google account, renamed address: still the same user
    assert sign_in(client, email="new-name@gmail.com").json()["id"] == r.json()["id"]


@pytest.mark.parametrize("changes", [
    {"key": OTHER_KEY},
    {"aud": "another-site.apps.googleusercontent.com"},
    {"iss": "https://evil.example.com"},
    {"exp": int(time.time()) - 3600},
    {"email_verified": False},
    {"email_verified": None},
    {"email": None},
    {"sub": None},
    {"key": "x" * 40, "algorithm": "HS256"},
    {"key": None, "algorithm": "none"},
])
def test_bad_tokens_are_refused(client, changes):
    assert sign_in(client, **changes).status_code == 401
    assert client.get("/auth/me").status_code == 401


def test_garbage_is_refused(client, monkeypatch):
    monkeypatch.setattr(google_auth, "_keys", jwt.PyJWKClient("https://localhost:1/none"))
    assert client.post("/auth/google", json={"credential": "not a token"}).status_code == 401
    assert client.post("/auth/google", json={"credential": "x" * 9000}).status_code == 422


def test_google_unreachable(client, monkeypatch):
    def fail(_):
        raise jwt.PyJWKClientConnectionError("down")
    monkeypatch.setattr(google_auth, "_keys", SimpleNamespace(get_signing_key_from_jwt=fail))
    assert sign_in(client).status_code == 503


def test_verified_account_is_linked_and_keeps_its_password_and_chats(client, auth_db):
    user = auth_db.create_user("me@gmail.com", "password123")
    auth_db.mark_verified(user.id)
    auth_db.claim_thread("t-1", user.id)
    assert sign_in(client).json()["id"] == user.id
    assert auth_db.list_user_thread_ids(user.id) == {"t-1"}
    assert client.post("/auth/login", json={"email": "me@gmail.com", "password": "password123"}).status_code == 200


def test_password_of_an_unverified_signup_stops_working(client, auth_db):
    user = auth_db.create_user("me@gmail.com", "attacker-password")      # someone else signed up first
    assert sign_in(client).json()["id"] == user.id
    client.cookies.clear()
    r = client.post("/auth/login", json={"email": "me@gmail.com", "password": "attacker-password"})
    assert r.status_code == 401


def test_other_mail_providers_are_not_linked_to_an_existing_account(client, auth_db):
    user = auth_db.create_user("me@outlook.com", "password123")
    auth_db.mark_verified(user.id)
    assert sign_in(client, email="me@outlook.com").status_code == 409
    assert client.get("/auth/me").status_code == 401
    assert sign_in(client, sub="g-2", email="fresh@outlook.com").status_code == 200          # no account yet
    boss = auth_db.create_user("boss@company.com", "password123")
    auth_db.mark_verified(boss.id)
    assert sign_in(client, sub="g-3", email="boss@company.com", hd="company.com").json()["id"] == boss.id


def test_second_google_account_cannot_take_a_linked_email(client):
    assert sign_in(client).status_code == 200
    assert sign_in(client, sub="g-other").status_code == 409


def test_google_account_has_no_password_until_reset(client, auth_db):
    uid = sign_in(client).json()["id"]
    for guess in ("!", "", "password123"):
        assert client.post("/auth/login", json={"email": "me@gmail.com", "password": guess}).status_code == 401
    reset = client.post("/auth/reset-password",
                        json={"token": auth_db.create_reset_token(uid), "new_password": "password123"})
    assert reset.status_code == 200
    assert client.post("/auth/login", json={"email": "me@gmail.com", "password": "password123"}).status_code == 200


def test_off_without_a_client_id(client, monkeypatch):
    assert client.get("/auth/config").json() == {"google_client_id": CLIENT_ID}
    monkeypatch.setattr(google_auth, "client_id", lambda: "")
    assert client.get("/auth/config").json() == {"google_client_id": None}
    assert sign_in(client).status_code == 404


def test_old_database_gains_the_column(tmp_path, monkeypatch):
    import importlib, sqlite3, sys
    db = sqlite3.connect(tmp_path / "auth.db")
    db.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, "
               "password_hash TEXT NOT NULL, is_verified INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)")
    db.execute("INSERT INTO users (email, password_hash, is_verified, created_at) VALUES ('me@gmail.com','x',1,'')")
    db.commit(); db.close()
    original = sys.modules.pop("auth", None)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    try:
        auth = importlib.import_module("auth")
        assert auth.user_for_google("g-1", "me@gmail.com", True).id == 1
        auth._conn.close()
    finally:
        if original is not None: sys.modules["auth"] = original
        else: sys.modules.pop("auth", None)


# ── same-tab flow: Google posts a form, the answer is always a redirect ──────

def come_back(client, credential, form="csrf-1", cookie="csrf-1"):
    headers = {"cookie": f"g_csrf_token={cookie}"} if cookie else {}
    r = client.post("/auth/google/callback", data={"credential": credential, "g_csrf_token": form},
                    headers=headers, follow_redirects=False)
    assert r.status_code == 303
    return r.headers["location"]


def test_same_tab_sign_in_opens_the_app(client):
    assert come_back(client, token()) == "/"
    assert client.get("/auth/me").json()["email"] == "me@gmail.com"


@pytest.mark.parametrize("csrf", [{"cookie": None}, {"cookie": "other"}, {"form": ""}, {"form": "", "cookie": None},
                                  {"form": "\u00e9"}])
def test_same_tab_sign_in_started_elsewhere_is_refused(client, csrf):
    assert come_back(client, token(), **csrf) == "/login?google_error=401"
    assert client.get("/auth/me").status_code == 401


def test_same_tab_errors_return_to_the_login_page(client, auth_db):
    assert come_back(client, token(key=OTHER_KEY)) == "/login?google_error=401"
    assert come_back(client, "") == "/login?google_error=401"
    user = auth_db.create_user("me@outlook.com", "password123")
    auth_db.mark_verified(user.id)
    assert come_back(client, token(email="me@outlook.com")) == "/login?google_error=409"
    assert client.get("/auth/me").status_code == 401


def test_opening_the_callback_address_goes_to_login(client):
    r = client.get("/auth/google/callback", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/login"
