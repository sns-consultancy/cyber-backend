# auth.py
import os, json
from typing import Optional
from fastapi import APIRouter, Request, HTTPException, Depends
from starlette.responses import RedirectResponse
from authlib.integrations.starlette_client import OAuth
from itsdangerous import TimestampSigner, BadSignature
from fastapi import Header, HTTPException, status

router = APIRouter()
ISSUER = os.getenv("OIDC_ISSUER")         # e.g. https://dev-XXXX.okta.com/oauth2/default
CLIENT_ID = os.getenv("OIDC_CLIENT_ID")
CLIENT_SECRET = os.getenv("OIDC_CLIENT_SECRET")
REDIRECT_URI = os.getenv("OIDC_REDIRECT_URI", "http://localhost:8000/auth/callback")
SCOPES = os.getenv("OIDC_SCOPES", "openid profile email")
SESSION_SIGN = os.getenv("SESSION_SIGN_KEY", "sign-me")

oauth = OAuth()
oauth.register(
    name="idp",
    server_metadata_url=f"{ISSUER}/.well-known/openid-configuration",
    client_id=CLIENT_ID, client_secret=CLIENT_SECRET,
    client_kwargs={"scope": SCOPES},
)

def _sign(data: str) -> str:
    return TimestampSigner(SESSION_SIGN).sign(data.encode()).decode()

def _unsign(token: str) -> str:
    return TimestampSigner(SESSION_SIGN).unsign(token.encode(), max_age=60*60*8).decode()

@router.get("/auth/login")
async def login(request: Request):
    return await oauth.idp.authorize_redirect(request, REDIRECT_URI)

@router.get("/auth/callback")
async def auth_callback(request: Request):
    token = await oauth.idp.authorize_access_token(request)
    userinfo = token.get("userinfo") or {}
    if not userinfo:
        # some providers put it at /userinfo
        resp = await oauth.idp.userinfo(token=token)
        userinfo = dict(resp)
    request.session["user"] = _sign(json.dumps({"sub": userinfo.get("sub"), "email": userinfo.get("email")}))
    return RedirectResponse(url="/")  # frontend root

@router.get("/auth/logout")
async def logout(request: Request):
    request.session.pop("user", None)
    return RedirectResponse(url="/")

def require_user(request: Request):
    tok = request.session.get("user")
    if not tok: raise HTTPException(401, "login required")
    try:
        payload = json.loads(_unsign(tok))
        return payload
    except BadSignature:
        raise HTTPException(401, "session expired")
# auth.py


API_KEYS = set(k.strip() for k in os.getenv("API_KEYS","devkey").split(","))

async def require_api_key(x_api_key: str = Header(None)):
    if x_api_key not in API_KEYS:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")
