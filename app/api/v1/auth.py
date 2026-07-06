import secrets
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from jose import jwt, JWTError
from app.config import settings

router = APIRouter()

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 8
REFRESH_TOKEN_EXPIRE_DAYS = 30

# 演示用硬编码账户；生产中应查 MySQL
DEMO_USERS = {
    "admin": {"password": "admin123", "role": "admin"},
    "consultant": {"password": "consult123", "role": "consultant"},
}


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


def create_token(sub: str, role: str, expire_delta: timedelta, token_type: str = "access") -> str:
    payload = {
        "sub": sub,
        "role": role,
        "type": token_type,
        "exp": datetime.utcnow() + expire_delta,
    }
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)


@router.post("/login", response_model=TokenResponse)
async def login(req: LoginRequest):
    if settings.app_env == "production":
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="生产环境请使用数据库用户",
        )
    user = DEMO_USERS.get(req.username)
    if not user or not secrets.compare_digest(user["password"], req.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误",
        )
    access_token = create_token(
        req.username, user["role"], timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS), token_type="access"
    )
    refresh_token = create_token(
        req.username, user["role"], timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS), token_type="refresh"
    )
    return TokenResponse(access_token=access_token, refresh_token=refresh_token)


class RefreshRequest(BaseModel):
    refresh_token: str


@router.post("/refresh")
async def refresh(req: RefreshRequest):
    try:
        payload = jwt.decode(req.refresh_token, settings.secret_key, algorithms=[ALGORITHM])
    except JWTError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效的刷新令牌")
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="令牌类型错误，需要 refresh token")
    new_token = create_token(
        payload["sub"], payload["role"], timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS), token_type="access"
    )
    return {"access_token": new_token, "token_type": "bearer"}
