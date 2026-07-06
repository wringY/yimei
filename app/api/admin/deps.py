from fastapi import Depends, HTTPException
from app.api.deps import require_jwt


def _require_admin(user: dict = Depends(require_jwt)) -> dict:
    """仅允许 role=admin 的 JWT 用户访问。"""
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="需要管理员权限")
    return user
