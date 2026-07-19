from fastapi import Depends, HTTPException, status
from app.auth.jwt_auth import get_current_user
from app.db import models

def require_role(*allowed_roles: str):
    """
    FastAPI dependency factory that restricts route access to specific roles.
    Raises 403 Forbidden if the user's role is not within allowed_roles.
    """
    def dependency(current_user: models.User = Depends(get_current_user)) -> models.User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user.role}' does not have permission to access this resource."
            )
        return current_user
    return dependency
