from fastapi import HTTPException, status, Depends, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from passlib.context import CryptContext
from datetime import datetime, timedelta, timezone
from typing import Optional
import os

from database import db

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = os.getenv("ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

security = HTTPBearer(auto_error=False)

# Valid API keys for model servers (devices/models calling our API)
VALID_MODEL_API_KEYS = {
    os.getenv("MODEL_API_KEY_DEV", "dev-model-key-123"),
    os.getenv("MODEL_API_KEY_PROD", "prod-model-key-456")
}

def hash_password(password: str) -> str:
    return pwd_context.hash(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def create_access_token(user_id: int, tenant_id: int, role: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": str(user_id),
        "tenant_id": tenant_id,
        "role": role,
        "type": "access",
        "exp": expire
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def verify_access_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("type") != "access":
            raise JWTError
        return payload
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token"
        )

async def get_current_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)):
    """Get current authenticated user from JWT"""
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated"
        )
    
    token = credentials.credentials
    payload = verify_access_token(token)
    
    user_id = int(payload.get("sub"))
    tenant_id = payload.get("tenant_id")
    
    # Verify user still exists
    async with db.acquire() as conn:
        user = await conn.fetchrow("""
            SELECT id, user_id, role, status
            FROM users
            WHERE id = $1 AND status = 'active'
        """, user_id)
        
        if not user:
            raise HTTPException(401, "User not found or inactive")
    
    return {
        "user_id": user_id,
        "user_uuid": user["user_id"],
        "tenant_id": tenant_id,
        "role": user["role"]
    }

async def verify_model_api_key(x_api_key: str = Header(...)):
    """Verify API key for model servers (prediction logging)"""
    if x_api_key not in VALID_MODEL_API_KEYS:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

async def get_tenant_from_model_key(x_api_key: str = Header(...)):
    """Extract tenant from API key (simplified - in production, map key to tenant)"""
    # Map API key to tenant (simplified for demo)
    key_to_tenant = {
        os.getenv("MODEL_API_KEY_DEV", "dev-model-key-123"): 1,  # Default tenant ID
        os.getenv("MODEL_API_KEY_PROD", "prod-model-key-456"): 1
    }
    
    if x_api_key not in key_to_tenant:
        raise HTTPException(401, "Invalid API key")
    
    return key_to_tenant[x_api_key]