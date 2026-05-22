from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from database import db, init_database
from auth import hash_password, create_access_token, get_current_user
from models import UserCreate, UserLogin
import predictions
import feedback
import analytics
import retraining

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await db.connect()
    await init_database()
    
    # Create default admin user if not exists
    await create_default_admin()
    
    logger.info("Prediction Feedback API started")
    yield
    # Shutdown
    await db.close()
    logger.info("Shutting down")

app = FastAPI(
    title="Model Prediction & Feedback API",
    description="Human-in-the-loop ML feedback collection and automated retraining",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(predictions.router)
app.include_router(feedback.router)
app.include_router(analytics.router)
app.include_router(retraining.router)

async def create_default_admin():
    """Create default admin user and tenant if database is empty"""
    async with db.acquire() as conn:
        tenant_count = await conn.fetchval("SELECT COUNT(*) FROM tenants")
        
        if tenant_count == 0:
            # Create default tenant
            tenant = await conn.fetchrow("""
                INSERT INTO tenants (name, organization_type, tier)
                VALUES ($1, $2, $3)
                RETURNING id, tenant_id
            """, "AI Research Lab", "research", "enterprise")
            
            tenant_id = tenant["id"]
            
            # Create admin user
            admin_password = hash_password("admin123")
            await conn.execute("""
                INSERT INTO users (tenant_id, email, password_hash, full_name, role)
                VALUES ($1, $2, $3, $4, $5)
            """, tenant_id, "admin@example.com", admin_password, "System Admin", "admin")
            
            # Register a sample model
            await conn.execute("""
                INSERT INTO model_registry (model_id, model_version, tenant_id, model_name, model_type, is_production)
                VALUES ($1, $2, $3, $4, $5, $6)
            """, "vision-classifier", "1.0.0", tenant_id, "Object Detection Model", "classification", True)
            
            logger.info("Created default admin user: admin@example.com / admin123")
            logger.info("Created default model: vision-classifier v1.0.0")

# === Auth Endpoints ===

@app.post("/auth/register")
async def register_user(user: UserCreate):
    """Register a new user"""
    async with db.acquire() as conn:
        # Check if tenant exists (simplified - in production, get from context)
        tenant = await conn.fetchrow("SELECT id FROM tenants LIMIT 1")
        if not tenant:
            raise HTTPException(400, "No tenant configured. Contact administrator.")
        
        tenant_id = tenant["id"]
        
        existing = await conn.fetchval(
            "SELECT 1 FROM users WHERE email = $1 AND tenant_id = $2",
            user.email, tenant_id
        )
        if existing:
            raise HTTPException(409, "User already exists")
        
        password_hash = hash_password(user.password)
        new_user = await conn.fetchrow("""
            INSERT INTO users (tenant_id, email, password_hash, full_name, role)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING user_id, email, full_name
        """, tenant_id, user.email, password_hash, user.full_name, user.role)
    
    return {"message": "User created", "user": dict(new_user)}

@app.post("/auth/login")
async def login(user_login: UserLogin):
    """Login and get access token"""
    async with db.acquire() as conn:
        db_user = await conn.fetchrow("""
            SELECT u.id, u.user_id, u.email, u.password_hash, u.role, u.tenant_id
            FROM users u
            WHERE u.email = $1
        """, user_login.email)
        
        if not db_user or not verify_password(user_login.password, db_user["password_hash"]):
            raise HTTPException(401, "Invalid credentials")
    
    access_token = create_access_token(db_user["id"], db_user["tenant_id"], db_user["role"])
    
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": {
            "user_id": db_user["user_id"],
            "email": db_user["email"],
            "role": db_user["role"]
        }
    }

# Re-import verify_password for login
from auth import verify_password

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "prediction-feedback-api"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)