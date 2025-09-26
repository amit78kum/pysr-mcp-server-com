#!/usr/bin/env python3
"""
FastAPI Backend Server
Complete backend API with database, authentication, and MCP integration
"""

import asyncio
import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np

# FastAPI and dependencies
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, ConfigDict
import requests

# Database
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, Text, Boolean, ForeignKey, JSON
#from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from sqlalchemy.sql import func

# Authentication
import jwt
from passlib.context import CryptContext

# Environment
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

import logging
import traceback

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =============================================================================
# DATABASE CONFIGURATION
# =============================================================================

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:amit7488@localhost:5432/pysrmcp")
SECRET_KEY = os.getenv("SECRET_KEY", "your-secret-key")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

# Database setup
if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# =============================================================================
# DATABASE MODELS
# =============================================================================

class User(Base):
    __tablename__ = "users"
    
    user_id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_login = Column(DateTime)
    role = Column(String(20), default="user")
    is_active = Column(Boolean, default=True)
    
    jobs = relationship("Job", back_populates="user")
    files = relationship("File", back_populates="user")

class Job(Base):
    __tablename__ = "jobs"
    
    job_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id"), nullable=False, index=True)
    job_name = Column(String(200), nullable=False)
    description = Column(Text)
    pysr_config = Column(JSON)
    status = Column(String(20), default="PENDING", index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    completed_at = Column(DateTime)
    location = Column(String(500))
    progress_percent = Column(Float, default=0.0)
    
    user = relationship("User", back_populates="jobs")
    job_runs = relationship("JobRun", back_populates="job")
    files = relationship("File", back_populates="job")

class JobRun(Base):
    __tablename__ = "job_runs"
    
    run_id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(Integer, ForeignKey("jobs.job_id"), nullable=False, index=True)
    iteration_number = Column(Integer, default=1)
    status = Column(String(30), default="INIT", index=True)
    started_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)
    error_message = Column(Text)
    mcp_tool_used = Column(String(50))
    run_metadata = Column(JSON)
    
    # PySR Results
    best_equation = Column(Text)
    loss_value = Column(Float)
    complexity_score = Column(Integer)
    score_value = Column(Float)
    pareto_front = Column(JSON)
    
    job = relationship("Job", back_populates="job_runs")

class File(Base):
    __tablename__ = "files"
    
    file_id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.user_id"), nullable=False, index=True)
    job_id = Column(Integer, ForeignKey("jobs.job_id"), nullable=True, index=True)
    filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_type = Column(String(20), nullable=False, index=True)
    file_size = Column(Integer)
    content_type = Column(String(100))
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    is_deleted = Column(Boolean, default=False)
    
    user = relationship("User", back_populates="files")
    job = relationship("Job", back_populates="files")

# Create tables
Base.metadata.create_all(bind=engine)

# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class UserCreate(BaseModel):
    username: str
    email: str
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)  
    user_id: int
    username: str
    email: str
    created_at: datetime
    role: str
    is_active: bool
    
    # class Config:
    #     orm_mode = True

class JobCreate(BaseModel):
    job_name: str
    description: Optional[str] = None
    pysr_config: Dict[str, Any]

class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)  
    job_id: int
    job_name: str
    description: Optional[str]
    status: str
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime]
    progress_percent: float
    
    # class Config:
    #     orm_mode = True

class JobRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)  
    run_id: int
    job_id: int
    status: str
    best_equation: Optional[str]
    loss_value: Optional[float]
    complexity_score: Optional[int]
    score_value: Optional[float]
    started_at: datetime
    completed_at: Optional[datetime]
    mcp_tool_used: Optional[str]
    
    # class Config:
    #     orm_mode = True

# =============================================================================
# AUTHENTICATION
# =============================================================================

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security), db: Session = Depends(get_db)):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise HTTPException(status_code=401, detail="Invalid token")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    
    user = db.query(User).filter(User.username == username).first()
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")
    return user

# =============================================================================
# MCP CLIENT
# =============================================================================

class MCPClient:
    def __init__(self):
        self.mcp_url = os.getenv("MCP_SERVER_URL", "http://localhost:8001")
    
    async def list_tools(self) -> Dict[str, Any]:
        try:
            response = requests.get(f"{self.mcp_url}/tools", timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"MCP server unavailable: {str(e)}")
    
    async def execute_tool(self, tool_name: str, X: np.ndarray, y: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        try:
            payload = {
                "tool_name": tool_name,
                "X": X.tolist(),
                "y": y.tolist(),
                "config": config
            }
            
            response = requests.post(f"{self.mcp_url}/execute", json=payload, timeout=300)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Tool execution failed: {str(e)}")

mcp_client = MCPClient()

# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(
    title="PySR Platform API",
    description="Symbolic regression platform with 5 PySR tools",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Upload directory
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads"))
UPLOAD_DIR.mkdir(exist_ok=True)

# =============================================================================
# AUTH ENDPOINTS
# =============================================================================

# @app.post("/auth/register", response_model=UserResponse)
# async def register_user(user_data: UserCreate, db: Session = Depends(get_db)):
#     # Check if user exists
#     existing_user = db.query(User).filter(
#         (User.username == user_data.username) | (User.email == user_data.email)
#     ).first()
    
#     if existing_user:
#         raise HTTPException(status_code=400, detail="Username or email already registered")
    
#     # Create user
#     hashed_password = get_password_hash(user_data.password)
#     db_user = User(
#         username=user_data.username,
#         email=user_data.email,
#         password_hash=hashed_password
#     )
    
#     db.add(db_user)
#     db.commit()
#     db.refresh(db_user)
#     return db_user
@app.post("/auth/register", response_model=UserResponse)
async def register_user(user_data: UserCreate, db: Session = Depends(get_db)):
    try:
        logger.info(f"Registration attempt for username: {user_data.username}")
        
        # Check if user exists
        existing_user = db.query(User).filter(
            (User.username == user_data.username) | (User.email == user_data.email)
        ).first()
        
        if existing_user:
            logger.warning(f"User already exists: {user_data.username}")
            raise HTTPException(status_code=400, detail="Username or email already registered")
        
        # Create user
        logger.info("Creating new user...")
        hashed_password = get_password_hash(user_data.password)
        db_user = User(
            username=user_data.username,
            email=user_data.email,
            password_hash=hashed_password
        )
        
        logger.info("Adding user to database...")
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        
        logger.info(f"User created successfully: {db_user.username}")
        return db_user
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Registration failed: {str(e)}")
        logger.error(traceback.format_exc())
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Registration failed: {str(e)}")

@app.post("/auth/login")
async def login_user(user_data: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == user_data.username).first()
    
    if not user or not verify_password(user_data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    if not user.is_active:
        raise HTTPException(status_code=401, detail="Account disabled")
    
    # Update last login
    user.last_login = datetime.utcnow()
    db.commit()
    
    access_token = create_access_token(data={"sub": user.username})
    
    return {
        "access_token": access_token,
        "token_type": "bearer",
       "user": UserResponse.model_validate(user)
    }

# =============================================================================
# USER ENDPOINTS
# =============================================================================

@app.get("/users/stats")
async def get_user_stats(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    user_jobs = db.query(Job).filter(Job.user_id == current_user.user_id)
    
    total_jobs = user_jobs.count()
    completed_jobs = user_jobs.filter(Job.status == "COMPLETED").count()
    active_jobs = user_jobs.filter(Job.status.in_(["PENDING", "RUNNING"])).count()
    failed_jobs = user_jobs.filter(Job.status == "FAILED").count()
    
    success_rate = (completed_jobs / total_jobs * 100) if total_jobs > 0 else 0
    
    return {
        "total_jobs": total_jobs,
        "completed_jobs": completed_jobs,
        "active_jobs": active_jobs,
        "failed_jobs": failed_jobs,
        "success_rate": round(success_rate, 2),
        "total_runtime_hours": 24.5  # Mock value
    }

# =============================================================================
# JOB ENDPOINTS
# =============================================================================

@app.get("/jobs/list/{user_id}", response_model=List[JobResponse])
async def list_jobs_by_user(
    user_id: int, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    if current_user.user_id != user_id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Access denied")
    
    jobs = db.query(Job).filter(Job.user_id == user_id).order_by(Job.created_at.desc()).all()
    return jobs

@app.get("/jobs/{job_id}/status")
async def get_job_status(
    job_id: int, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    job = db.query(Job).filter(Job.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.user_id != current_user.user_id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Access denied")
    
    latest_run = db.query(JobRun).filter(JobRun.job_id == job_id).order_by(JobRun.started_at.desc()).first()
    
    return {
        "job_id": job.job_id,
        "status": job.status,
        "progress_percent": job.progress_percent,
        "updated_at": job.updated_at,
       "latest_run": JobRunResponse.model_validate(latest_run) if latest_run else None
    }

@app.post("/jobs/submit", response_model=JobResponse)
async def submit_job(
    background_tasks: BackgroundTasks,
    job_data: JobCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Create job
    db_job = Job(
        user_id=current_user.user_id,
        job_name=job_data.job_name,
        description=job_data.description,
        pysr_config=job_data.pysr_config,
        location=str(UPLOAD_DIR / f"job_{uuid.uuid4()}")
    )
    
    db.add(db_job)
    db.commit()
    db.refresh(db_job)
    
    # Create initial job run
    job_run = JobRun(job_id=db_job.job_id, status="INIT")
    db.add(job_run)
    db.commit()
    db.refresh(job_run)
    
    # Schedule background processing
    background_tasks.add_task(process_job_background, db_job.job_id, job_run.run_id)
    
    return db_job

@app.get("/jobs/{job_id}/runs/{run_id}", response_model=JobRunResponse)
async def get_job_run(
    job_id: int, 
    run_id: int, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    job = db.query(Job).filter(Job.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.user_id != current_user.user_id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Access denied")
    
    run = db.query(JobRun).filter(JobRun.job_id == job_id, JobRun.run_id == run_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Job run not found")
    
    return run

# =============================================================================
# FILE ENDPOINTS
# =============================================================================

@app.post("/files/upload")
async def upload_file(
    file: UploadFile = File,
    job_id: Optional[int] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Validate file
    if not file.filename.endswith(('.csv', '.xlsx', '.json')):
        raise HTTPException(status_code=400, detail="Only CSV, Excel, and JSON files allowed")
    
    # Create unique filename
    file_extension = Path(file.filename).suffix
    unique_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = UPLOAD_DIR / unique_filename
    
    # Save file
    try:
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}")
    
    # Create file record
    db_file = File(
        user_id=current_user.user_id,
        job_id=job_id,
        filename=file.filename,
        file_path=str(file_path),
        file_type="INPUT",
        file_size=len(content),
        content_type=file.content_type or "application/octet-stream"
    )
    
    db.add(db_file)
    db.commit()
    db.refresh(db_file)
    
    return {
        "file_id": db_file.file_id,
        "filename": db_file.filename,
        "file_size": db_file.file_size,
        "message": "File uploaded successfully"
    }

# =============================================================================
# MCP ENDPOINTS
# =============================================================================

@app.get("/mcp/tools")
async def list_mcp_tools():
    return await mcp_client.list_tools()

@app.post("/symbolic_regression")
async def run_symbolic_regression(
    tool_name: str,
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Get job and validate access
    job = db.query(Job).filter(Job.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.user_id != current_user.user_id and current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Access denied")
    
    # Get input file
    input_files = db.query(File).filter(File.job_id == job_id, File.file_type == "INPUT").all()
    if not input_files:
        raise HTTPException(status_code=400, detail="No input file found")
    
    # Load data
    try:
        input_file = input_files[0]
        if input_file.filename.endswith('.csv'):
            df = pd.read_csv(input_file.file_path)
        else:
            raise HTTPException(status_code=400, detail="Only CSV files supported")
        
        # Extract target and features
        config = job.pysr_config
        target_col = config.get('target_column')
        feature_cols = config.get('feature_columns')
        
        if not target_col or target_col not in df.columns:
            raise HTTPException(status_code=400, detail="Invalid target column")
        
        y = df[target_col].values
        if feature_cols:
            X = df[feature_cols].values
        else:
            X = df.drop(columns=[target_col]).values
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data loading failed: {str(e)}")
    
    # Execute via MCP
    try:
        result = await mcp_client.execute_tool(tool_name, X, y, config)
        
        # Update job status
        job.status = "COMPLETED" if result.get("success") else "FAILED"
        job.progress_percent = 100.0
        job.completed_at = datetime.utcnow()
        job.updated_at = datetime.utcnow()
        
        # Update job run
        latest_run = db.query(JobRun).filter(JobRun.job_id == job_id).order_by(JobRun.started_at.desc()).first()
        if latest_run:
            latest_run.status = "COMPLETE" if result.get("success") else "ERROR"
            latest_run.best_equation = result.get("best_equation")
            latest_run.loss_value = result.get("best_loss")
            latest_run.complexity_score = result.get("best_complexity")
            latest_run.score_value = result.get("best_score")
            latest_run.pareto_front = result.get("equations", [])
            latest_run.mcp_tool_used = tool_name
            latest_run.completed_at = datetime.utcnow()
        
        db.commit()
        return result
        
    except Exception as e:
        job.status = "FAILED"
        job.updated_at = datetime.utcnow()
        db.commit()
        raise

# =============================================================================
# BACKGROUND PROCESSING
# =============================================================================

async def process_job_background(job_id: int, run_id: int):
    """Background task to process jobs"""
    db = SessionLocal()
    
    try:
        job = db.query(Job).filter(Job.job_id == job_id).first()
        job_run = db.query(JobRun).filter(JobRun.run_id == run_id).first()
        
        if not job or not job_run:
            return
        
        # Update status
        job.status = "RUNNING"
        job_run.status = "PREPROCESSING"
        db.commit()
        
        # Get data file
        input_files = db.query(File).filter(File.job_id == job_id, File.file_type == "INPUT").all()
        if not input_files:
            raise Exception("No input file found")
        
        # Load data
        input_file = input_files[0]
        df = pd.read_csv(input_file.file_path)
        
        config = job.pysr_config
        target_col = config.get('target_column')
        feature_cols = config.get('feature_columns')
        
        y = df[target_col].values
        if feature_cols:
            X = df[feature_cols].values
        else:
            X = df.drop(columns=[target_col]).values
        
        # Determine tool to use
        tool_name = config.get('tool_name', 'pysr_regressor')
        
        # Execute
        job_run.status = "TRAINING"
        job.progress_percent = 50.0
        db.commit()
        
        result = await mcp_client.execute_tool(tool_name, X, y, config.get('tool_config', {}))
        
        # Save results
        job.status = "COMPLETED" if result.get("success") else "FAILED"
        job.progress_percent = 100.0
        job.completed_at = datetime.utcnow()
        
        job_run.status = "COMPLETE" if result.get("success") else "ERROR"
        job_run.best_equation = result.get("best_equation")
        job_run.loss_value = result.get("best_loss")
        job_run.complexity_score = result.get("best_complexity")
        job_run.score_value = result.get("best_score")
        job_run.pareto_front = result.get("equations", [])
        job_run.mcp_tool_used = tool_name
        job_run.completed_at = datetime.utcnow()
        
        db.commit()
        
    except Exception as e:
        job = db.query(Job).filter(Job.job_id == job_id).first()
        job_run = db.query(JobRun).filter(JobRun.run_id == run_id).first()
        
        if job:
            job.status = "FAILED"
            job.updated_at = datetime.utcnow()
        
        if job_run:
            job_run.status = "ERROR"
            job_run.error_message = str(e)
            job_run.completed_at = datetime.utcnow()
        
        db.commit()
    
    finally:
        db.close()

# =============================================================================
# HEALTH CHECK
# =============================================================================

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0"
    }

@app.get("/")
async def root():
    return {
        "message": "PySR Platform API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

if __name__ == "__main__":
    # import uvicorn
    # uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
    # if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting PySR Platform API Server...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("🔍 Health Check: http://localhost:8000/health")
    print("🧪 Demo Login: username='demo', password='demo'")
    uvicorn.run("app_server:app", host="0.0.0.0", port=8000, reload=True)  # Fixed: Use import string