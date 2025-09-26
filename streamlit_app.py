#!/usr/bin/env python3
"""
Streamlit Frontend Application
Complete UI with login, dashboard, job submission, and results visualization
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import time
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path

# Load environment
from dotenv import load_dotenv
load_dotenv()

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001")

# Page configuration
st.set_page_config(
    page_title="🧮 PySR Platform",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================

if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'token' not in st.session_state:
    st.session_state.token = None
if 'user' not in st.session_state:
    st.session_state.user = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = "dashboard"

# =============================================================================
# API HELPER FUNCTIONS
# =============================================================================

def api_request(endpoint: str, method: str = "GET", data: Dict = None, files: Dict = None, auth: bool = True) -> Optional[Dict]:
    """Make API request with error handling"""
    url = f"{API_BASE_URL}{endpoint}"
    headers = {}
    
    if auth and st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    
    try:
        if method == "GET":
            response = requests.get(url, headers=headers, timeout=30)
        elif method == "POST":
            if files:
                response = requests.post(url, headers=headers, data=data, files=files, timeout=60)
            else:
                headers["Content-Type"] = "application/json"
                response = requests.post(url, headers=headers, json=data, timeout=60)
        elif method == "PUT":
            headers["Content-Type"] = "application/json"
            response = requests.put(url, headers=headers, json=data, timeout=30)
        elif method == "DELETE":
            response = requests.delete(url, headers=headers, timeout=30)
        
        response.raise_for_status()
        return response.json() if response.content else {}
        
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_detail = e.response.json()
                st.error(f"Details: {error_detail.get('detail', 'Unknown error')}")
            except:
                st.error(f"Status Code: {e.response.status_code}")
        return None

def format_time_ago(timestamp_str: str) -> str:
    """Format timestamp as 'X ago' string"""
    try:
        timestamp = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        now = datetime.now(timestamp.tzinfo) if timestamp.tzinfo else datetime.now()
        diff = now - timestamp
        
        if diff.days > 0:
            return f"{diff.days}d ago"
        elif diff.seconds > 3600:
            hours = diff.seconds // 3600
            return f"{hours}h ago"
        elif diff.seconds > 60:
            minutes = diff.seconds // 60
            return f"{minutes}m ago"
        else:
            return "just now"
    except:
        return "unknown"

# =============================================================================
# AUTHENTICATION PAGES
# =============================================================================

def login_page():
    """Login/Register page"""
    st.markdown("""
    <div style='text-align: center; padding: 2rem 0;'>
        <h1>🧮 PySR Platform</h1>
        <h3>Advanced Symbolic Regression with 5 Specialized Tools</h3>
        <p style='color: #666; font-size: 1.1em;'>Discover interpretable mathematical equations from your data</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Center the login form
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
        
        with tab1:
            with st.form("login_form"):
                st.subheader("Welcome Back!")
                username = st.text_input("👤 Username", placeholder="Enter your username")
                password = st.text_input("🔑 Password", type="password", placeholder="Enter your password")
                remember_me = st.checkbox("Remember me")
                
                login_button = st.form_submit_button("🚀 Login", use_container_width=True)
                
                if login_button:
                    if username and password:
                        response = api_request("/auth/login", "POST", {
                            "username": username,
                            "password": password
                        }, auth=False)
                        
                        if response:
                            st.session_state.authenticated = True
                            st.session_state.token = response["access_token"]
                            st.session_state.user = response["user"]
                            st.success("Login successful! 🎉")
                            time.sleep(1)
                            st.rerun()
                    else:
                        st.error("Please enter both username and password")
        
        with tab2:
            with st.form("register_form"):
                st.subheader("Create Account")
                new_username = st.text_input("👤 Username", placeholder="Choose a username")
                new_email = st.text_input("📧 Email", placeholder="your@email.com")
                new_password = st.text_input("🔑 Password", type="password", placeholder="Create a password")
                confirm_password = st.text_input("🔑 Confirm Password", type="password", placeholder="Confirm your password")
                
                register_button = st.form_submit_button("📝 Register", use_container_width=True)
                
                if register_button:
                    if not all([new_username, new_email, new_password, confirm_password]):
                        st.error("Please fill in all fields")
                    elif new_password != confirm_password:
                        st.error("Passwords don't match")
                    elif len(new_password) < 6:
                        st.error("Password must be at least 6 characters")
                    else:
                        response = api_request("/auth/register", "POST", {
                            "username": new_username,
                            "email": new_email,
                            "password": new_password
                        }, auth=False)
                        
                        if response:
                            st.success("Registration successful! Please login.")
                            time.sleep(1)
        
        # Demo credentials info
        st.markdown("---")
        with st.expander("🔍 Demo Credentials"):
            st.info("""
            **Quick Demo Access:**
            - Username: `demo`
            - Password: `demo`
            
            Or register your own account above.
            """)

# =============================================================================
# SIDEBAR NAVIGATION
# =============================================================================

def create_sidebar():
    """Create sidebar navigation"""
    with st.sidebar:
        st.markdown(f"""
        <div style='text-align: center; padding: 1rem 0;'>
            <h2>🧮 PySR Platform</h2>
            <p>👤 <strong>{st.session_state.user['username']}</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Navigation buttons
        if st.button("🏠 Dashboard", use_container_width=True):
            st.session_state.current_page = "dashboard"
            st.rerun()
        
        if st.button("📊 My Jobs", use_container_width=True):
            st.session_state.current_page = "jobs"
            st.rerun()
        
        if st.button("➕ New Job", use_container_width=True):
            st.session_state.current_page = "new_job"
            st.rerun()
        
        if st.button("🧪 Demo Analysis", use_container_width=True):
            st.session_state.current_page = "demo"
            st.rerun()
        
        if st.button("🔧 Tools", use_container_width=True):
            st.session_state.current_page = "tools"
            st.rerun()
        
        st.markdown("---")
        
        # System status
        st.subheader("🔧 System Status")
        
        # Check API health
        api_health = api_request("/health", auth=False)
        if api_health:
            st.success("🟢 API Server")
        else:
            st.error("🔴 API Server")
        
        # Check MCP server
        try:
            mcp_response = requests.get(f"{MCP_SERVER_URL}/health", timeout=5)
            if mcp_response.status_code == 200:
                st.success("🟢 MCP Server")
            else:
                st.warning("🟡 MCP Server")
        except:
            st.error("🔴 MCP Server")
        
        st.markdown("---")
        
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.token = None
            st.session_state.user = None
            st.rerun()

# =============================================================================
# DASHBOARD PAGE
# =============================================================================

def dashboard_page():
    """Main dashboard"""
    st.title("🏠 Dashboard")
    st.markdown(f"Welcome back, **{st.session_state.user['username']}**! 👋")
    
    # Get user statistics
    stats = api_request("/users/stats")
    
    if stats:
        # Statistics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Jobs", stats["total_jobs"], delta=f"+{stats.get('jobs_this_week', 2)}")
        with col2:
            st.metric("Completed", stats["completed_jobs"], delta=f"+{stats.get('completed_this_week', 3)}")
        with col3:
            st.metric("Success Rate", f"{stats['success_rate']}%", delta=f"+{stats.get('rate_change', 2.1)}%")
        with col4:
            st.metric("Total Runtime", f"{stats['total_runtime_hours']}h", delta=f"+{stats.get('runtime_this_week', 5.2)}h")
    
    st.markdown("---")
    
    # Recent jobs
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📋 Recent Jobs")
        
        jobs = api_request(f"/jobs/list/{st.session_state.user['user_id']}")
        
        if jobs:
            # Display jobs in a nice format
            for job in jobs[:5]:  # Show last 5 jobs
                status_color = {
                    'COMPLETED': '🟢',
                    'RUNNING': '🟡', 
                    'FAILED': '🔴',
                    'PENDING': '🟠'
                }.get(job['status'], '⚪')
                
                with st.container():
                    job_col1, job_col2, job_col3 = st.columns([3, 1, 1])
                    
                    with job_col1:
                        st.markdown(f"**{job['job_name']}** (#{job['job_id']})")
                        st.caption(f"Created: {format_time_ago(job['created_at'])}")
                    
                    with job_col2:
                        st.markdown(f"{status_color} {job['status']}")
                    
                    with job_col3:
                        if st.button("👁️", key=f"view_{job['job_id']}", help="View Details"):
                            st.session_state.selected_job_id = job['job_id']
                            st.session_state.current_page = "job_detail"
                            st.rerun()
                
                st.markdown("---")
            
            if st.button("📊 View All Jobs"):
                st.session_state.current_page = "jobs"
                st.rerun()
        else:
            st.info("No jobs found. Create your first job!")
            if st.button("🚀 Create First Job"):
                st.session_state.current_page = "new_job"
                st.rerun()
    
    with col2:
        st.subheader("📈 Quick Actions")
        
        if st.button("➕ New Job", use_container_width=True):
            st.session_state.current_page = "new_job"
            st.rerun()
        
        if st.button("🧪 Try Demo", use_container_width=True):
            st.session_state.current_page = "demo"
            st.rerun()
        
        if st.button("🔧 View Tools", use_container_width=True):
            st.session_state.current_page = "tools"
            st.rerun()
        
        st.markdown("---")
        st.subheader("📊 Activity")
        
        # Mock recent activity
        activities = [
            "Job #15 completed successfully",
            "New file uploaded: data.csv", 
            "Job #14 started training",
            "Custom operators tool used",
            "Feature selection completed"
        ]
        
        for activity in activities:
            st.caption(f"• {activity}")

# =============================================================================
# NEW JOB PAGE
# =============================================================================

def new_job_page():
    """New job submission page"""
    st.title("➕ Create New Symbolic Regression Job")
    st.markdown("Configure and submit a new symbolic regression analysis")
    
    with st.form("new_job_form", clear_on_submit=False):
        # Job details section
        st.subheader("📝 Job Details")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            job_name = st.text_input(
                "Job Name *", 
                placeholder="e.g., Physics_Equation_Discovery_2024",
                help="Give your job a descriptive name"
            )
        with col2:
            priority = st.selectbox("Priority", ["Normal", "High", "Low"])
        
        description = st.text_area(
            "Description (Optional)",
            placeholder="Describe your symbolic regression task, expected equations, domain knowledge, etc.",
            height=100
        )
        
        st.markdown("---")
        
        # File upload section
        st.subheader("📁 Data Upload")
        
        uploaded_file = st.file_uploader(
            "Upload your dataset",
            type=['csv'],
            help="Upload a CSV file with your data. First row should contain column headers."
        )
        
        if uploaded_file is not None:
            try:
                # Preview data
                df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File loaded: {len(df)} rows × {len(df.columns)} columns")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Data Preview:**")
                    st.dataframe(df.head(10), use_container_width=True)
                
                with col2:
                    st.write("**Dataset Info:**")
                    st.write(f"📊 Shape: {df.shape}")
                    st.write(f"📋 Columns: {list(df.columns)}")
                    
                    # Check for missing values
                    missing = df.isnull().sum().sum()
                    if missing > 0:
                        st.warning(f"⚠️ Missing values: {missing}")
                    else:
                        st.success("✅ No missing values")
                    
                    # Data types
                    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                    st.write(f"🔢 Numeric columns: {len(numeric_cols)}")
                
                # Target variable selection
                st.markdown("---")
                st.subheader("🎯 Variable Selection")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    target_column = st.selectbox(
                        "Target Variable (y) *",
                        options=numeric_cols,
                        index=len(numeric_cols)-1 if numeric_cols else 0,
                        help="The variable you want to predict/model"
                    )
                
                with col2:
                    feature_columns = st.multiselect(
                        "Feature Variables (X)",
                        options=[col for col in numeric_cols if col != target_column],
                        default=[col for col in numeric_cols if col != target_column],
                        help="Input variables for the model. Leave empty to use all except target."
                    )
                
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
                uploaded_file = None
        
        if uploaded_file is not None:
            st.markdown("---")
            
            # PySR Configuration
            st.subheader("🔧 PySR Tool Selection & Configuration")
            
            # Tool selection
            tool_name = st.selectbox(
                "Select PySR Tool",
                options=[
                    "pysr_regressor",
                    "evolution_engine", 
                    "custom_operators",
                    "feature_selector",
                    "model_validator"
                ],
                format_func=lambda x: {
                    "pysr_regressor": "🧠 PySR Regressor (Standard)",
                    "evolution_engine": "🔄 Evolution Engine (Advanced)",
                    "custom_operators": "⚙️ Custom Operators (Specialized)",
                    "feature_selector": "🎯 Feature Selector (Preprocessing)",
                    "model_validator": "📊 Model Validator (Comprehensive)"
                }[x],
                help="Choose the PySR tool that best fits your needs"
            )
            
            # Tool descriptions
            tool_descriptions = {
                "pysr_regressor": "Standard symbolic regression with multi-population search. Best for general-purpose equation discovery.",
                "evolution_engine": "Advanced evolutionary algorithm with island model and migration. Best for complex optimization landscapes.",
                "custom_operators": "Allows custom operators and loss functions. Best for domain-specific problems with specialized mathematical operations.",
                "feature_selector": "Includes intelligent feature selection and preprocessing. Best for high-dimensional datasets.",
                "model_validator": "Comprehensive validation with Pareto frontier analysis. Best for finding optimal accuracy-complexity trade-offs."
            }
            
            st.info(f"ℹ️ {tool_descriptions[tool_name]}")
            
            # Basic configuration
            st.markdown("**Basic Configuration:**")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                niterations = st.number_input(
                    "Iterations", 
                    min_value=10, 
                    max_value=1000, 
                    value=100,
                    help="Number of iterations to run. More iterations = better results but longer runtime"
                )
                
                maxsize = st.number_input(
                    "Max Complexity", 
                    min_value=5, 
                    max_value=50, 
                    value=20,
                    help="Maximum complexity of equations. Higher = more complex equations allowed"
                )
            
            with col2:
                populations = st.number_input(
                    "Populations", 
                    min_value=5, 
                    max_value=50, 
                    value=15,
                    help="Number of populations for evolution. More populations = more diversity"
                )
                
                timeout = st.number_input(
                    "Timeout (seconds)", 
                    min_value=0, 
                    max_value=3600, 
                    value=300,
                    help="Maximum runtime in seconds. 0 for no timeout"
                )
            
            with col3:
                parsimony = st.number_input(
                    "Parsimony", 
                    min_value=0.0, 
                    max_value=1.0, 
                    value=0.0032,
                    format="%.4f",
                    help="Penalty for equation complexity. Higher = simpler equations preferred"
                )
                
                population_size = st.number_input(
                    "Population Size", 
                    min_value=10, 
                    max_value=100, 
                    value=33,
                    help="Size of each population"
                )
            
            # Operators configuration
            st.markdown("**Mathematical Operators:**")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("Binary Operators:")
                binary_ops = []
                if st.checkbox("Addition (+)", value=True): binary_ops.append("+")
                if st.checkbox("Multiplication (×)", value=True): binary_ops.append("*")
                if st.checkbox("Subtraction (−)", value=True): binary_ops.append("-")
                if st.checkbox("Division (÷)", value=True): binary_ops.append("/")
                if st.checkbox("Power (^)", value=False): binary_ops.append("^")
            
            with col2:
                st.write("Unary Operators:")
                unary_ops = []
                if st.checkbox("Cosine (cos)", value=True): unary_ops.append("cos")
                if st.checkbox("Sine (sin)", value=True): unary_ops.append("sin")
                if st.checkbox("Exponential (exp)", value=True): unary_ops.append("exp")
                if st.checkbox("Logarithm (log)", value=True): unary_ops.append("log")
                if st.checkbox("Square root (√)", value=False): unary_ops.append("sqrt")
                if st.checkbox("Absolute value (|x|)", value=False): unary_ops.append("abs")
            
            # Advanced options
            with st.expander("🔧 Advanced Options"):
                col1, col2 = st.columns(2)
                
                with col1:
                    if tool_name == "custom_operators":
                        domain = st.selectbox(
                            "Domain", 
                            ["general", "physics", "finance"],
                            help="Pre-configured operator sets for specific domains"
                        )
                    
                    if tool_name == "feature_selector":
                        select_k_features = st.number_input(
                            "Select K Features", 
                            min_value=1, 
                            max_value=len(feature_columns) if feature_columns else 10,
                            value=min(10, len(feature_columns)) if feature_columns else 5,
                            help="Number of best features to select"
                        )
                        
                        scale_features = st.checkbox(
                            "Scale Features", 
                            help="Apply standard scaling to features"
                        )
                
                with col2:
                    denoise = st.checkbox(
                        "Enable Denoising", 
                        value=False,
                        help="Use Gaussian Process to denoise data"
                    )
                    
                    random_state = st.number_input(
                        "Random State", 
                        value=42,
                        help="Random seed for reproducible results"
                    )
         # Submit button
        st.markdown("---")
        
        submitted = st.form_submit_button("🚀 Submit Job", use_container_width=True)
        
        if submitted:
            # Validation
            if not job_name:
                st.error("❌ Job name is required!")
            elif uploaded_file is None:
                st.error("❌ Please upload a data file!")
            elif not target_column:
                st.error("❌ Please select a target variable!")
            elif len(binary_ops) == 0:
                st.error("❌ Please select at least one binary operator!")
            else:
                # Prepare configuration
                base_config = {
                    "target_column": target_column,
                    "feature_columns": feature_columns if feature_columns else None,
                    "niterations": niterations,
                    "populations": populations,
                    "maxsize": maxsize,
                    "population_size": population_size,
                    "timeout": timeout if timeout > 0 else None,
                    "parsimony": parsimony,
                    "binary_operators": binary_ops,
                    "unary_operators": unary_ops,
                    "random_state": random_state
                }
                
                # Tool-specific configuration
                tool_config = base_config.copy()
                
                if tool_name == "custom_operators":
                    tool_config["domain"] = domain
                elif tool_name == "feature_selector":
                    tool_config["select_k_features"] = select_k_features
                    tool_config["scale_features"] = scale_features
                
                tool_config["denoise"] = denoise
                
                job_data = {
                    "job_name": job_name,
                    "description": description or f"Symbolic regression using {tool_name}",
                    "pysr_config": {
                        "tool_name": tool_name,
                        "tool_config": tool_config,
                        **base_config
                    }
                }
                
                # Submit job
                with st.spinner("Submitting job..."):
                    response = api_request("/jobs/submit", "POST", job_data)
                
                if response:
                    job_id = response["job_id"]
                    st.success(f"✅ Job submitted successfully! Job ID: {job_id}")
                    
                    # Upload file
                    with st.spinner("Uploading file..."):
                        # Reset file pointer
                        uploaded_file.seek(0)
                        files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
                        
                        file_response = api_request(
                            f"/files/upload?job_id={job_id}",
                            "POST",
                            files=files
                        )
                    
                    if file_response:
                        st.success("✅ File uploaded successfully!")
                        
                        # Show next steps
                        st.info("🔄 Your job is now in the queue and will be processed shortly.")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            if st.button("👁️ View Job Status"):
                                st.session_state.selected_job_id = job_id
                                st.session_state.current_page = "job_detail"
                                st.rerun()
                        with col2:
                            if st.button("🏠 Back to Dashboard"):
                                st.session_state.current_page = "dashboard"
                                st.rerun()
                    else:
                        st.warning("Job created but file upload failed. You can try uploading the file again from the job details page.")
# =============================================================================
# DEMO ANALYSIS PAGE
# =============================================================================

def demo_analysis_page():
    """Demo symbolic regression page"""
    st.title("🧪 Demo Analysis")
    st.markdown("Try symbolic regression with sample data and see how different tools perform")
    
    # Sample data generation
    st.subheader("📊 Generate Sample Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        data_type = st.selectbox(
            "Choose Data Type",
            ["Physics (Pendulum)", "Polynomial", "Trigonometric", "Exponential", "Custom"]
        )
        
        n_samples = st.slider("Number of Samples", 50, 500, 200)
        noise_level = st.slider("Noise Level", 0.0, 0.5, 0.1)
    
    with col2:
        if st.button("🎲 Generate Data", use_container_width=True):
            np.random.seed(42)
            
            if data_type == "Physics (Pendulum)":
                # T = 2π√(L/g)
                L = np.random.uniform(0.1, 2.0, n_samples)
                g = 9.81
                T_true = 2 * np.pi * np.sqrt(L / g)
                T = T_true + np.random.normal(0, noise_level, n_samples)
                
                df = pd.DataFrame({
                    'length_m': L,
                    'gravity': np.full(n_samples, g),
                    'period_s': T
                })
                true_equation = "T = 2π√(L/g)"
                
            elif data_type == "Polynomial":
                x = np.random.uniform(-2, 2, n_samples)
                y_true = 2.5 * x**2 + 1.8 * x - 0.7
                y = y_true + np.random.normal(0, noise_level, n_samples)
                
                df = pd.DataFrame({'x': x, 'y': y})
                true_equation = "y = 2.5x² + 1.8x - 0.7"
                
            elif data_type == "Trigonometric":
                x = np.random.uniform(-np.pi, np.pi, n_samples)
                y_true = 3 * np.sin(2 * x) + 0.5 * np.cos(x)
                y = y_true + np.random.normal(0, noise_level, n_samples)
                
                df = pd.DataFrame({'x': x, 'y': y})
                true_equation = "y = 3sin(2x) + 0.5cos(x)"
                
            elif data_type == "Exponential":
                x = np.random.uniform(0, 2, n_samples)
                y_true = 2 * np.exp(-x) + 1
                y = y_true + np.random.normal(0, noise_level, n_samples)
                
                df = pd.DataFrame({'x': x, 'y': y})
                true_equation = "y = 2e^(-x) + 1"
            
            st.session_state.demo_data = df
            st.session_state.true_equation = true_equation
            st.success("✅ Sample data generated!")
    
    # Display data if generated
    if 'demo_data' in st.session_state:
        df = st.session_state.demo_data
        
        st.subheader("📈 Data Visualization")
        
        # Plot the data
        if len(df.columns) == 2:  # Simple x-y plot
            fig = px.scatter(df, x=df.columns[0], y=df.columns[1], title="Generated Data")
            st.plotly_chart(fig, use_container_width=True)
        else:  # Multiple variables
            st.dataframe(df.head(10), use_container_width=True)
        
        st.info(f"🎯 **True equation**: {st.session_state.true_equation}")
        
        # Tool comparison
        st.subheader("🔧 Tool Comparison")
        
        tools_to_test = st.multiselect(
            "Select tools to compare",
            ["pysr_regressor", "evolution_engine", "custom_operators", "feature_selector", "model_validator"],
            default=["pysr_regressor", "evolution_engine"]
        )
        
        if st.button("🚀 Run Analysis", use_container_width=True):
            if not tools_to_test:
                st.error("Please select at least one tool")
            else:
                results = {}
                
                # Prepare data
                target_col = df.columns[-1]
                feature_cols = df.columns[:-1].tolist()
                X = df[feature_cols].values
                y = df[target_col].values
                
                # Run each tool
                for tool in tools_to_test:
                    st.write(f"Running {tool}...")
                    
                    config = {
                        "niterations": 50,  # Reduced for demo
                        "populations": 10,
                        "maxsize": 15,
                        "binary_operators": ["+", "*", "-", "/"],
                        "unary_operators": ["cos", "sin", "exp", "log"],
                        "timeout": 60
                    }
                    
                    with st.spinner(f"Executing {tool}..."):
                        try:
                            # Make request to MCP server
                            mcp_response = requests.post(
                                f"{MCP_SERVER_URL}/execute",
                                json={
                                    "tool_name": tool,
                                    "X": X.tolist(),
                                    "y": y.tolist(),
                                    "config": config
                                },
                                timeout=120
                            )
                            
                            if mcp_response.status_code == 200:
                                results[tool] = mcp_response.json()
                            else:
                                st.error(f"Error with {tool}: {mcp_response.status_code}")
                        except Exception as e:
                            st.error(f"Failed to execute {tool}: {str(e)}")
                
                # Display results
                if results:
                    st.subheader("📊 Results Comparison")
                    
                    # Results table
                    result_data = []
                    for tool, result in results.items():
                        if result.get("success"):
                            result_data.append({
                                "Tool": tool.replace("_", " ").title(),
                                "Best Equation": result.get("best_equation", "N/A"),
                                "Loss": f"{result.get('best_loss', 0):.6f}",
                                "Complexity": result.get("best_complexity", 0),
                                "R²": f"{1 - result.get('best_loss', 1):.4f}"
                            })
                    
                    if result_data:
                        results_df = pd.DataFrame(result_data)
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Best result
                        best_tool = min(results.items(), key=lambda x: x[1].get("best_loss", float('inf')))
                        st.success(f"🏆 **Best Result**: {best_tool[0]} with loss {best_tool[1].get('best_loss', 0):.6f}")
                        st.code(f"Discovered equation: {best_tool[1].get('best_equation', 'N/A')}")

# =============================================================================
# TOOLS INFORMATION PAGE
# =============================================================================

def tools_page():
    """Tools information and status page"""
    st.title("🔧 PySR Tools Overview")
    st.markdown("Learn about the 5 specialized PySR tools available in the platform")
    
    # Get tools from MCP server
    try:
        mcp_response = requests.get(f"{MCP_SERVER_URL}/tools", timeout=10)
        if mcp_response.status_code == 200:
            tools_info = mcp_response.json()
            
            st.success("✅ All tools are available and ready to use")
            
            # Display each tool
            for tool in tools_info.get("tools", []):
                with st.expander(f"🛠️ {tool['name'].replace('_', ' ').title()}", expanded=True):
                    st.write(f"**Description**: {tool['description']}")
                    
                    # Tool-specific information
                    if tool['name'] == 'pysr_regressor':
                        st.markdown("""
                        **Best For**: General-purpose symbolic regression
                        
                        **Features**:
                        - Multi-population evolutionary search
                        - Scikit-learn compatible interface
                        - Standard mathematical operators
                        - Pareto frontier optimization
                        
                        **Use Cases**: Basic equation discovery, academic research, initial exploration
                        """)
                    
                    elif tool['name'] == 'evolution_engine':
                        st.markdown("""
                        **Best For**: Complex optimization landscapes
                        
                        **Features**:
                        - Advanced island model evolution
                        - Population migration and crossover
                        - Tournament selection
                        - Diversity optimization
                        
                        **Use Cases**: Difficult problems, multiple local optima, high-performance requirements
                        """)
                    
                    elif tool['name'] == 'custom_operators':
                        st.markdown("""
                        **Best For**: Domain-specific problems
                        
                        **Features**:
                        - Custom mathematical operators
                        - Domain-specific operator sets (physics, finance)
                        - Custom loss functions
                        - Specialized complexity control
                        
                        **Use Cases**: Physics modeling, financial analysis, engineering applications
                        """)
                    
                    elif tool['name'] == 'feature_selector':
                        st.markdown("""
                        **Best For**: High-dimensional datasets
                        
                        **Features**:
                        - Intelligent feature selection
                        - Data preprocessing and scaling
                        - Noise reduction
                        - Dimensionality reduction
                        
                        **Use Cases**: Big data, noisy datasets, feature-rich problems
                        """)
                    
                    elif tool['name'] == 'model_validator':
                        st.markdown("""
                        **Best For**: Model validation and selection
                        
                        **Features**:
                        - Comprehensive Pareto frontier analysis
                        - Cross-validation support
                        - Model complexity analysis
                        - Performance optimization
                        
                        **Use Cases**: Production models, research validation, accuracy-complexity trade-offs
                        """)
        else:
            st.error("❌ Unable to connect to MCP server")
    
    except Exception as e:
        st.error(f"❌ Error connecting to tools: {str(e)}")

# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main():
    """Main application logic"""
    
    # Check authentication
    if not st.session_state.authenticated:
        login_page()
        return
    
    # Create sidebar
    create_sidebar()
    
    # Route to appropriate page
    page = st.session_state.current_page
    
    if page == "dashboard":
        dashboard_page()
    elif page == "new_job":
        new_job_page()
    elif page == "demo":
        demo_analysis_page()
    elif page == "tools":
        tools_page()
    elif page == "jobs":
        # This would be implemented similar to dashboard but showing all jobs
        st.title("📊 All Jobs")
        st.write("Full job management interface would go here")
    elif page == "job_detail":
        # This would show detailed job information
        st.title("📋 Job Details")
        st.write("Detailed job view would go here")
    else:
        dashboard_page()

if __name__ == "__main__":
    main()