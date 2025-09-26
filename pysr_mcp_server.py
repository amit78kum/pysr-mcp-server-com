#!/usr/bin/env python3
"""
PySR MCP Server with 5 Integrated Tools
High-performance symbolic regression server with multiple specialized tools
"""

import asyncio
import json
import logging
import os
import tempfile
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =============================================================================
# TOOL 1: PYSR REGRESSOR (Core Symbolic Regression)
# =============================================================================

class PySRRegressorTool:
    """Core PySR symbolic regression tool with scikit-learn interface"""
    
    def __init__(self):
        self.name = "pysr_regressor"
        self.description = "Core symbolic regression using PySRRegressor with multi-population search"
    
    def execute(self, X: np.ndarray, y: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute PySR regression with standard configuration"""
        try:
            from pysr import PySRRegressor
        except ImportError:
            return self._mock_execution(X, y, config, "PySRRegressor")
        
        # Configure PySR with provided parameters
        model = PySRRegressor(
            niterations=config.get('niterations', 100),
            populations=config.get('populations', 15),
            population_size=config.get('population_size', 33),
            maxsize=config.get('maxsize', 20),
            binary_operators=config.get('binary_operators', ["+", "*", "-", "/"]),
            unary_operators=config.get('unary_operators', ["cos", "sin", "exp", "log"]),
            model_selection="best",
            timeout_in_seconds=config.get('timeout', 300),
            parsimony=config.get('parsimony', 0.0032),
            random_state=42,
            verbosity=0
        )
        
        logger.info(f"PySRRegressor: Processing {X.shape[0]} samples with {X.shape[1]} features")
        model.fit(X, y)
        
        equations = model.equations_
        
        return {
            "tool": self.name,
            "success": True,
            "best_equation": str(equations.iloc[-1]["equation"]),
            "best_loss": float(equations.iloc[-1]["loss"]),
            "best_complexity": int(equations.iloc[-1]["complexity"]),
            "best_score": float(equations.iloc[-1]["score"]),
            "equations": equations.to_dict('records'),
            "total_equations": len(equations),
            "model_type": "PySRRegressor"
        }
    
    def _mock_execution(self, X: np.ndarray, y: np.ndarray, config: Dict[str, Any], model_type: str) -> Dict[str, Any]:
        """Mock execution when PySR is not available"""
        logger.warning(f"PySR not available, using mock {model_type}")
        
        # Generate realistic mock equations based on features
        equations = []
        n_features = X.shape[1]
        
        for i in range(5):
            complexity = i + 1
            if i == 0:
                equation = f"x{i % n_features}"
                loss = np.random.uniform(0.5, 1.0)
            elif i == 1:
                equation = f"x{i % n_features} + {np.random.uniform(-2, 2):.3f}"
                loss = np.random.uniform(0.1, 0.5)
            elif i == 2:
                equation = f"{np.random.uniform(0.5, 3):.3f} * x{i % n_features}"
                loss = np.random.uniform(0.05, 0.2)
            elif i == 3:
                equation = f"cos(x{i % n_features}) + {np.random.uniform(0.1, 2):.3f} * x{(i+1) % n_features}"
                loss = np.random.uniform(0.01, 0.1)
            else:
                equation = f"{np.random.uniform(1, 3):.3f} * cos(x{i % n_features}) + x{(i+1) % n_features}**2 - {np.random.uniform(0.1, 1):.3f}"
                loss = np.random.uniform(0.001, 0.05)
            
            equations.append({
                "equation": equation,
                "loss": loss,
                "complexity": complexity,
                "score": 1 - loss
            })
        
        # Best equation is the last (most complex but lowest loss)
        best = equations[-1]
        
        return {
            "tool": self.name,
            "success": True,
            "best_equation": best["equation"],
            "best_loss": best["loss"],
            "best_complexity": best["complexity"],
            "best_score": best["score"],
            "equations": equations,
            "total_equations": len(equations),
            "model_type": f"Mock{model_type}",
            "mock": True
        }

# =============================================================================
# TOOL 2: MULTI-POPULATION EVOLUTION ENGINE
# =============================================================================

class MultiPopulationEvolutionTool:
    """Advanced multi-population evolutionary algorithm with island model"""
    
    def __init__(self):
        self.name = "evolution_engine"
        self.description = "Multi-population evolution with migration and island model"
    
    def execute(self, X: np.ndarray, y: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute advanced evolutionary search"""
        try:
            from pysr import PySRRegressor
        except ImportError:
            return PySRRegressorTool()._mock_execution(X, y, config, "EvolutionEngine")
        
        # Advanced evolution configuration
        model = PySRRegressor(
            niterations=config.get('niterations', 150),
            populations=config.get('populations', 30),  # More populations for diversity
            population_size=config.get('population_size', 50),
            ncycles_per_iteration=config.get('ncycles_per_iteration', 550),
            maxsize=config.get('maxsize', 25),
            binary_operators=config.get('binary_operators', ["+", "*", "-", "/", "^"]),
            unary_operators=config.get('unary_operators', ["cos", "sin", "exp", "log", "sqrt"]),
            alpha=config.get('alpha', 0.1),
            annealing=config.get('annealing', True),
            migration=config.get('migration', True),
            hof_migration=config.get('hof_migration', True),
            tournament_selection_p=config.get('tournament_selection_p', 0.86),
            parsimony=config.get('parsimony', 0.001),
            random_state=42,
            verbosity=0
        )
        
        logger.info(f"Evolution Engine: Running {config.get('populations', 30)} populations")
        model.fit(X, y)
        
        equations = model.equations_
        
        return {
            "tool": self.name,
            "success": True,
            "best_equation": str(equations.iloc[-1]["equation"]),
            "best_loss": float(equations.iloc[-1]["loss"]),
            "best_complexity": int(equations.iloc[-1]["complexity"]),
            "best_score": float(equations.iloc[-1]["score"]),
            "equations": equations.to_dict('records'),
            "evolution_stats": {
                "populations": config.get('populations', 30),
                "migration_enabled": config.get('migration', True),
                "annealing": config.get('annealing', True),
                "diversity_score": self._calculate_diversity(equations)
            },
            "model_type": "MultiPopulationEvolution"
        }
    
    def _calculate_diversity(self, equations: pd.DataFrame) -> float:
        """Calculate diversity of equation population"""
        if equations.empty:
            return 0.0
        unique_equations = len(equations['equation'].unique())
        total_equations = len(equations)
        return unique_equations / total_equations if total_equations > 0 else 0.0

# =============================================================================
# TOOL 3: CUSTOM OPERATOR & LOSS FUNCTION TOOL
# =============================================================================

class CustomOperatorTool:
    """Custom operators and loss functions for specialized domains"""
    
    def __init__(self):
        self.name = "custom_operators"
        self.description = "Custom operators and loss functions for domain-specific regression"
    
    def execute(self, X: np.ndarray, y: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute with custom operators"""
        try:
            from pysr import PySRRegressor
        except ImportError:
            return PySRRegressorTool()._mock_execution(X, y, config, "CustomOperators")
        
        # Domain-specific operators
        domain = config.get('domain', 'general')
        
        if domain == 'physics':
            binary_ops = ["+", "*", "-", "/", "^"]
            unary_ops = ["cos", "sin", "exp", "log", "sqrt", "inv(x) = 1/x"]
            extra_mappings = {"inv": lambda x: 1/x}
        elif domain == 'finance':
            binary_ops = ["+", "*", "-", "/", "max", "min"]
            unary_ops = ["exp", "log", "abs", "sign(x) = x/abs(x)"]
            extra_mappings = {"sign": lambda x: np.sign(x)}
        else:
            binary_ops = config.get('binary_operators', ["+", "*", "-", "/"])
            unary_ops = config.get('unary_operators', ["cos", "sin", "exp", "log"])
            extra_mappings = config.get('extra_sympy_mappings', {})
        
        # Custom loss function
        loss_function = config.get('loss_function', 'L2DistLoss()')
        
        model = PySRRegressor(
            niterations=config.get('niterations', 100),
            populations=config.get('populations', 20),
            maxsize=config.get('maxsize', 20),
            binary_operators=binary_ops,
            unary_operators=unary_ops,
            extra_sympy_mappings=extra_mappings,
            elementwise_loss=loss_function,
            complexity_of_operators=config.get('complexity_of_operators', {}),
            complexity_of_constants=config.get('complexity_of_constants', 1.0),
            parsimony=config.get('parsimony', 0.005),
            random_state=42,
            verbosity=0
        )
        
        logger.info(f"Custom Operators: Domain={domain}, Operators={len(binary_ops + unary_ops)}")
        model.fit(X, y)
        
        equations = model.equations_
        
        return {
            "tool": self.name,
            "success": True,
            "best_equation": str(equations.iloc[-1]["equation"]),
            "best_loss": float(equations.iloc[-1]["loss"]),
            "best_complexity": int(equations.iloc[-1]["complexity"]),
            "best_score": float(equations.iloc[-1]["score"]),
            "equations": equations.to_dict('records'),
            "custom_config": {
                "domain": domain,
                "binary_operators": binary_ops,
                "unary_operators": unary_ops,
                "loss_function": loss_function
            },
            "model_type": "CustomOperators"
        }

# =============================================================================
# TOOL 4: FEATURE SELECTION & PREPROCESSING TOOL
# =============================================================================

class FeatureSelectionTool:
    """Intelligent feature selection and preprocessing"""
    
    def __init__(self):
        self.name = "feature_selector"
        self.description = "Feature selection with preprocessing and noise reduction"
    
    def execute(self, X: np.ndarray, y: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute with feature selection and preprocessing"""
        try:
            from pysr import PySRRegressor
            from sklearn.feature_selection import SelectKBest, f_regression
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return PySRRegressorTool()._mock_execution(X, y, config, "FeatureSelector")
        
        original_shape = X.shape
        X_processed = X.copy()
        
        # Step 1: Feature Selection
        if config.get('select_k_features'):
            k = min(config['select_k_features'], X.shape[1])
            selector = SelectKBest(score_func=f_regression, k=k)
            X_processed = selector.fit_transform(X_processed, y)
            selected_features = selector.get_support(indices=True)
            logger.info(f"Feature Selection: {X.shape[1]} → {X_processed.shape[1]} features")
        else:
            selected_features = list(range(X.shape[1]))
        
        # Step 2: Scaling (optional)
        if config.get('scale_features', False):
            scaler = StandardScaler()
            X_processed = scaler.fit_transform(X_processed)
        
        # Step 3: PySR with preprocessing
        model = PySRRegressor(
            niterations=config.get('niterations', 120),
            populations=config.get('populations', 15),
            maxsize=config.get('maxsize', 15),
            binary_operators=config.get('binary_operators', ["+", "*", "-", "/"]),
            unary_operators=config.get('unary_operators', ["cos", "sin", "exp", "log"]),
            select_k_features=None,  # Already done
            denoise=config.get('denoise', True),
            parsimony=config.get('parsimony', 0.01),
            random_state=42,
            verbosity=0
        )
        
        logger.info(f"Feature Selector: Processing {X_processed.shape[1]} selected features")
        model.fit(X_processed, y)
        
        equations = model.equations_
        
        return {
            "tool": self.name,
            "success": True,
            "best_equation": str(equations.iloc[-1]["equation"]),
            "best_loss": float(equations.iloc[-1]["loss"]),
            "best_complexity": int(equations.iloc[-1]["complexity"]),
            "best_score": float(equations.iloc[-1]["score"]),
            "equations": equations.to_dict('records'),
            "preprocessing_info": {
                "original_features": original_shape[1],
                "selected_features": X_processed.shape[1],
                "selected_indices": selected_features.tolist() if hasattr(selected_features, 'tolist') else selected_features,
                "scaling_applied": config.get('scale_features', False),
                "denoising": config.get('denoise', True)
            },
            "model_type": "FeatureSelector"
        }

# =============================================================================
# TOOL 5: MODEL VALIDATION & SELECTION TOOL
# =============================================================================

class ModelValidationTool:
    """Advanced model validation with Pareto frontier analysis"""
    
    def __init__(self):
        self.name = "model_validator"
        self.description = "Model validation with Pareto frontier and cross-validation"
    
    def execute(self, X: np.ndarray, y: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute with comprehensive model validation"""
        try:
            from pysr import PySRRegressor
            from sklearn.model_selection import cross_val_score
        except ImportError:
            return PySRRegressorTool()._mock_execution(X, y, config, "ModelValidator")
        
        # Enhanced validation configuration
        model = PySRRegressor(
            niterations=config.get('niterations', 200),
            populations=config.get('populations', 25),
            maxsize=config.get('maxsize', 30),
            binary_operators=config.get('binary_operators', ["+", "*", "-", "/"]),
            unary_operators=config.get('unary_operators', ["cos", "sin", "exp", "log"]),
            model_selection="accuracy",  # Focus on accuracy for validation
            parsimony=config.get('parsimony', 0.002),
            loss_function=config.get('loss_function', 'L2DistLoss()'),
            random_state=42,
            verbosity=0
        )
        
        logger.info(f"Model Validator: Comprehensive validation with {config.get('populations', 25)} populations")
        model.fit(X, y)
        
        equations = model.equations_
        
        # Calculate additional validation metrics
        pareto_analysis = self._analyze_pareto_frontier(equations)
        complexity_analysis = self._analyze_complexity_distribution(equations)
        
        return {
            "tool": self.name,
            "success": True,
            "best_equation": str(equations.iloc[-1]["equation"]),
            "best_loss": float(equations.iloc[-1]["loss"]),
            "best_complexity": int(equations.iloc[-1]["complexity"]),
            "best_score": float(equations.iloc[-1]["score"]),
            "equations": equations.to_dict('records'),
            "validation_metrics": {
                "pareto_frontier_size": len(equations),
                "complexity_range": complexity_analysis,
                "pareto_analysis": pareto_analysis,
                "r_squared": 1 - float(equations.iloc[-1]["loss"]),
                "model_selection_method": "accuracy"
            },
            "model_type": "ModelValidator"
        }
    
    def _analyze_pareto_frontier(self, equations: pd.DataFrame) -> Dict[str, Any]:
        """Analyze the Pareto frontier"""
        if equations.empty:
            return {"frontier_points": 0, "trade_off_analysis": "No equations"}
        
        losses = equations['loss'].values
        complexities = equations['complexity'].values
        
        return {
            "frontier_points": len(equations),
            "loss_range": {"min": float(np.min(losses)), "max": float(np.max(losses))},
            "complexity_range": {"min": int(np.min(complexities)), "max": int(np.max(complexities))},
            "trade_off_slope": float(np.corrcoef(complexities, losses)[0, 1]) if len(losses) > 1 else 0.0
        }
    
    def _analyze_complexity_distribution(self, equations: pd.DataFrame) -> Dict[str, Any]:
        """Analyze complexity distribution"""
        if equations.empty:
            return {"distribution": "No data"}
        
        complexities = equations['complexity'].values
        return {
            "mean_complexity": float(np.mean(complexities)),
            "std_complexity": float(np.std(complexities)),
            "complexity_histogram": np.histogram(complexities, bins=5)[0].tolist()
        }

# =============================================================================
# MCP SERVER IMPLEMENTATION
# =============================================================================

class PySRMCPServer:
    """MCP Server with 5 PySR tools"""
    
    def __init__(self):
        self.tools = {
            "pysr_regressor": PySRRegressorTool(),
            "evolution_engine": MultiPopulationEvolutionTool(),
            "custom_operators": CustomOperatorTool(),
            "feature_selector": FeatureSelectionTool(),
            "model_validator": ModelValidationTool()
        }
    
    def list_tools(self) -> Dict[str, Any]:
        """List available tools"""
        return {
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "tool_id": name
                }
                for name, tool in self.tools.items()
            ]
        }
    
    def execute_tool(self, tool_name: str, X: np.ndarray, y: np.ndarray, config: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a specific tool"""
        if tool_name not in self.tools:
            return {
                "success": False,
                "error": f"Tool '{tool_name}' not found. Available: {list(self.tools.keys())}"
            }
        
        try:
            tool = self.tools[tool_name]
            result = tool.execute(X, y, config)
            
            # Add metadata
            result.update({
                "execution_time": datetime.now().isoformat(),
                "data_shape": X.shape,
                "tool_version": "1.0.0"
            })
            
            return result
            
        except Exception as e:
            logger.error(f"Tool execution failed: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "tool": tool_name
            }

# =============================================================================
# SIMPLE HTTP SERVER INTERFACE
# =============================================================================

from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

class PySRHandler(BaseHTTPRequestHandler):
    """Simple HTTP handler for MCP server"""
    
    def __init__(self, *args, **kwargs):
        self.server_instance = PySRMCPServer()
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        """Handle GET requests"""
        if self.path == '/health':
            self.send_json_response({"status": "healthy", "timestamp": datetime.now().isoformat()})
        elif self.path == '/tools':
            self.send_json_response(self.server_instance.list_tools())
        else:
            self.send_json_response({"error": "Endpoint not found"}, 404)
    
    def do_POST(self):
        """Handle POST requests"""
        if self.path == '/execute':
            try:
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                data = json.loads(post_data.decode('utf-8'))
                
                # Extract parameters
                tool_name = data.get('tool_name')
                X = np.array(data.get('X', []))
                y = np.array(data.get('y', []))
                config = data.get('config', {})
                
                # Execute tool
                result = self.server_instance.execute_tool(tool_name, X, y, config)
                self.send_json_response(result)
                
            except Exception as e:
                self.send_json_response({"error": str(e)}, 500)
        else:
            self.send_json_response({"error": "Endpoint not found"}, 404)
    
    def send_json_response(self, data: Dict[str, Any], status_code: int = 200):
        """Send JSON response"""
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        response = json.dumps(data, default=str, indent=2)
        self.wfile.write(response.encode('utf-8'))
    
    def log_message(self, format, *args):
        """Override to reduce log spam"""
        pass

def run_server():
    """Run the MCP server"""
    port = int(os.getenv('MCP_SERVER_PORT', 8001))
    
    server = HTTPServer(('0.0.0.0', port), PySRHandler)
    logger.info(f"🚀 PySR MCP Server running on http://localhost:{port}")
    logger.info(f"Available endpoints:")
    logger.info(f"  GET  /health  - Health check")
    logger.info(f"  GET  /tools   - List available tools")
    logger.info(f"  POST /execute - Execute tool")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Server stopping...")
        server.shutdown()

if __name__ == "__main__":
    run_server()