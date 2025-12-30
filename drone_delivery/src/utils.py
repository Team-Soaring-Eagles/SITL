"""
Utility Functions
-----------------
Helper functions and configuration loading.
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional
from pathlib import Path


def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """
    Setup logging configuration.
    
    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional file path for log output
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    # Format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    
    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    root_logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Suppress noisy loggers
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('werkzeug').setLevel(logging.WARNING)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file (relative to project root or absolute)
        
    Returns:
        Configuration dictionary
    """
    # Find config file
    if os.path.isabs(config_path):
        path = Path(config_path)
    else:
        # Try relative to script location
        script_dir = Path(__file__).parent.parent
        path = script_dir / config_path
        
        if not path.exists():
            # Try current directory
            path = Path(config_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(path, 'r') as f:
        config = yaml.safe_load(f)
    
    return config


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration.
    
    Returns:
        Default configuration dictionary
    """
    return {
        "survey_area": {
            "corners": [
                {"lat": 28.6139, "lon": 77.2090},
                {"lat": 28.6145, "lon": 77.2090},
                {"lat": 28.6145, "lon": 77.2100},
                {"lat": 28.6139, "lon": 77.2100}
            ]
        },
        "flight": {
            "altitude_m": 15.0,
            "speed_mps": 3.0,
            "lane_spacing_m": 5.0,
            "waypoint_acceptance_m": 2.0
        },
        "camera": {
            "device_id": 0,
            "width": 1280,
            "height": 720,
            "fps": 30,
            "hfov_deg": 62.2,
            "vfov_deg": 37.4
        },
        "detection": {
            "model_path": "models/model.onnx",
            "model_type": "onnx",
            "confidence_threshold": 0.5,
            "nms_threshold": 0.4,
            "input_size": 640,
            "class_names": ["target"]
        },
        "ground_station": {
            "host": "192.168.1.100",
            "port": 5000,
            "protocol": "http",
            "retry_attempts": 3,
            "timeout_s": 5.0
        },
        "pixhawk": {
            "connection_string": "/dev/serial0",
            "baud_rate": 57600
        },
        "logging": {
            "level": "INFO",
            "save_detections": True,
            "detections_dir": "detections/"
        }
    }


def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate configuration has required fields.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        True if valid
        
    Raises:
        ValueError: If required fields missing
    """
    required_sections = ["survey_area", "flight", "camera", "detection", "pixhawk"]
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    
    # Validate survey area has 4 corners
    corners = config.get("survey_area", {}).get("corners", [])
    if len(corners) != 4:
        raise ValueError("Survey area must have exactly 4 corners")
    
    return True


def corners_from_config(config: Dict[str, Any]):
    """
    Extract corner coordinates from config as list of tuples.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        List of (lat, lon) tuples
    """
    corners = config.get("survey_area", {}).get("corners", [])
    return [(c["lat"], c["lon"]) for c in corners]
