"""
Ground Station Module
---------------------
Central coordination server for drone communication.
Receives target coordinates from scanner drone and manages mission queue.
"""

import json
import logging
import threading
import time
from typing import Dict, List, Optional, Callable
from dataclasses import dataclass, asdict
from queue import Queue

from flask import Flask, request, jsonify

logger = logging.getLogger(__name__)


@dataclass
class TargetReport:
    """A detected target report from scanner drone."""
    target_id: str
    lat: float
    lon: float
    confidence: float
    class_name: str
    timestamp: float
    scanner_lat: float      # Scanner drone position when detected
    scanner_lon: float
    scanner_alt: float
    distance_m: float       # Distance from scanner to target
    status: str = "pending"  # pending, assigned, completed


class GroundStationServer:
    """
    Flask-based ground station server.
    
    Endpoints:
    - POST /api/target - Receive new target from scanner drone
    - GET /api/targets - List all targets
    - GET /api/targets/pending - List pending targets
    - POST /api/targets/<id>/assign - Assign target to dropper
    - POST /api/targets/<id>/complete - Mark target as completed
    - GET /api/status - Get system status
    """
    
    def __init__(self, host: str = "0.0.0.0", port: int = 5000):
        """
        Initialize ground station server.
        
        Args:
            host: Server host address
            port: Server port
        """
        self.host = host
        self.port = port
        
        # Target storage
        self.targets: Dict[str, TargetReport] = {}
        self.target_queue: Queue = Queue()
        self._lock = threading.Lock()
        
        # Callbacks
        self._on_new_target: Optional[Callable[[TargetReport], None]] = None
        
        # Flask app
        self.app = Flask(__name__)
        self._setup_routes()
        
        # Server thread
        self._server_thread: Optional[threading.Thread] = None
        self._running = False
    
    def _setup_routes(self):
        """Setup Flask routes."""
        
        @self.app.route("/api/target", methods=["POST"])
        def receive_target():
            """Receive a new target from scanner drone."""
            try:
                data = request.get_json()
                
                # Generate target ID
                target_id = f"TGT_{int(time.time() * 1000)}"
                
                target = TargetReport(
                    target_id=target_id,
                    lat=data["lat"],
                    lon=data["lon"],
                    confidence=data.get("confidence", 0.0),
                    class_name=data.get("class_name", "unknown"),
                    timestamp=data.get("timestamp", time.time()),
                    scanner_lat=data.get("scanner_lat", 0.0),
                    scanner_lon=data.get("scanner_lon", 0.0),
                    scanner_alt=data.get("scanner_alt", 0.0),
                    distance_m=data.get("distance_m", 0.0),
                    status="pending"
                )
                
                with self._lock:
                    self.targets[target_id] = target
                    self.target_queue.put(target)
                
                logger.info(f"New target received: {target_id} at ({target.lat:.6f}, {target.lon:.6f})")
                
                # Trigger callback
                if self._on_new_target:
                    self._on_new_target(target)
                
                return jsonify({
                    "status": "success",
                    "target_id": target_id,
                    "message": "Target received and queued"
                }), 201
                
            except Exception as e:
                logger.error(f"Error receiving target: {e}")
                return jsonify({"status": "error", "message": str(e)}), 400
        
        @self.app.route("/api/targets", methods=["GET"])
        def list_targets():
            """List all targets."""
            with self._lock:
                targets_list = [asdict(t) for t in self.targets.values()]
            return jsonify({"targets": targets_list})
        
        @self.app.route("/api/targets/pending", methods=["GET"])
        def list_pending_targets():
            """List pending targets."""
            with self._lock:
                pending = [
                    asdict(t) for t in self.targets.values()
                    if t.status == "pending"
                ]
            return jsonify({"targets": pending})
        
        @self.app.route("/api/targets/<target_id>/assign", methods=["POST"])
        def assign_target(target_id):
            """Mark target as assigned to dropper drone."""
            with self._lock:
                if target_id not in self.targets:
                    return jsonify({"status": "error", "message": "Target not found"}), 404
                self.targets[target_id].status = "assigned"
            return jsonify({"status": "success", "message": f"Target {target_id} assigned"})
        
        @self.app.route("/api/targets/<target_id>/complete", methods=["POST"])
        def complete_target(target_id):
            """Mark target as completed."""
            with self._lock:
                if target_id not in self.targets:
                    return jsonify({"status": "error", "message": "Target not found"}), 404
                self.targets[target_id].status = "completed"
            logger.info(f"Target {target_id} marked as completed")
            return jsonify({"status": "success", "message": f"Target {target_id} completed"})
        
        @self.app.route("/api/status", methods=["GET"])
        def system_status():
            """Get system status."""
            with self._lock:
                pending_count = sum(1 for t in self.targets.values() if t.status == "pending")
                assigned_count = sum(1 for t in self.targets.values() if t.status == "assigned")
                completed_count = sum(1 for t in self.targets.values() if t.status == "completed")
            
            return jsonify({
                "status": "running",
                "total_targets": len(self.targets),
                "pending": pending_count,
                "assigned": assigned_count,
                "completed": completed_count,
                "queue_size": self.target_queue.qsize()
            })
        
        @self.app.route("/api/next", methods=["GET"])
        def get_next_target():
            """Get next pending target for dropper drone."""
            with self._lock:
                for target in self.targets.values():
                    if target.status == "pending":
                        return jsonify(asdict(target))
            return jsonify({"status": "empty", "message": "No pending targets"})
    
    def set_new_target_callback(self, callback: Callable[[TargetReport], None]):
        """Set callback for new target events."""
        self._on_new_target = callback
    
    def start(self, threaded: bool = True):
        """
        Start the ground station server.
        
        Args:
            threaded: Run in background thread if True
        """
        if threaded:
            self._running = True
            self._server_thread = threading.Thread(target=self._run_server)
            self._server_thread.daemon = True
            self._server_thread.start()
            logger.info(f"Ground station started on {self.host}:{self.port}")
        else:
            self._run_server()
    
    def _run_server(self):
        """Run Flask server."""
        # Suppress Flask logging in production
        import logging as flask_logging
        flask_logging.getLogger('werkzeug').setLevel(flask_logging.WARNING)
        
        self.app.run(host=self.host, port=self.port, threaded=True)
    
    def stop(self):
        """Stop the server."""
        self._running = False
        logger.info("Ground station stopped")
    
    def get_next_target(self) -> Optional[TargetReport]:
        """
        Get next pending target from queue.
        
        Returns:
            Next TargetReport or None if queue empty
        """
        try:
            return self.target_queue.get_nowait()
        except:
            return None


class GroundStationClient:
    """
    Client for communicating with ground station.
    Used by scanner drone to send target coordinates.
    """
    
    def __init__(self, host: str, port: int = 5000, protocol: str = "http"):
        """
        Initialize ground station client.
        
        Args:
            host: Ground station host address
            port: Ground station port
            protocol: "http" or "https"
        """
        self.base_url = f"{protocol}://{host}:{port}"
        self.timeout = 5.0
        self.retry_attempts = 3
    
    def send_target(
        self,
        lat: float,
        lon: float,
        confidence: float,
        class_name: str,
        scanner_lat: float,
        scanner_lon: float,
        scanner_alt: float,
        distance_m: float
    ) -> Optional[str]:
        """
        Send target coordinate to ground station.
        
        Args:
            lat: Target latitude
            lon: Target longitude
            confidence: Detection confidence
            class_name: Detected class name
            scanner_lat: Scanner drone latitude
            scanner_lon: Scanner drone longitude
            scanner_alt: Scanner drone altitude
            distance_m: Distance from scanner to target
            
        Returns:
            Target ID if successful, None otherwise
        """
        import requests
        
        payload = {
            "lat": lat,
            "lon": lon,
            "confidence": confidence,
            "class_name": class_name,
            "timestamp": time.time(),
            "scanner_lat": scanner_lat,
            "scanner_lon": scanner_lon,
            "scanner_alt": scanner_alt,
            "distance_m": distance_m
        }
        
        for attempt in range(self.retry_attempts):
            try:
                response = requests.post(
                    f"{self.base_url}/api/target",
                    json=payload,
                    timeout=self.timeout
                )
                
                if response.status_code == 201:
                    data = response.json()
                    target_id = data.get("target_id")
                    logger.info(f"Target sent successfully: {target_id}")
                    return target_id
                else:
                    logger.warning(f"Failed to send target: {response.text}")
                    
            except requests.RequestException as e:
                logger.warning(f"Request failed (attempt {attempt + 1}): {e}")
                time.sleep(1)
        
        logger.error("Failed to send target after all retries")
        return None
    
    def get_status(self) -> Optional[dict]:
        """Get ground station status."""
        import requests
        
        try:
            response = requests.get(
                f"{self.base_url}/api/status",
                timeout=self.timeout
            )
            if response.status_code == 200:
                return response.json()
        except requests.RequestException as e:
            logger.error(f"Failed to get status: {e}")
        
        return None
    
    def get_pending_targets(self) -> List[dict]:
        """Get list of pending targets."""
        import requests
        
        try:
            response = requests.get(
                f"{self.base_url}/api/targets/pending",
                timeout=self.timeout
            )
            if response.status_code == 200:
                return response.json().get("targets", [])
        except requests.RequestException as e:
            logger.error(f"Failed to get pending targets: {e}")
        
        return []
    
    def mark_target_complete(self, target_id: str) -> bool:
        """Mark a target as completed."""
        import requests
        
        try:
            response = requests.post(
                f"{self.base_url}/api/targets/{target_id}/complete",
                timeout=self.timeout
            )
            return response.status_code == 200
        except requests.RequestException as e:
            logger.error(f"Failed to mark target complete: {e}")
            return False
