#!/usr/bin/env python3
"""
Drone Detection & Delivery System - Main Entry Point
-----------------------------------------------------
Autonomous object detection and coordinate transmission for package delivery.

Usage:
    python main.py scanner --connection /dev/serial0    # Scanner drone mode
    python main.py ground_station --port 5000           # Ground station mode
    python main.py sitl --test-pattern                  # SITL simulation
"""

import argparse
import logging
import signal
import sys
import time
from typing import Optional

from drone_controller import DroneController, SITLController
from flight_patterns import FlightPatternGenerator, Waypoint, visualize_pattern
from object_detector import ObjectDetector, MockObjectDetector, Detection
from distance_calculator import DistanceCalculator, CameraParams
from ground_station import GroundStationServer, GroundStationClient
from utils import setup_logging, load_config, get_default_config, validate_config, corners_from_config


logger = logging.getLogger(__name__)


class ScannerDroneMission:
    """
    Scanner drone mission controller.
    
    Executes lawnmower pattern, detects objects, and sends coordinates to ground station.
    """
    
    def __init__(self, config: dict):
        """
        Initialize scanner drone mission.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self._running = False
        
        # Initialize components
        self.drone: Optional[DroneController] = None
        self.detector: Optional[ObjectDetector] = None
        self.distance_calc: Optional[DistanceCalculator] = None
        self.gs_client: Optional[GroundStationClient] = None
        self.pattern_gen = FlightPatternGenerator()
        
    def setup(self, use_mock: bool = False) -> bool:
        """
        Setup all components.
        
        Args:
            use_mock: Use mock detector for testing
            
        Returns:
            True if setup successful
        """
        try:
            # Initialize drone controller
            pixhawk_config = self.config.get("pixhawk", {})
            self.drone = DroneController(
                connection_string=pixhawk_config.get("connection_string", "/dev/serial0"),
                baud_rate=pixhawk_config.get("baud_rate", 57600)
            )
            
            # Connect to drone
            if not self.drone.connect():
                logger.error("Failed to connect to drone")
                return False
            
            # Initialize object detector
            detection_config = self.config.get("detection", {})
            camera_config = self.config.get("camera", {})
            
            if use_mock:
                self.detector = MockObjectDetector(
                    frame_width=camera_config.get("width", 1280),
                    frame_height=camera_config.get("height", 720)
                )
            else:
                self.detector = ObjectDetector(
                    model_path=detection_config.get("model_path", "models/model.onnx"),
                    class_names=detection_config.get("class_names", ["target"]),
                    input_size=detection_config.get("input_size", 640),
                    confidence_threshold=detection_config.get("confidence_threshold", 0.5),
                    nms_threshold=detection_config.get("nms_threshold", 0.4),
                    camera_device=camera_config.get("device_id", 0),
                    camera_width=camera_config.get("width", 1280),
                    camera_height=camera_config.get("height", 720)
                )
            
            # Load model and init camera
            if not self.detector.load_model():
                logger.error("Failed to load detection model")
                return False
            
            if not self.detector.init_camera():
                logger.error("Failed to initialize camera")
                return False
            
            # Initialize distance calculator
            self.distance_calc = DistanceCalculator(CameraParams(
                width=camera_config.get("width", 1280),
                height=camera_config.get("height", 720),
                hfov_deg=camera_config.get("hfov_deg", 62.2),
                vfov_deg=camera_config.get("vfov_deg", 37.4)
            ))
            
            # Initialize ground station client
            gs_config = self.config.get("ground_station", {})
            self.gs_client = GroundStationClient(
                host=gs_config.get("host", "192.168.1.100"),
                port=gs_config.get("port", 5000),
                protocol=gs_config.get("protocol", "http")
            )
            
            logger.info("Scanner drone setup complete")
            return True
            
        except Exception as e:
            logger.error(f"Setup failed: {e}")
            return False
    
    def run_mission(self) -> bool:
        """
        Execute the scanning mission.
        
        1. Take off
        2. Navigate lawnmower pattern
        3. Detect objects and send coordinates
        4. Return to launch
        
        Returns:
            True if mission completed successfully
        """
        if not self.drone:
            logger.error("Drone not initialized")
            return False
        
        self._running = True
        flight_config = self.config.get("flight", {})
        altitude = flight_config.get("altitude_m", 15.0)
        speed = flight_config.get("speed_mps", 3.0)
        lane_spacing = flight_config.get("lane_spacing_m", 5.0)
        wp_acceptance = flight_config.get("waypoint_acceptance_m", 2.0)
        
        try:
            # Generate lawnmower pattern
            corners = corners_from_config(self.config)
            waypoints = self.pattern_gen.generate_lawnmower_pattern(
                corners=corners,
                altitude=altitude,
                lane_spacing=lane_spacing
            )
            
            stats = self.pattern_gen.calculate_pattern_stats(waypoints)
            logger.info(f"Mission: {len(waypoints)} waypoints, {stats['total_distance']:.0f}m, "
                       f"~{stats['estimated_time']/60:.1f} min")
            
            # Takeoff
            logger.info("Starting takeoff...")
            if not self.drone.arm_and_takeoff(altitude):
                logger.error("Takeoff failed")
                return False
            
            # Execute pattern
            for i, wp in enumerate(waypoints):
                if not self._running:
                    logger.info("Mission aborted")
                    break
                
                logger.info(f"Waypoint {i+1}/{len(waypoints)}: ({wp.lat:.6f}, {wp.lon:.6f})")
                
                # Navigate to waypoint
                self.drone.goto_position(wp.lat, wp.lon, wp.alt, groundspeed=speed)
                
                # While traveling, run detection
                while self._running:
                    # Check if reached waypoint
                    current_lat, current_lon, _ = self.drone.get_position()
                    distance = self.pattern_gen._haversine_distance(
                        current_lat, current_lon, wp.lat, wp.lon
                    )
                    
                    if distance <= wp_acceptance:
                        logger.debug(f"Reached waypoint {i+1}")
                        break
                    
                    # Run detection
                    self._run_detection_cycle()
                    
                    time.sleep(0.1)  # Small delay between detection cycles
            
            # Return to launch
            logger.info("Returning to launch...")
            self.drone.return_to_launch()
            
            return True
            
        except Exception as e:
            logger.error(f"Mission error: {e}")
            return False
        finally:
            self._cleanup()
    
    def _run_detection_cycle(self):
        """Run one detection cycle and process results."""
        if not self.detector or not self.distance_calc or not self.drone:
            return
        
        frame = self.detector.capture_frame()
        if frame is None:
            return
        
        detections = self.detector.detect(frame)
        
        for det in detections:
            self._process_detection(det)
    
    def _process_detection(self, detection: Detection):
        """
        Process a detection and send to ground station.
        
        Args:
            detection: Detection object
        """
        if not self.drone or not self.distance_calc or not self.gs_client:
            return
        
        # Get current drone state
        lat, lon, alt = self.drone.get_position()
        heading = self.drone.get_heading()
        
        # Calculate target coordinate
        target = self.distance_calc.calculate_target_coordinate(
            pixel_x=detection.center_x,
            pixel_y=detection.center_y,
            drone_lat=lat,
            drone_lon=lon,
            altitude=alt,
            heading_deg=heading
        )
        
        logger.info(
            f"Detection: {detection.class_name} ({detection.confidence:.2f}) -> "
            f"Target: ({target.lat:.6f}, {target.lon:.6f})"
        )
        
        # Send to ground station
        target_id = self.gs_client.send_target(
            lat=target.lat,
            lon=target.lon,
            confidence=detection.confidence,
            class_name=detection.class_name,
            scanner_lat=lat,
            scanner_lon=lon,
            scanner_alt=alt,
            distance_m=target.distance_m
        )
        
        if target_id:
            logger.info(f"Target sent to ground station: {target_id}")
        else:
            logger.warning("Failed to send target to ground station")
    
    def stop(self):
        """Stop the mission."""
        self._running = False
    
    def _cleanup(self):
        """Cleanup resources."""
        if self.detector:
            self.detector.release_camera()
        if self.drone:
            self.drone.disconnect()


def run_scanner_mode(args):
    """Run in scanner drone mode."""
    try:
        config = load_config(args.config)
        validate_config(config)
    except FileNotFoundError:
        logger.warning(f"Config not found, using defaults")
        config = get_default_config()
    
    # Override connection string if provided
    if args.connection:
        config["pixhawk"]["connection_string"] = args.connection
    
    if args.model:
        config["detection"]["model_path"] = args.model
    
    mission = ScannerDroneMission(config)
    
    # Setup signal handlers
    def signal_handler(sig, frame):
        logger.info("Received shutdown signal")
        mission.stop()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Setup and run
    if not mission.setup(use_mock=args.mock):
        logger.error("Mission setup failed")
        sys.exit(1)
    
    success = mission.run_mission()
    sys.exit(0 if success else 1)


def run_ground_station_mode(args):
    """Run in ground station mode."""
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        config = get_default_config()
    
    gs_config = config.get("ground_station", {})
    port = args.port or gs_config.get("port", 5000)
    
    server = GroundStationServer(host="0.0.0.0", port=port)
    
    def on_new_target(target):
        logger.info(f"New target queued: {target.target_id}")
    
    server.set_new_target_callback(on_new_target)
    
    logger.info(f"Starting ground station on port {port}")
    logger.info("Press Ctrl+C to stop")
    
    try:
        server.start(threaded=False)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        server.stop()


def run_sitl_mode(args):
    """Run in SITL simulation mode."""
    logger.info("Starting SITL simulation...")
    
    # Start SITL
    controller = SITLController(
        home_lat=28.6139,
        home_lon=77.2090
    )
    
    if not controller.start_sitl():
        logger.error("Failed to start SITL")
        sys.exit(1)
    
    time.sleep(5)  # Wait for SITL to initialize
    
    if not controller.connect():
        logger.error("Failed to connect to SITL")
        sys.exit(1)
    
    try:
        if args.test_pattern:
            # Test pattern generation
            pattern_gen = FlightPatternGenerator()
            corners = [
                (28.6139, 77.2090),
                (28.6145, 77.2090),
                (28.6145, 77.2100),
                (28.6139, 77.2100)
            ]
            waypoints = pattern_gen.generate_lawnmower_pattern(
                corners=corners,
                altitude=15.0,
                lane_spacing=5.0
            )
            
            print("\nLawnmower Pattern:")
            print(visualize_pattern(waypoints))
            
            stats = pattern_gen.calculate_pattern_stats(waypoints)
            print(f"\nStats: {len(waypoints)} waypoints, "
                  f"{stats['total_distance']:.0f}m, "
                  f"~{stats['estimated_time']/60:.1f} min")
        
        if args.test_flight:
            # Test flight
            logger.info("Testing takeoff...")
            if controller.arm_and_takeoff(10):
                logger.info("Takeoff successful!")
                
                # Fly to a point
                lat, lon, _ = controller.get_position()
                controller.goto_position(lat + 0.0001, lon, 10)
                
                time.sleep(10)
                
                logger.info("Returning to launch...")
                controller.return_to_launch()
                
                time.sleep(20)
        
        if args.test_detector:
            # Test detector with mock
            logger.info("Testing mock detector...")
            detector = MockObjectDetector()
            detector.load_model()
            detector.init_camera()
            
            distance_calc = DistanceCalculator()
            
            for _ in range(10):
                frame = detector.capture_frame()
                detections = detector.detect(frame)
                
                for det in detections:
                    lat, lon, alt = controller.get_position()
                    heading = controller.get_heading()
                    
                    target = distance_calc.calculate_target_coordinate(
                        pixel_x=det.center_x,
                        pixel_y=det.center_y,
                        drone_lat=lat,
                        drone_lon=lon,
                        altitude=alt or 10.0,
                        heading_deg=heading
                    )
                    
                    print(f"Detection: {det.class_name} -> Target: ({target.lat:.6f}, {target.lon:.6f})")
                
                time.sleep(0.5)
    
    finally:
        controller.disconnect()
        controller.stop_sitl()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Drone Detection & Delivery System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Scanner mode:      python main.py scanner --connection /dev/serial0
  Ground station:    python main.py ground_station --port 5000
  SITL simulation:   python main.py sitl --test-pattern --test-flight
        """
    )
    
    # Global arguments
    parser.add_argument("--config", "-c", default="config/config.yaml",
                        help="Path to configuration file")
    parser.add_argument("--log-level", "-l", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Logging level")
    
    subparsers = parser.add_subparsers(dest="mode", help="Operating mode")
    
    # Scanner mode
    scanner_parser = subparsers.add_parser("scanner", help="Run as scanner drone")
    scanner_parser.add_argument("--connection", help="Pixhawk connection string")
    scanner_parser.add_argument("--model", help="Path to ONNX model")
    scanner_parser.add_argument("--mock", action="store_true",
                                help="Use mock detector for testing")
    
    # Ground station mode
    gs_parser = subparsers.add_parser("ground_station", help="Run as ground station")
    gs_parser.add_argument("--port", "-p", type=int, help="Server port")
    
    # SITL mode
    sitl_parser = subparsers.add_parser("sitl", help="Run SITL simulation")
    sitl_parser.add_argument("--test-pattern", action="store_true",
                             help="Test flight pattern generation")
    sitl_parser.add_argument("--test-flight", action="store_true",
                             help="Test simulated flight")
    sitl_parser.add_argument("--test-detector", action="store_true",
                             help="Test mock detector")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Run appropriate mode
    if args.mode == "scanner":
        run_scanner_mode(args)
    elif args.mode == "ground_station":
        run_ground_station_mode(args)
    elif args.mode == "sitl":
        run_sitl_mode(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
