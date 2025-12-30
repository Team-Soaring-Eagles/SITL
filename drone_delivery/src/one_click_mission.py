#!/usr/bin/env python3
"""
One-Click Scan Mission
----------------------
Single-command mission for autonomous human detection survey.

Feed 4 GPS coordinates, drone takes off, follows coverage-optimized pattern,
stops at each waypoint to scan for humans, sends coordinates when detected.

Usage:
    python one_click_mission.py --corners "lat1,lon1 lat2,lon2 lat3,lon3 lat4,lon4" --altitude 15
    
Or interactively:
    python one_click_mission.py --interactive
"""

import argparse
import logging
import signal
import sys
import time
from typing import List, Tuple, Optional
from dataclasses import dataclass

# Add parent directory to path for imports
sys.path.insert(0, '/home/prasun/tse/drone_delivery/src')

from drone_controller import DroneController, SITLController
from flight_patterns import FlightPatternGenerator, Waypoint, visualize_pattern
from object_detector import ObjectDetector, MockObjectDetector, Detection
from distance_calculator import DistanceCalculator, CameraParams
from ground_station import GroundStationClient
from utils import setup_logging, load_config, get_default_config


logger = logging.getLogger(__name__)


@dataclass
class ScanMissionConfig:
    """Configuration for a scan mission."""
    corners: List[Tuple[float, float]]  # 4 GPS corners
    altitude: float = 15.0               # Flight altitude in meters
    scan_time: float = 3.0               # Time to hover and scan at each waypoint (seconds)
    overlap_percent: float = 20.0        # Overlap between scan areas
    speed: float = 5.0                   # Flight speed in m/s
    camera_hfov: float = 62.2            # Camera horizontal FOV
    camera_vfov: float = 37.4            # Camera vertical FOV
    connection: str = "/dev/serial0"     # Pixhawk connection
    model_path: str = "models/model.onnx"
    gs_host: str = "192.168.1.100"       # Ground station host
    gs_port: int = 5000


class OneClickScanMission:
    """
    One-click mission executor for stop-and-scan human detection.
    
    Mission flow:
    1. Take off to survey altitude
    2. Navigate to each scan waypoint
    3. Hover for scan_time seconds
    4. Capture and analyze frames for humans
    5. If human detected, calculate GPS coordinate and send to GCS
    6. Move to next waypoint
    7. Return to launch after completing all waypoints
    """
    
    def __init__(self, config: ScanMissionConfig, use_sitl: bool = False, use_mock: bool = False):
        """
        Initialize mission.
        
        Args:
            config: Mission configuration
            use_sitl: Use SITL simulator instead of real hardware
            use_mock: Use mock detector instead of real camera/model
        """
        self.config = config
        self.use_sitl = use_sitl
        self.use_mock = use_mock
        
        self._running = False
        self._current_waypoint = 0
        self._detections_count = 0
        
        # Components (initialized in setup)
        self.drone: Optional[DroneController] = None
        self.detector: Optional[ObjectDetector] = None
        self.distance_calc: Optional[DistanceCalculator] = None
        self.gs_client: Optional[GroundStationClient] = None
        self.pattern_gen = FlightPatternGenerator()
        self.waypoints: List[Waypoint] = []
    
    def setup(self) -> bool:
        """
        Initialize all components and generate waypoints.
        
        Returns:
            True if setup successful
        """
        logger.info("=" * 60)
        logger.info("ONE-CLICK SCAN MISSION - SETUP")
        logger.info("=" * 60)
        
        try:
            # Generate scan pattern
            logger.info("Generating coverage-optimized scan pattern...")
            self.waypoints = self.pattern_gen.generate_scan_grid_pattern(
                corners=self.config.corners,
                altitude=self.config.altitude,
                camera_hfov_deg=self.config.camera_hfov,
                camera_vfov_deg=self.config.camera_vfov,
                overlap_percent=self.config.overlap_percent
            )
            
            stats = self.pattern_gen.calculate_pattern_stats(self.waypoints)
            # Add hover time to estimate
            total_hover_time = len(self.waypoints) * self.config.scan_time
            estimated_time = stats['estimated_time'] + total_hover_time
            
            logger.info(f"Pattern: {len(self.waypoints)} scan points")
            logger.info(f"Total distance: {stats['total_distance']:.0f}m")
            logger.info(f"Estimated time: {estimated_time/60:.1f} minutes")
            
            print("\n" + visualize_pattern(self.waypoints))
            
            # Initialize drone controller
            logger.info("Connecting to drone...")
            if self.use_sitl:
                self.drone = SITLController(
                    home_lat=self.config.corners[0][0],
                    home_lon=self.config.corners[0][1]
                )
                if not self.drone.start_sitl():
                    raise RuntimeError("Failed to start SITL")
                time.sleep(3)
            else:
                self.drone = DroneController(
                    connection_string=self.config.connection,
                    baud_rate=57600
                )
            
            if not self.drone.connect():
                raise RuntimeError("Failed to connect to drone")
            
            # Initialize detector
            logger.info("Initializing object detector...")
            if self.use_mock:
                self.detector = MockObjectDetector(
                    frame_width=1280,
                    frame_height=720
                )
            else:
                self.detector = ObjectDetector(
                    model_path=self.config.model_path,
                    class_names=["human", "person"],  # Common human class names
                    input_size=640,
                    confidence_threshold=0.5,
                    camera_width=1280,
                    camera_height=720
                )
            
            if not self.detector.load_model():
                raise RuntimeError("Failed to load detection model")
            
            if not self.detector.init_camera():
                raise RuntimeError("Failed to initialize camera")
            
            # Initialize distance calculator
            self.distance_calc = DistanceCalculator(CameraParams(
                width=1280,
                height=720,
                hfov_deg=self.config.camera_hfov,
                vfov_deg=self.config.camera_vfov
            ))
            
            # Initialize ground station client
            self.gs_client = GroundStationClient(
                host=self.config.gs_host,
                port=self.config.gs_port
            )
            
            logger.info("Setup complete!")
            return True
            
        except Exception as e:
            logger.error(f"Setup failed: {e}")
            return False
    
    def execute(self) -> bool:
        """
        Execute the scan mission.
        
        Returns:
            True if mission completed successfully
        """
        if not self.drone or not self.detector:
            logger.error("Mission not initialized. Call setup() first.")
            return False
        
        self._running = True
        
        logger.info("=" * 60)
        logger.info("STARTING MISSION")
        logger.info("=" * 60)
        
        try:
            # Takeoff
            logger.info(f"Taking off to {self.config.altitude}m...")
            if not self.drone.arm_and_takeoff(self.config.altitude):
                raise RuntimeError("Takeoff failed")
            
            logger.info("Takeoff complete. Starting scan pattern...")
            
            # Execute scan at each waypoint
            total_wps = len(self.waypoints)
            
            for i, wp in enumerate(self.waypoints):
                if not self._running:
                    logger.info("Mission aborted by user")
                    break
                
                self._current_waypoint = i
                logger.info(f"\n--- Waypoint {i+1}/{total_wps} ---")
                logger.info(f"Flying to ({wp.lat:.6f}, {wp.lon:.6f})")
                
                # Navigate to waypoint
                self.drone.goto_position(wp.lat, wp.lon, wp.alt, groundspeed=self.config.speed)
                
                # Wait to reach waypoint
                if not self.drone.wait_for_waypoint(wp.lat, wp.lon, acceptance_radius=2.0, timeout=60):
                    logger.warning(f"Waypoint {i+1} timeout, continuing...")
                    continue
                
                # STOP AND SCAN
                logger.info(f"Hovering for {self.config.scan_time}s - SCANNING...")
                humans_found = self._scan_at_waypoint()
                
                if humans_found:
                    logger.info(f"✓ Human detected at waypoint {i+1}!")
                else:
                    logger.info(f"No humans detected at waypoint {i+1}")
            
            # Return to launch
            logger.info("\n" + "=" * 60)
            logger.info("SCAN COMPLETE - Returning to launch")
            logger.info(f"Total detections: {self._detections_count}")
            logger.info("=" * 60)
            
            self.drone.return_to_launch()
            
            return True
            
        except Exception as e:
            logger.error(f"Mission error: {e}")
            if self.drone:
                logger.info("Emergency: Returning to launch...")
                self.drone.return_to_launch()
            return False
        
        finally:
            self._cleanup()
    
    def _scan_at_waypoint(self) -> bool:
        """
        Perform scan at current waypoint position.
        Captures frames for scan_time seconds and checks for humans.
        
        Returns:
            True if human(s) detected
        """
        if not self.detector or not self.drone or not self.distance_calc:
            return False
        
        found_human = False
        scan_start = time.time()
        
        while (time.time() - scan_start) < self.config.scan_time:
            if not self._running:
                break
            
            # Capture and detect
            frame = self.detector.capture_frame()
            if frame is None:
                continue
            
            detections = self.detector.detect(frame)
            
            # Check for humans
            for det in detections:
                if det.class_name.lower() in ['human', 'person', 'target']:
                    found_human = True
                    self._detections_count += 1
                    
                    # Calculate GPS coordinate
                    lat, lon, alt = self.drone.get_position()
                    heading = self.drone.get_heading()
                    
                    target = self.distance_calc.calculate_target_coordinate(
                        pixel_x=det.center_x,
                        pixel_y=det.center_y,
                        drone_lat=lat,
                        drone_lon=lon,
                        altitude=alt or self.config.altitude,
                        heading_deg=heading
                    )
                    
                    logger.info(f"  HUMAN at ({target.lat:.6f}, {target.lon:.6f}), "
                               f"distance: {target.distance_m:.1f}m")
                    
                    # Send to ground station
                    if self.gs_client:
                        self.gs_client.send_target(
                            lat=target.lat,
                            lon=target.lon,
                            confidence=det.confidence,
                            class_name=det.class_name,
                            scanner_lat=lat,
                            scanner_lon=lon,
                            scanner_alt=alt or self.config.altitude,
                            distance_m=target.distance_m
                        )
            
            time.sleep(0.1)  # ~10 FPS during scan
        
        return found_human
    
    def abort(self):
        """Abort the mission."""
        logger.warning("MISSION ABORT REQUESTED")
        self._running = False
    
    def _cleanup(self):
        """Clean up resources."""
        if self.detector:
            self.detector.release_camera()
        if self.drone:
            self.drone.disconnect()
        if hasattr(self, 'drone') and hasattr(self.drone, 'stop_sitl'):
            self.drone.stop_sitl()


def parse_corners(corners_str: str) -> List[Tuple[float, float]]:
    """
    Parse corners from command line string.
    
    Formats supported:
    - "lat1,lon1 lat2,lon2 lat3,lon3 lat4,lon4"
    - "lat1,lon1;lat2,lon2;lat3,lon3;lat4,lon4"
    """
    # Split by space or semicolon
    if ';' in corners_str:
        parts = corners_str.split(';')
    else:
        parts = corners_str.split()
    
    if len(parts) != 4:
        raise ValueError("Exactly 4 corners required")
    
    corners = []
    for part in parts:
        lat, lon = part.split(',')
        corners.append((float(lat.strip()), float(lon.strip())))
    
    return corners


def interactive_corner_input() -> List[Tuple[float, float]]:
    """Interactively get 4 corners from user."""
    print("\n" + "=" * 50)
    print("ENTER 4 CORNER COORDINATES")
    print("Enter each as: latitude,longitude")
    print("=" * 50)
    
    corners = []
    labels = ["Bottom-Left (Start)", "Bottom-Right", "Top-Right", "Top-Left"]
    
    for i, label in enumerate(labels):
        while True:
            try:
                inp = input(f"Corner {i+1} ({label}): ").strip()
                lat, lon = inp.split(',')
                corners.append((float(lat.strip()), float(lon.strip())))
                break
            except ValueError:
                print("  Invalid format. Use: latitude,longitude (e.g., 28.6139,77.2090)")
    
    return corners


def main():
    parser = argparse.ArgumentParser(
        description="One-Click Scan Mission for Human Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # With coordinates
  python one_click_mission.py --corners "28.6139,77.2090 28.6145,77.2090 28.6145,77.2100 28.6139,77.2100"
  
  # Interactive mode
  python one_click_mission.py --interactive
  
  # SITL test
  python one_click_mission.py --corners "28.6139,77.2090 28.6145,77.2090 28.6145,77.2100 28.6139,77.2100" --sitl --mock
        """
    )
    
    parser.add_argument("--corners", "-c", 
                        help="4 GPS corners: 'lat1,lon1 lat2,lon2 lat3,lon3 lat4,lon4'")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Enter corners interactively")
    parser.add_argument("--altitude", "-a", type=float, default=15.0,
                        help="Flight altitude in meters (default: 15)")
    parser.add_argument("--scan-time", "-t", type=float, default=3.0,
                        help="Hover time at each waypoint in seconds (default: 3)")
    parser.add_argument("--overlap", type=float, default=20.0,
                        help="Overlap between scan areas in percent (default: 20)")
    parser.add_argument("--speed", type=float, default=5.0,
                        help="Flight speed in m/s (default: 5)")
    parser.add_argument("--connection", default="/dev/serial0",
                        help="Pixhawk connection string")
    parser.add_argument("--model", default="models/model.onnx",
                        help="Path to ONNX model")
    parser.add_argument("--gs-host", default="192.168.1.100",
                        help="Ground station host")
    parser.add_argument("--gs-port", type=int, default=5000,
                        help="Ground station port")
    parser.add_argument("--sitl", action="store_true",
                        help="Use SITL simulator")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock detector (no camera/model)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate pattern only, don't fly")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Get corners
    if args.interactive:
        corners = interactive_corner_input()
    elif args.corners:
        try:
            corners = parse_corners(args.corners)
        except ValueError as e:
            print(f"Error parsing corners: {e}")
            sys.exit(1)
    else:
        print("Error: Either --corners or --interactive required")
        parser.print_help()
        sys.exit(1)
    
    # Create config
    config = ScanMissionConfig(
        corners=corners,
        altitude=args.altitude,
        scan_time=args.scan_time,
        overlap_percent=args.overlap,
        speed=args.speed,
        connection=args.connection,
        model_path=args.model,
        gs_host=args.gs_host,
        gs_port=args.gs_port
    )
    
    # Print mission summary
    print("\n" + "=" * 60)
    print("ONE-CLICK SCAN MISSION")
    print("=" * 60)
    print(f"Corners:")
    for i, c in enumerate(config.corners):
        print(f"  {i+1}. ({c[0]:.6f}, {c[1]:.6f})")
    print(f"Altitude: {config.altitude}m")
    print(f"Scan time per waypoint: {config.scan_time}s")
    print(f"Overlap: {config.overlap_percent}%")
    print(f"Flight speed: {config.speed} m/s")
    if args.sitl:
        print("Mode: SITL SIMULATION")
    if args.mock:
        print("Detector: MOCK (no camera)")
    print("=" * 60)
    
    # Create mission
    mission = OneClickScanMission(config, use_sitl=args.sitl, use_mock=args.mock)
    
    # Setup signal handler for graceful abort
    def signal_handler(sig, frame):
        print("\n\nReceived abort signal...")
        mission.abort()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Setup
    if not mission.setup():
        print("Mission setup failed!")
        sys.exit(1)
    
    # Dry run - just show pattern
    if args.dry_run:
        print("\nDRY RUN - Pattern generated, not flying")
        print(f"Total waypoints: {len(mission.waypoints)}")
        sys.exit(0)
    
    # Confirm before flying
    if not args.sitl:
        print("\n⚠️  READY TO FLY - Press Enter to start mission, Ctrl+C to abort")
        try:
            input()
        except KeyboardInterrupt:
            print("\nAborted")
            sys.exit(0)
    
    # Execute mission
    success = mission.execute()
    
    if success:
        print("\n✅ MISSION COMPLETED SUCCESSFULLY")
    else:
        print("\n❌ MISSION FAILED")
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
