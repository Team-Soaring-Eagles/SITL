"""
Drone Controller Module
-----------------------
DroneKit-based interface for Pixhawk flight controller communication.
Handles connection, arming, takeoff, navigation, and telemetry.
"""

import time
import logging
from typing import Optional, Tuple, Callable
from dataclasses import dataclass

# Python 3.10+ compatibility patch for dronekit
import collections.abc
import collections
collections.MutableMapping = collections.abc.MutableMapping
collections.MutableSequence = collections.abc.MutableSequence

from dronekit import connect, VehicleMode, LocationGlobalRelative, Vehicle
from pymavlink import mavutil


logger = logging.getLogger(__name__)


@dataclass
class DroneState:
    """Current state of the drone."""
    lat: float
    lon: float
    alt: float  # Altitude AGL in meters
    heading: float  # Heading in degrees (0-360)
    groundspeed: float  # Ground speed in m/s
    battery_voltage: float
    battery_level: Optional[int]  # Percentage, may be None
    mode: str
    armed: bool
    is_armable: bool


class DroneController:
    """
    Controller for Pixhawk-based drones using DroneKit.
    
    Provides high-level interface for:
    - Connection management
    - Arming and takeoff
    - Waypoint navigation
    - State monitoring
    """
    
    def __init__(self, connection_string: str, baud_rate: int = 57600):
        """
        Initialize drone controller.
        
        Args:
            connection_string: Connection string for Pixhawk
                - Serial: "/dev/serial0" or "/dev/ttyACM0"
                - SITL: "tcp:127.0.0.1:5760"
                - UDP: "udp:127.0.0.1:14550"
            baud_rate: Baud rate for serial connections
        """
        self.connection_string = connection_string
        self.baud_rate = baud_rate
        self.vehicle: Optional[Vehicle] = None
        self._state_callback: Optional[Callable[[DroneState], None]] = None
        
    def connect(self, timeout: int = 30) -> bool:
        """
        Connect to the Pixhawk flight controller.
        
        Args:
            timeout: Connection timeout in seconds
            
        Returns:
            True if connection successful
        """
        try:
            logger.info(f"Connecting to drone at {self.connection_string}...")
            
            self.vehicle = connect(
                self.connection_string,
                baud=self.baud_rate,
                wait_ready=True,
                timeout=timeout
            )
            
            # Log vehicle info
            logger.info(f"Connected to: {self.vehicle.version}")
            logger.info(f"GPS: {self.vehicle.gps_0}")
            logger.info(f"Battery: {self.vehicle.battery}")
            logger.info(f"Mode: {self.vehicle.mode.name}")
            
            return True
            
        except Exception as e:
            logger.error(f"Connection failed: {e}")
            return False
    
    def disconnect(self):
        """Close connection to the drone."""
        if self.vehicle:
            self.vehicle.close()
            self.vehicle = None
            logger.info("Disconnected from drone")
    
    def get_state(self) -> Optional[DroneState]:
        """
        Get current drone state.
        
        Returns:
            DroneState object with current telemetry
        """
        if not self.vehicle:
            return None
            
        loc = self.vehicle.location.global_relative_frame
        
        return DroneState(
            lat=loc.lat if loc.lat else 0.0,
            lon=loc.lon if loc.lon else 0.0,
            alt=loc.alt if loc.alt else 0.0,
            heading=self.vehicle.heading or 0.0,
            groundspeed=self.vehicle.groundspeed or 0.0,
            battery_voltage=self.vehicle.battery.voltage or 0.0,
            battery_level=self.vehicle.battery.level,
            mode=self.vehicle.mode.name,
            armed=self.vehicle.armed,
            is_armable=self.vehicle.is_armable
        )
    
    def get_position(self) -> Tuple[float, float, float]:
        """
        Get current GPS position.
        
        Returns:
            Tuple of (latitude, longitude, altitude_agl)
        """
        state = self.get_state()
        if state:
            return (state.lat, state.lon, state.alt)
        return (0.0, 0.0, 0.0)
    
    def get_heading(self) -> float:
        """Get current heading in degrees (0-360)."""
        if self.vehicle:
            return self.vehicle.heading or 0.0
        return 0.0
    
    def arm_and_takeoff(self, target_altitude: float, timeout: int = 60) -> bool:
        """
        Arm the drone and takeoff to target altitude.
        
        Args:
            target_altitude: Target altitude in meters AGL
            timeout: Maximum time to wait for takeoff
            
        Returns:
            True if takeoff successful
        """
        if not self.vehicle:
            logger.error("Not connected to drone")
            return False
        
        # Pre-arm checks
        logger.info("Waiting for vehicle to be armable...")
        start_time = time.time()
        while not self.vehicle.is_armable:
            if time.time() - start_time > timeout:
                logger.error("Timeout waiting for vehicle to be armable")
                return False
            time.sleep(1)
        
        # Set mode to GUIDED
        logger.info("Setting GUIDED mode...")
        self.vehicle.mode = VehicleMode("GUIDED")
        while self.vehicle.mode.name != "GUIDED":
            if time.time() - start_time > timeout:
                logger.error("Timeout setting GUIDED mode")
                return False
            time.sleep(0.5)
        
        # Arm the vehicle
        logger.info("Arming motors...")
        self.vehicle.armed = True
        while not self.vehicle.armed:
            if time.time() - start_time > timeout:
                logger.error("Timeout arming vehicle")
                return False
            time.sleep(0.5)
        
        # Takeoff
        logger.info(f"Taking off to {target_altitude}m...")
        self.vehicle.simple_takeoff(target_altitude)
        
        # Wait to reach target altitude
        while True:
            current_alt = self.vehicle.location.global_relative_frame.alt
            logger.debug(f"Altitude: {current_alt:.1f}m")
            
            if current_alt >= target_altitude * 0.95:
                logger.info(f"Reached target altitude: {current_alt:.1f}m")
                return True
                
            if time.time() - start_time > timeout:
                logger.error("Timeout during takeoff")
                return False
                
            time.sleep(1)
    
    def goto_position(
        self,
        lat: float,
        lon: float,
        alt: float,
        groundspeed: float = 5.0
    ) -> None:
        """
        Navigate to a GPS position.
        
        Args:
            lat: Target latitude
            lon: Target longitude
            alt: Target altitude AGL in meters
            groundspeed: Target ground speed in m/s
        """
        if not self.vehicle:
            logger.error("Not connected to drone")
            return
            
        target = LocationGlobalRelative(lat, lon, alt)
        self.vehicle.groundspeed = groundspeed
        self.vehicle.simple_goto(target)
        logger.info(f"Navigating to: ({lat:.6f}, {lon:.6f}) at {alt:.1f}m")
    
    def wait_for_waypoint(
        self,
        lat: float,
        lon: float,
        acceptance_radius: float = 2.0,
        timeout: float = 120.0
    ) -> bool:
        """
        Wait until drone reaches waypoint.
        
        Args:
            lat: Target latitude
            lon: Target longitude
            acceptance_radius: How close to get (meters)
            timeout: Maximum wait time
            
        Returns:
            True if waypoint reached
        """
        start_time = time.time()
        
        while True:
            current_lat, current_lon, _ = self.get_position()
            distance = self._haversine_distance(
                current_lat, current_lon, lat, lon
            )
            
            if distance <= acceptance_radius:
                logger.info(f"Waypoint reached (distance: {distance:.1f}m)")
                return True
                
            if time.time() - start_time > timeout:
                logger.warning(f"Waypoint timeout (distance: {distance:.1f}m)")
                return False
                
            time.sleep(0.5)
    
    def set_mode(self, mode: str) -> bool:
        """
        Set flight mode.
        
        Args:
            mode: Mode name (GUIDED, LOITER, RTL, LAND, etc.)
            
        Returns:
            True if mode change successful
        """
        if not self.vehicle:
            return False
            
        self.vehicle.mode = VehicleMode(mode)
        
        # Wait for mode change
        timeout = 10
        start = time.time()
        while self.vehicle.mode.name != mode:
            if time.time() - start > timeout:
                logger.error(f"Failed to set mode to {mode}")
                return False
            time.sleep(0.5)
            
        logger.info(f"Mode changed to: {mode}")
        return True
    
    def land(self) -> bool:
        """
        Land the drone at current position.
        
        Returns:
            True if land command sent
        """
        return self.set_mode("LAND")
    
    def return_to_launch(self) -> bool:
        """
        Return to launch position.
        
        Returns:
            True if RTL mode set
        """
        return self.set_mode("RTL")
    
    def set_state_callback(self, callback: Callable[[DroneState], None]):
        """
        Set callback for state updates.
        
        Args:
            callback: Function to call with DroneState updates
        """
        self._state_callback = callback
        
        if self.vehicle:
            # Add listeners for state changes
            @self.vehicle.on_attribute('location')
            def location_callback(self, attr_name, value):
                if self._state_callback:
                    state = self.get_state()
                    if state:
                        self._state_callback(state)
    
    @staticmethod
    def _haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculate distance between two GPS coordinates in meters.
        Uses Haversine formula.
        """
        import math
        
        R = 6371000  # Earth radius in meters
        
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)
        
        a = (math.sin(delta_phi / 2) ** 2 +
             math.cos(phi1) * math.cos(phi2) *
             math.sin(delta_lambda / 2) ** 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        return R * c


class SITLController(DroneController):
    """
    Extended controller for SITL (Software In The Loop) testing.
    Automatically starts SITL if needed.
    """
    
    def __init__(self, home_lat: float = 28.6139, home_lon: float = 77.2090):
        """
        Initialize SITL controller.
        
        Args:
            home_lat: Home latitude for simulation
            home_lon: Home longitude for simulation
        """
        super().__init__("tcp:127.0.0.1:5760")
        self.home_lat = home_lat
        self.home_lon = home_lon
        self.sitl = None
    
    def start_sitl(self):
        """Start SITL simulator."""
        try:
            from dronekit_sitl import SITL
            
            self.sitl = SITL()
            self.sitl.download('copter', '3.3', verbose=True)
            
            sitl_args = [
                '-I0',
                '--model', 'quad',
                f'--home={self.home_lat},{self.home_lon},0,180'
            ]
            self.sitl.launch(sitl_args, await_ready=True, restart=True)
            
            logger.info("SITL started successfully")
            return True
            
        except ImportError:
            logger.error("dronekit-sitl not installed. Run: pip install dronekit-sitl")
            return False
        except Exception as e:
            logger.error(f"Failed to start SITL: {e}")
            return False
    
    def stop_sitl(self):
        """Stop SITL simulator."""
        if self.sitl:
            self.sitl.stop()
            self.sitl = None
            logger.info("SITL stopped")
