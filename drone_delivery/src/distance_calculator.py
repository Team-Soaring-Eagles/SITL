"""
Distance Calculator Module
--------------------------
Calculate real-world GPS coordinates from camera detections.
Uses Pythagorean pixel-mapping for perpendicular (90°) camera.
"""

import math
import logging
from typing import Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CameraParams:
    """Camera parameters for distance calculation."""
    width: int = 1280          # Image width in pixels
    height: int = 720          # Image height in pixels
    hfov_deg: float = 62.2     # Horizontal field of view in degrees
    vfov_deg: float = 37.4     # Vertical field of view in degrees


@dataclass
class TargetCoordinate:
    """Calculated target GPS coordinate."""
    lat: float
    lon: float
    distance_m: float          # Distance from drone to target
    offset_x_m: float          # Offset in meters (East positive)
    offset_y_m: float          # Offset in meters (North positive)
    pixel_offset_x: int        # Offset from image center in pixels
    pixel_offset_y: int        # Offset from image center in pixels


class DistanceCalculator:
    """
    Calculate GPS coordinates from camera detections.
    
    Algorithm for perpendicular (90°) downward-facing camera:
    
    1. Camera sees ground in a rectangle whose size depends on:
       - Altitude (h)
       - Field of View (FOV)
       
    2. Ground coverage:
       - Ground width = 2 * h * tan(hfov/2)
       - Ground height = 2 * h * tan(vfov/2)
       
    3. Meters per pixel:
       - m_per_px_x = ground_width / image_width
       - m_per_px_y = ground_height / image_height
       
    4. Object offset from center (in pixels):
       - pixel_offset_x = detection_x - (image_width / 2)
       - pixel_offset_y = detection_y - (image_height / 2)
       
    5. Real-world offset (in meters):
       - offset_x_m = pixel_offset_x * m_per_px_x
       - offset_y_m = pixel_offset_y * m_per_px_y
       
    6. Apply heading rotation:
       - Rotate offset by drone heading to get North/East offsets
       
    7. Convert to GPS:
       - Apply offset to drone position
    
    Pythagorean distance:
       - distance = sqrt(offset_x² + offset_y² + altitude²)
    """
    
    def __init__(self, camera_params: Optional[CameraParams] = None):
        """
        Initialize distance calculator.
        
        Args:
            camera_params: Camera parameters (uses defaults if None)
        """
        self.camera = camera_params or CameraParams()
        
        # Image center
        self.cx = self.camera.width / 2
        self.cy = self.camera.height / 2
        
        # Precompute FOV tangents
        self.tan_hfov_half = math.tan(math.radians(self.camera.hfov_deg / 2))
        self.tan_vfov_half = math.tan(math.radians(self.camera.vfov_deg / 2))
        
        # Earth parameters
        self.meters_per_deg_lat = 111320  # Approximately constant
    
    def calculate_ground_coverage(self, altitude: float) -> Tuple[float, float]:
        """
        Calculate ground coverage at given altitude.
        
        Args:
            altitude: Altitude above ground in meters
            
        Returns:
            Tuple of (ground_width_m, ground_height_m)
        """
        ground_width = 2 * altitude * self.tan_hfov_half
        ground_height = 2 * altitude * self.tan_vfov_half
        
        return (ground_width, ground_height)
    
    def calculate_meters_per_pixel(self, altitude: float) -> Tuple[float, float]:
        """
        Calculate meters per pixel at given altitude.
        
        Args:
            altitude: Altitude above ground in meters
            
        Returns:
            Tuple of (meters_per_pixel_x, meters_per_pixel_y)
        """
        ground_width, ground_height = self.calculate_ground_coverage(altitude)
        
        mpp_x = ground_width / self.camera.width
        mpp_y = ground_height / self.camera.height
        
        return (mpp_x, mpp_y)
    
    def pixel_to_ground_offset(
        self,
        pixel_x: int,
        pixel_y: int,
        altitude: float
    ) -> Tuple[float, float]:
        """
        Convert pixel position to ground offset from directly below drone.
        
        Positive X = Right of center (East when heading North)
        Positive Y = Below center (South when heading North)
        
        Args:
            pixel_x: Detection center X in pixels
            pixel_y: Detection center Y in pixels
            altitude: Current altitude AGL in meters
            
        Returns:
            Tuple of (offset_x_m, offset_y_m) in meters
        """
        # Calculate pixel offset from image center
        pixel_offset_x = pixel_x - self.cx
        pixel_offset_y = pixel_y - self.cy
        
        # Calculate meters per pixel at this altitude
        mpp_x, mpp_y = self.calculate_meters_per_pixel(altitude)
        
        # Convert to meters
        offset_x_m = pixel_offset_x * mpp_x
        offset_y_m = pixel_offset_y * mpp_y
        
        return (offset_x_m, offset_y_m)
    
    def apply_heading_rotation(
        self,
        offset_x: float,
        offset_y: float,
        heading_deg: float
    ) -> Tuple[float, float]:
        """
        Rotate camera-frame offset to world-frame (North/East).
        
        Camera frame:
        - +X = Right
        - +Y = Forward (towards camera direction)
        
        World frame:
        - +X = East
        - +Y = North
        
        Args:
            offset_x: X offset in camera frame (right positive)
            offset_y: Y offset in camera frame (down/forward positive)
            heading_deg: Drone heading in degrees (0 = North, 90 = East)
            
        Returns:
            Tuple of (east_offset_m, north_offset_m)
        """
        # Convert heading to radians
        heading_rad = math.radians(heading_deg)
        
        # Note: In image coordinates, +Y is downward (towards "front" of camera)
        # Camera is pointing straight down, so we need to interpret this correctly
        # 
        # When drone heading is North (0°):
        # - Camera +X (right) = World East
        # - Camera +Y (down in image, but in ground plane = forward) = World North
        #
        # For a 90° downward camera, "forward" in image = heading direction
        
        # Rotation matrix to convert from camera frame to world frame
        # We negate offset_y because in image, +Y is down, but we want +Y as forward
        cos_h = math.cos(heading_rad)
        sin_h = math.sin(heading_rad)
        
        # Camera Y is inverted (positive = down in image = forward relative to heading)
        forward_offset = -offset_y  # Forward is negative Y in image
        right_offset = offset_x
        
        # Rotate to world frame
        east_offset = right_offset * cos_h + forward_offset * sin_h
        north_offset = -right_offset * sin_h + forward_offset * cos_h
        
        return (east_offset, north_offset)
    
    def offset_to_gps(
        self,
        drone_lat: float,
        drone_lon: float,
        east_offset_m: float,
        north_offset_m: float
    ) -> Tuple[float, float]:
        """
        Convert meter offsets to GPS coordinates.
        
        Args:
            drone_lat: Drone latitude
            drone_lon: Drone longitude
            east_offset_m: Offset in meters (East positive)
            north_offset_m: Offset in meters (North positive)
            
        Returns:
            Tuple of (target_lat, target_lon)
        """
        # Meters per degree longitude varies with latitude
        meters_per_deg_lon = self.meters_per_deg_lat * math.cos(math.radians(drone_lat))
        
        # Calculate coordinate offsets
        lat_offset = north_offset_m / self.meters_per_deg_lat
        lon_offset = east_offset_m / meters_per_deg_lon
        
        target_lat = drone_lat + lat_offset
        target_lon = drone_lon + lon_offset
        
        return (target_lat, target_lon)
    
    def calculate_target_coordinate(
        self,
        pixel_x: int,
        pixel_y: int,
        drone_lat: float,
        drone_lon: float,
        altitude: float,
        heading_deg: float
    ) -> TargetCoordinate:
        """
        Calculate GPS coordinate of detected object.
        
        This is the main function that combines all steps:
        1. Pixel offset from center
        2. Convert to ground offset (meters)
        3. Rotate by heading
        4. Convert to GPS coordinate
        
        Args:
            pixel_x: Detection center X in pixels
            pixel_y: Detection center Y in pixels
            drone_lat: Current drone latitude
            drone_lon: Current drone longitude
            altitude: Current altitude AGL in meters
            heading_deg: Current drone heading (0 = North)
            
        Returns:
            TargetCoordinate with GPS position and related data
        """
        # Step 1 & 2: Pixel to ground offset (camera frame)
        cam_offset_x, cam_offset_y = self.pixel_to_ground_offset(pixel_x, pixel_y, altitude)
        
        # Step 3: Rotate to world frame
        east_offset, north_offset = self.apply_heading_rotation(
            cam_offset_x, cam_offset_y, heading_deg
        )
        
        # Step 4: Convert to GPS
        target_lat, target_lon = self.offset_to_gps(
            drone_lat, drone_lon, east_offset, north_offset
        )
        
        # Calculate Pythagorean distance
        horizontal_distance = math.sqrt(east_offset**2 + north_offset**2)
        total_distance = math.sqrt(horizontal_distance**2 + altitude**2)
        
        # Pixel offset for reference
        pixel_offset_x = int(pixel_x - self.cx)
        pixel_offset_y = int(pixel_y - self.cy)
        
        logger.info(
            f"Target calculated: ({target_lat:.6f}, {target_lon:.6f}) | "
            f"Offset: E={east_offset:.1f}m, N={north_offset:.1f}m | "
            f"Distance: {total_distance:.1f}m"
        )
        
        return TargetCoordinate(
            lat=target_lat,
            lon=target_lon,
            distance_m=total_distance,
            offset_x_m=east_offset,
            offset_y_m=north_offset,
            pixel_offset_x=pixel_offset_x,
            pixel_offset_y=pixel_offset_y
        )


def test_distance_calculator():
    """Test the distance calculator with example values."""
    calc = DistanceCalculator(CameraParams(
        width=1280,
        height=720,
        hfov_deg=62.2,
        vfov_deg=37.4
    ))
    
    # Test ground coverage at 15m altitude
    width, height = calc.calculate_ground_coverage(15)
    print(f"Ground coverage at 15m: {width:.1f}m x {height:.1f}m")
    
    # Test meters per pixel
    mpp_x, mpp_y = calc.calculate_meters_per_pixel(15)
    print(f"Meters per pixel at 15m: {mpp_x:.4f} x {mpp_y:.4f}")
    
    # Test coordinate calculation
    # Object at center-right of image, drone facing North
    target = calc.calculate_target_coordinate(
        pixel_x=960,      # 3/4 across (right of center)
        pixel_y=360,      # Center vertically
        drone_lat=28.6139,
        drone_lon=77.2090,
        altitude=15.0,
        heading_deg=0     # Facing North
    )
    
    print(f"\nTarget coordinate: ({target.lat:.6f}, {target.lon:.6f})")
    print(f"Offset: E={target.offset_x_m:.1f}m, N={target.offset_y_m:.1f}m")
    print(f"Distance: {target.distance_m:.1f}m")
    
    # Test with heading rotated 90° (East)
    target2 = calc.calculate_target_coordinate(
        pixel_x=960,
        pixel_y=360,
        drone_lat=28.6139,
        drone_lon=77.2090,
        altitude=15.0,
        heading_deg=90    # Facing East
    )
    
    print(f"\nWith 90° heading:")
    print(f"Target coordinate: ({target2.lat:.6f}, {target2.lon:.6f})")
    print(f"Offset: E={target2.offset_x_m:.1f}m, N={target2.offset_y_m:.1f}m")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_distance_calculator()
