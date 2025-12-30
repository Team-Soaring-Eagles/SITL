"""
Flight Patterns Module
----------------------
Generate flight patterns for survey missions.
Primary pattern: Lawnmower (boustrophedon) for area coverage.
"""

import math
import logging
from typing import List, Tuple
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass
class Waypoint:
    """A GPS waypoint."""
    lat: float
    lon: float
    alt: float
    index: int = 0


@dataclass 
class SurveyArea:
    """Define a survey area with 4 corners."""
    corners: List[Tuple[float, float]]  # List of (lat, lon) tuples
    
    def __post_init__(self):
        if len(self.corners) != 4:
            raise ValueError("Survey area must have exactly 4 corners")


class FlightPatternGenerator:
    """
    Generate flight patterns for drone survey missions.
    """
    
    def __init__(self):
        self.earth_radius = 6371000  # meters
    
    def generate_lawnmower_pattern(
        self,
        corners: List[Tuple[float, float]],
        altitude: float,
        lane_spacing: float,
        start_corner: int = 0
    ) -> List[Waypoint]:
        """
        Generate a lawnmower (boustrophedon) survey pattern.
        
        The pattern sweeps back and forth across the area like mowing a lawn:
        
            Start ────────────────────► 
                                        │
            ◄────────────────────────── │
            │                            
            │ ──────────────────────────►
                                        │
            ◄────────────────────────── │
                                      End
        
        Args:
            corners: List of 4 (lat, lon) tuples defining the survey area
                     Should be in order (clockwise or counter-clockwise)
            altitude: Flight altitude in meters AGL
            lane_spacing: Distance between lanes in meters
            start_corner: Which corner to start from (0-3)
            
        Returns:
            List of Waypoint objects defining the flight path
        """
        if len(corners) != 4:
            raise ValueError("Exactly 4 corners required")
        
        # Reorder corners starting from start_corner
        ordered_corners = corners[start_corner:] + corners[:start_corner]
        
        # Get the bounding edges
        # Edge 0-1 and Edge 3-2 are the "long" edges we sweep along
        # Edge 0-3 and Edge 1-2 are the "short" edges (lane boundaries)
        
        p0 = ordered_corners[0]
        p1 = ordered_corners[1]
        p2 = ordered_corners[2]
        p3 = ordered_corners[3]
        
        # Calculate the length of edge 0-3 (the sweep distance)
        sweep_distance = self._haversine_distance(p0[0], p0[1], p3[0], p3[1])
        
        # Calculate number of lanes
        num_lanes = max(1, int(math.ceil(sweep_distance / lane_spacing)))
        
        logger.info(f"Generating lawnmower pattern: {num_lanes} lanes, {lane_spacing}m spacing")
        
        waypoints = []
        wp_index = 0
        
        for lane in range(num_lanes + 1):
            # Calculate interpolation factor along edge 0-3 and 1-2
            t = lane / num_lanes if num_lanes > 0 else 0
            
            # Interpolate points along both edges
            # Left edge: 0 -> 3
            left_lat = p0[0] + t * (p3[0] - p0[0])
            left_lon = p0[1] + t * (p3[1] - p0[1])
            
            # Right edge: 1 -> 2
            right_lat = p1[0] + t * (p2[0] - p1[0])
            right_lon = p1[1] + t * (p2[1] - p1[1])
            
            if lane % 2 == 0:
                # Left to right
                waypoints.append(Waypoint(left_lat, left_lon, altitude, wp_index))
                wp_index += 1
                waypoints.append(Waypoint(right_lat, right_lon, altitude, wp_index))
                wp_index += 1
            else:
                # Right to left
                waypoints.append(Waypoint(right_lat, right_lon, altitude, wp_index))
                wp_index += 1
                waypoints.append(Waypoint(left_lat, left_lon, altitude, wp_index))
                wp_index += 1
        
        logger.info(f"Generated {len(waypoints)} waypoints")
        return waypoints
    
    def generate_scan_grid_pattern(
        self,
        corners: List[Tuple[float, float]],
        altitude: float,
        camera_hfov_deg: float = 62.2,
        camera_vfov_deg: float = 37.4,
        overlap_percent: float = 20.0,
        start_corner: int = 0
    ) -> List[Waypoint]:
        """
        Generate a grid pattern optimized for stop-and-scan coverage.
        
        Unlike continuous lawnmower, this creates discrete scan points where
        the drone hovers to scan for objects. Points are spaced to ensure
        full ground coverage with configurable overlap.
        
        Coverage calculation:
        - At altitude h, camera sees ground rectangle:
          width = 2 * h * tan(hfov/2)
          height = 2 * h * tan(vfov/2)
        - Spacing = coverage * (1 - overlap/100)
        
        Pattern:
            ●───●───●───●
            │           │
            ●───●───●───●
            │           │
            ●───●───●───●
            
        Args:
            corners: List of 4 (lat, lon) tuples defining the survey area
            altitude: Flight altitude in meters AGL
            camera_hfov_deg: Camera horizontal field of view in degrees
            camera_vfov_deg: Camera vertical field of view in degrees
            overlap_percent: Overlap between scan areas (20% = 20% overlap)
            start_corner: Which corner to start from (0-3)
            
        Returns:
            List of Waypoint objects at discrete scan positions
        """
        if len(corners) != 4:
            raise ValueError("Exactly 4 corners required")
        
        # Calculate ground coverage at altitude
        hfov_rad = math.radians(camera_hfov_deg)
        vfov_rad = math.radians(camera_vfov_deg)
        
        ground_width = 2 * altitude * math.tan(hfov_rad / 2)  # East-West coverage
        ground_height = 2 * altitude * math.tan(vfov_rad / 2)  # North-South coverage
        
        # Calculate spacing with overlap
        overlap_factor = 1 - (overlap_percent / 100.0)
        spacing_x = ground_width * overlap_factor   # Spacing along lanes
        spacing_y = ground_height * overlap_factor  # Spacing between lanes
        
        logger.info(f"Scan grid: coverage {ground_width:.1f}x{ground_height:.1f}m, "
                   f"spacing {spacing_x:.1f}x{spacing_y:.1f}m")
        
        # Reorder corners starting from start_corner
        ordered_corners = corners[start_corner:] + corners[:start_corner]
        
        p0 = ordered_corners[0]  # Start corner
        p1 = ordered_corners[1]  # End of first edge (defines lane direction)
        p2 = ordered_corners[2]  # Opposite corner
        p3 = ordered_corners[3]  # End of perpendicular edge
        
        # Calculate edge lengths
        lane_length = self._haversine_distance(p0[0], p0[1], p1[0], p1[1])
        sweep_length = self._haversine_distance(p0[0], p0[1], p3[0], p3[1])
        
        # Calculate number of scan points
        num_points_per_lane = max(1, int(math.ceil(lane_length / spacing_x)) + 1)
        num_lanes = max(1, int(math.ceil(sweep_length / spacing_y)) + 1)
        
        logger.info(f"Scan grid: {num_lanes} lanes x {num_points_per_lane} points = "
                   f"{num_lanes * num_points_per_lane} total scan points")
        
        waypoints = []
        wp_index = 0
        
        for lane in range(num_lanes):
            # Interpolation factor for lane position (0 to 1 along sweep edge)
            lane_t = lane / (num_lanes - 1) if num_lanes > 1 else 0
            
            # Calculate lane start and end points
            lane_start_lat = p0[0] + lane_t * (p3[0] - p0[0])
            lane_start_lon = p0[1] + lane_t * (p3[1] - p0[1])
            lane_end_lat = p1[0] + lane_t * (p2[0] - p1[0])
            lane_end_lon = p1[1] + lane_t * (p2[1] - p1[1])
            
            # Generate points along this lane
            for point in range(num_points_per_lane):
                # Interpolation factor for point position (0 to 1 along lane)
                point_t = point / (num_points_per_lane - 1) if num_points_per_lane > 1 else 0
                
                # Alternate direction for boustrophedon pattern
                if lane % 2 == 1:
                    point_t = 1 - point_t
                
                # Calculate point position
                lat = lane_start_lat + point_t * (lane_end_lat - lane_start_lat)
                lon = lane_start_lon + point_t * (lane_end_lon - lane_start_lon)
                
                waypoints.append(Waypoint(lat, lon, altitude, wp_index))
                wp_index += 1
        
        logger.info(f"Generated {len(waypoints)} scan waypoints")
        return waypoints

    
    def generate_spiral_pattern(
        self,
        center: Tuple[float, float],
        max_radius: float,
        altitude: float,
        spacing: float,
        turns: int = 5
    ) -> List[Waypoint]:
        """
        Generate an inward spiral pattern.
        
        Args:
            center: Center point (lat, lon)
            max_radius: Maximum radius in meters
            altitude: Flight altitude in meters
            spacing: Distance between spiral turns in meters
            turns: Number of spiral turns
            
        Returns:
            List of Waypoint objects
        """
        waypoints = []
        points_per_turn = 36  # 10 degree increments
        total_points = turns * points_per_turn
        
        for i in range(total_points):
            progress = i / total_points
            radius = max_radius * (1 - progress)
            angle = 2 * math.pi * (i / points_per_turn)
            
            # Calculate offset in meters
            dx = radius * math.cos(angle)
            dy = radius * math.sin(angle)
            
            # Convert to lat/lon offset
            lat, lon = self._offset_position(center[0], center[1], dx, dy)
            
            waypoints.append(Waypoint(lat, lon, altitude, i))
        
        return waypoints
    
    def calculate_pattern_stats(self, waypoints: List[Waypoint]) -> dict:
        """
        Calculate statistics for a waypoint pattern.
        
        Args:
            waypoints: List of waypoints
            
        Returns:
            Dict with total_distance, num_waypoints, estimated_time
        """
        if len(waypoints) < 2:
            return {"total_distance": 0, "num_waypoints": len(waypoints), "estimated_time": 0}
        
        total_distance = 0
        for i in range(1, len(waypoints)):
            distance = self._haversine_distance(
                waypoints[i-1].lat, waypoints[i-1].lon,
                waypoints[i].lat, waypoints[i].lon
            )
            total_distance += distance
        
        # Estimate time at 5 m/s
        estimated_time = total_distance / 5.0
        
        return {
            "total_distance": total_distance,
            "num_waypoints": len(waypoints),
            "estimated_time": estimated_time
        }
    
    def _haversine_distance(
        self,
        lat1: float, lon1: float,
        lat2: float, lon2: float
    ) -> float:
        """Calculate distance between two GPS points in meters."""
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)
        
        a = (math.sin(delta_phi / 2) ** 2 +
             math.cos(phi1) * math.cos(phi2) *
             math.sin(delta_lambda / 2) ** 2)
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        return self.earth_radius * c
    
    def _offset_position(
        self,
        lat: float, lon: float,
        offset_east: float, offset_north: float
    ) -> Tuple[float, float]:
        """
        Calculate new GPS position given meter offsets.
        
        Args:
            lat: Starting latitude
            lon: Starting longitude
            offset_east: Offset in meters (positive = east)
            offset_north: Offset in meters (positive = north)
            
        Returns:
            Tuple of (new_lat, new_lon)
        """
        # Approximate meters per degree at this latitude
        meters_per_deg_lat = 111320
        meters_per_deg_lon = 111320 * math.cos(math.radians(lat))
        
        new_lat = lat + (offset_north / meters_per_deg_lat)
        new_lon = lon + (offset_east / meters_per_deg_lon)
        
        return (new_lat, new_lon)


def visualize_pattern(waypoints: List[Waypoint]) -> str:
    """
    Create a simple ASCII visualization of the waypoint pattern.
    
    Args:
        waypoints: List of waypoints
        
    Returns:
        ASCII art representation
    """
    if not waypoints:
        return "No waypoints"
    
    # Get bounds
    min_lat = min(wp.lat for wp in waypoints)
    max_lat = max(wp.lat for wp in waypoints)
    min_lon = min(wp.lon for wp in waypoints)
    max_lon = max(wp.lon for wp in waypoints)
    
    # Create grid
    width = 60
    height = 20
    grid = [[' ' for _ in range(width)] for _ in range(height)]
    
    # Avoid division by zero
    lat_range = max_lat - min_lat if max_lat != min_lat else 0.0001
    lon_range = max_lon - min_lon if max_lon != min_lon else 0.0001
    
    # Plot waypoints
    for i, wp in enumerate(waypoints):
        x = int((wp.lon - min_lon) / lon_range * (width - 1))
        y = int((max_lat - wp.lat) / lat_range * (height - 1))
        x = max(0, min(width - 1, x))
        y = max(0, min(height - 1, y))
        
        if i == 0:
            grid[y][x] = 'S'  # Start
        elif i == len(waypoints) - 1:
            grid[y][x] = 'E'  # End
        else:
            grid[y][x] = '*'
    
    # Convert to string
    lines = ['─' * (width + 2)]
    for row in grid:
        lines.append('│' + ''.join(row) + '│')
    lines.append('─' * (width + 2))
    lines.append(f"S=Start, E=End, *=Waypoint ({len(waypoints)} total)")
    
    return '\n'.join(lines)
