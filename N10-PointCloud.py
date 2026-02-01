#!/usr/bin/env python
# -*- coding:UTF-8 -*-
"""
LIDAR Point Cloud Mapper
Captures LIDAR data and creates a real-time point cloud visualization
"""
from __future__ import print_function
import serial
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from collections import deque
import math


class LidarPointCloud:
    def __init__(
        self,
        port="/dev/ttyACM0",
        baudrate=230400,
        max_points=10000,
        enable_filters=True,
        min_distance=100,
        max_distance=10000,
        min_intensity=10,
        radius_filter_radius=200,
        radius_filter_min_neighbors=2,
        statistical_filter_k=20,
        statistical_filter_std_ratio=2.0,
        enable_wall_detection=False,
        wall_min_points=10,
        wall_distance_threshold=50,
        wall_min_length=500,
        ransac_iterations=100,
    ):
        """
        Initialize the LIDAR point cloud mapper

        Args:
            port: Serial port for LIDAR
            baudrate: Communication speed
            max_points: Maximum number of points to keep in memory
            enable_filters: Enable noise filtering
            min_distance: Minimum valid distance (mm)
            max_distance: Maximum valid distance (mm)
            min_intensity: Minimum intensity threshold (0-255)
            radius_filter_radius: Radius for neighbor search (mm)
            radius_filter_min_neighbors: Minimum neighbors within radius
            statistical_filter_k: Number of neighbors for statistical analysis
            statistical_filter_std_ratio: Standard deviation multiplier for outlier detection
            enable_wall_detection: Enable wall recognition
            wall_min_points: Minimum points to consider a wall
            wall_distance_threshold: Max distance from point to line (mm)
            wall_min_length: Minimum wall length to display (mm)
            ransac_iterations: RANSAC iterations for line fitting
        """
        self.ser = serial.Serial(port, baudrate, timeout=5)
        self.points = deque(maxlen=max_points)  # Store (x, y, intensity) tuples
        self.current_scan = []  # Current 360-degree scan
        self.last_angle = 0

        # Noise filtering parameters
        self.enable_filters = enable_filters
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.min_intensity = min_intensity
        self.radius_filter_radius = radius_filter_radius
        self.radius_filter_min_neighbors = radius_filter_min_neighbors
        self.statistical_filter_k = statistical_filter_k
        self.statistical_filter_std_ratio = statistical_filter_std_ratio

        # Wall detection parameters
        self.enable_wall_detection = enable_wall_detection
        self.wall_min_points = wall_min_points
        self.wall_distance_threshold = wall_distance_threshold
        self.wall_min_length = wall_min_length
        self.ransac_iterations = ransac_iterations
        self.detected_walls = []

        # Setup the plot
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.scatter = self.ax.scatter([], [], c=[], s=1, cmap="hot", vmin=0, vmax=255)
        self.wall_lines = []  # Store wall line artists
        self.ax.set_xlim(-5000, 5000)  # mm
        self.ax.set_ylim(-5000, 5000)  # mm
        self.ax.set_xlabel("X (mm)")
        self.ax.set_ylabel("Y (mm)")
        self.ax.set_title(
            "LIDAR Point Cloud Map"
            + (" - Wall Detection" if enable_wall_detection else "")
        )
        self.ax.grid(True, alpha=0.3)
        self.ax.set_aspect("equal")

        # Add colorbar
        cbar = plt.colorbar(self.scatter, ax=self.ax)
        cbar.set_label("Intensity")

    def parse_data(self, data):
        """Parse LIDAR data packet"""
        speed = data[0] * 256 + data[1]
        start_angle = (data[2] * 256 + data[3]) / 100.0
        distances_and_intensities = []

        for x in range(4, 50, 3):
            distance = data[x] * 256 + data[x + 1]
            intensity = data[x + 2]
            distances_and_intensities.append((distance, intensity))

        end_angle = (data[52] * 256 + data[53]) / 100.0

        return speed, start_angle, distances_and_intensities, end_angle

    def process_scan(self, start_angle, distances_and_intensities, end_angle):
        """
        Convert polar coordinates to Cartesian and add to point cloud

        Args:
            start_angle: Starting angle in degrees
            distances_and_intensities: List of (distance, intensity) tuples
            end_angle: Ending angle in degrees
        """
        # Calculate angle increment
        num_points = len(distances_and_intensities)
        if num_points > 1:
            angle_increment = (end_angle - start_angle) / (num_points - 1)
        else:
            angle_increment = 0

        # Convert each point to Cartesian coordinates
        for i, (distance, intensity) in enumerate(distances_and_intensities):
            # Basic range and intensity filtering
            if self.enable_filters:
                if distance < self.min_distance or distance > self.max_distance:
                    continue
                if intensity < self.min_intensity:
                    continue
            else:
                # Minimal filtering even when filters disabled
                if distance < 100 or distance > 10000:
                    continue

            # Calculate angle for this point
            angle_deg = start_angle + (i * angle_increment)
            angle_rad = math.radians(angle_deg)

            # Convert polar to Cartesian (LIDAR frame: 0° = forward/right)
            x = distance * math.cos(angle_rad)
            y = distance * math.sin(angle_rad)

            # Add point to collection
            self.points.append((x, y, intensity))
            self.current_scan.append((x, y, intensity))

        # Detect full rotation (360° scan complete)
        if self.last_angle - start_angle > 100:
            initial_count = len(self.current_scan)

            # Apply advanced filters on complete scan
            if self.enable_filters and initial_count > 0:
                self.current_scan = self.apply_advanced_filters(self.current_scan)
                filtered_count = len(self.current_scan)
                print(
                    f"Full scan complete: {initial_count} points -> {filtered_count} after filtering ({initial_count - filtered_count} removed)"
                )
            else:
                print(f"Full scan complete: {initial_count} points")

            # Detect walls if enabled
            if self.enable_wall_detection and len(self.current_scan) > 0:
                self.detect_walls()

            # Clear old points and keep only the current scan
            self.points.clear()
            self.points.extend(self.current_scan)
            self.current_scan = []

        self.last_angle = start_angle

    def update_plot(self, frame):
        """Update the matplotlib plot (called by animation)"""
        # Read and process LIDAR data
        try:
            data = self.ser.read(1)
            if len(data) > 0 and data[0] == 0xA5:
                data = self.ser.read(1)
                if len(data) > 0 and data[0] == 0x5A:
                    data = self.ser.read(1)
                    if len(data) > 0 and data[0] == 0x3A:
                        data = self.ser.read(55)

                        if len(data) == 55:
                            speed, start_angle, distances_and_intensities, end_angle = (
                                self.parse_data(data)
                            )
                            self.process_scan(
                                start_angle, distances_and_intensities, end_angle
                            )
        except Exception as e:
            print(f"Error: {e}")

        # Update scatter plot with accumulated points
        if len(self.points) > 0:
            points_array = np.array(self.points)
            x = points_array[:, 0]
            y = points_array[:, 1]
            intensities = points_array[:, 2]

            self.scatter.set_offsets(np.c_[x, y])
            self.scatter.set_array(intensities)

            # Update wall visualizations
            for line in self.wall_lines:
                line.remove()
            self.wall_lines.clear()

            if self.enable_wall_detection and len(self.detected_walls) > 0:
                for wall in self.detected_walls:
                    x1, y1, x2, y2 = wall
                    (line,) = self.ax.plot(
                        [x1, x2], [y1, y2], "g-", linewidth=3, alpha=0.8, label="Wall"
                    )
                    self.wall_lines.append(line)

        # Return artists for blitting (when blit=True)
        if self.enable_wall_detection:
            return [self.scatter] + self.wall_lines
        else:
            return (self.scatter,)

    def apply_advanced_filters(self, scan_points):
        """
        Apply advanced noise filtering to a complete scan

        Args:
            scan_points: List of (x, y, intensity) tuples

        Returns:
            Filtered list of points
        """
        if len(scan_points) < 10:
            return scan_points

        points_array = np.array(scan_points)

        # Apply statistical outlier removal
        filtered_points = self.statistical_outlier_removal(points_array)

        # Apply radius outlier removal
        if len(filtered_points) > 0:
            filtered_points = self.radius_outlier_removal(filtered_points)

        return filtered_points.tolist() if len(filtered_points) > 0 else []

    def statistical_outlier_removal(self, points_array):
        """
        Remove statistical outliers based on distance to k-nearest neighbors

        Args:
            points_array: Numpy array of shape (N, 3) with (x, y, intensity)

        Returns:
            Filtered numpy array
        """
        if len(points_array) < self.statistical_filter_k:
            return points_array

        xy_coords = points_array[:, :2]  # Just x, y coordinates
        n_points = len(xy_coords)

        # Calculate mean distance to k-nearest neighbors for each point
        mean_distances = []
        for i in range(n_points):
            # Calculate distances to all other points
            distances = np.sqrt(np.sum((xy_coords - xy_coords[i]) ** 2, axis=1))
            # Sort and get k+1 nearest (including self)
            k_nearest_distances = np.sort(distances)[
                1 : min(self.statistical_filter_k + 1, n_points)
            ]
            mean_distances.append(np.mean(k_nearest_distances))

        mean_distances = np.array(mean_distances)

        # Calculate global mean and standard deviation
        global_mean = np.mean(mean_distances)
        global_std = np.std(mean_distances)

        # Filter points beyond threshold
        threshold = global_mean + self.statistical_filter_std_ratio * global_std
        mask = mean_distances < threshold

        return points_array[mask]

    def radius_outlier_removal(self, points_array):
        """
        Remove isolated points that have few neighbors within a radius

        Args:
            points_array: Numpy array of shape (N, 3) with (x, y, intensity)

        Returns:
            Filtered numpy array
        """
        if len(points_array) < self.radius_filter_min_neighbors:
            return points_array

        xy_coords = points_array[:, :2]  # Just x, y coordinates
        n_points = len(xy_coords)

        # Count neighbors within radius for each point
        keep_mask = np.zeros(n_points, dtype=bool)
        for i in range(n_points):
            # Calculate distances to all other points
            distances = np.sqrt(np.sum((xy_coords - xy_coords[i]) ** 2, axis=1))
            # Count points within radius (excluding self)
            neighbor_count = np.sum(
                (distances > 0) & (distances < self.radius_filter_radius)
            )
            keep_mask[i] = neighbor_count >= self.radius_filter_min_neighbors

        return points_array[keep_mask]

    def detect_walls(self):
        """
        Detect walls using RANSAC line fitting algorithm
        """
        if len(self.current_scan) < self.wall_min_points:
            self.detected_walls = []
            return

        points_array = np.array(self.current_scan)
        xy_coords = points_array[:, :2].copy()

        walls = []
        remaining_points = list(range(len(xy_coords)))

        # Iteratively find walls using RANSAC
        while len(remaining_points) >= self.wall_min_points:
            # Get subset of remaining points
            subset_coords = xy_coords[remaining_points]

            # Run RANSAC to find best line
            best_line, inliers = self.ransac_line_fitting(subset_coords)

            if best_line is None or len(inliers) < self.wall_min_points:
                break

            # Get inlier points in original coordinate system
            inlier_coords = subset_coords[inliers]

            # Calculate wall endpoints
            wall_segment = self.get_wall_endpoints(inlier_coords)

            if wall_segment is not None:
                x1, y1, x2, y2 = wall_segment
                wall_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

                # Only keep walls longer than minimum length
                if wall_length >= self.wall_min_length:
                    walls.append(wall_segment)

            # Remove inliers from remaining points
            inlier_indices = [remaining_points[i] for i in inliers]
            remaining_points = [p for p in remaining_points if p not in inlier_indices]

        self.detected_walls = walls
        print(f"Wall detection: {len(walls)} walls found")

    def ransac_line_fitting(self, points):
        """
        RANSAC algorithm to fit a line to points

        Args:
            points: Numpy array of shape (N, 2) with (x, y) coordinates

        Returns:
            best_line: (a, b, c) coefficients of line ax + by + c = 0
            best_inliers: Indices of inlier points
        """
        if len(points) < 2:
            return None, []

        best_inliers = []
        best_line = None

        for _ in range(self.ransac_iterations):
            # Randomly sample 2 points
            indices = np.random.choice(len(points), 2, replace=False)
            p1, p2 = points[indices]

            # Calculate line coefficients: ax + by + c = 0
            # From two points: (y2-y1)x - (x2-x1)y + (x2-x1)y1 - (y2-y1)x1 = 0
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]

            # Skip if points are too close
            if np.sqrt(dx**2 + dy**2) < 10:
                continue

            a = dy
            b = -dx
            c = dx * p1[1] - dy * p1[0]

            # Normalize
            norm = np.sqrt(a**2 + b**2)
            a, b, c = a / norm, b / norm, c / norm

            # Calculate distance from all points to line
            distances = np.abs(a * points[:, 0] + b * points[:, 1] + c)

            # Find inliers
            inliers = np.where(distances < self.wall_distance_threshold)[0]

            # Update best model if more inliers
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_line = (a, b, c)

        return best_line, best_inliers

    def get_wall_endpoints(self, points):
        """
        Calculate wall endpoints from inlier points

        Args:
            points: Numpy array of inlier points

        Returns:
            (x1, y1, x2, y2) wall segment endpoints
        """
        if len(points) < 2:
            return None

        # Project points onto principal component (wall direction)
        mean = np.mean(points, axis=0)
        centered = points - mean

        # Calculate covariance and eigenvectors
        cov = np.cov(centered.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov)

        # Principal direction (largest eigenvalue)
        principal_idx = np.argmax(eigenvalues)
        principal_dir = eigenvectors[:, principal_idx]

        # Project points onto principal direction
        projections = np.dot(centered, principal_dir)

        # Find extreme points
        min_idx = np.argmin(projections)
        max_idx = np.argmax(projections)

        # Wall endpoints
        p1 = points[min_idx]
        p2 = points[max_idx]

        return (p1[0], p1[1], p2[0], p2[1])

    def run(self):
        """Start the real-time visualization"""
        print("Starting LIDAR point cloud mapping...")
        print("Press Ctrl+C to stop and save the map")

        # Create animation
        # Disable blit if wall detection is enabled for proper rendering
        use_blit = not self.enable_wall_detection
        anim = FuncAnimation(
            self.fig,
            self.update_plot,
            interval=1,
            blit=use_blit,
            cache_frame_data=False,
        )

        try:
            plt.show()
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.save_point_cloud()
            self.ser.close()

    def save_point_cloud(self, filename="lidar_pointcloud.txt"):
        """Save the point cloud to a text file"""
        if len(self.points) > 0:
            points_array = np.array(self.points)
            np.savetxt(
                filename, points_array, fmt="%.2f", header="X Y Intensity", comments=""
            )
            print(f"Point cloud saved to {filename} ({len(self.points)} points)")

            # Also save as numpy binary for faster loading
            np.save(filename.replace(".txt", ".npy"), points_array)
            print(f"Binary format saved to {filename.replace('.txt', '.npy')}")

    def load_point_cloud(self, filename="lidar_pointcloud.npy"):
        """Load a previously saved point cloud"""
        try:
            points_array = np.load(filename)
            self.points = deque(points_array.tolist(), maxlen=self.points.maxlen)
            print(f"Loaded {len(self.points)} points from {filename}")
        except FileNotFoundError:
            print(f"File {filename} not found")


if __name__ == "__main__":
    # Create and run the point cloud mapper with noise filtering and wall detection
    mapper = LidarPointCloud(
        port="/dev/ttyACM0",
        baudrate=230400,
        max_points=50000,
        enable_filters=True,  # Enable noise filtering
        min_distance=150,  # Minimum valid distance (mm)
        max_distance=8000,  # Maximum valid distance (mm)
        min_intensity=15,  # Minimum intensity threshold
        radius_filter_radius=200,  # Radius for neighbor search (mm)
        radius_filter_min_neighbors=2,  # Minimum neighbors within radius
        statistical_filter_k=20,  # Neighbors for statistical analysis
        statistical_filter_std_ratio=2.0,  # Std dev multiplier for outliers
        enable_wall_detection=True,  # Enable wall recognition
        wall_min_points=50,  # Minimum points to form a wall
        wall_distance_threshold=50,  # Max distance from point to line (mm)
        wall_min_length=500,  # Minimum wall length to display (mm)
        ransac_iterations=100,  # RANSAC iterations for line fitting
    )
    mapper.run()
