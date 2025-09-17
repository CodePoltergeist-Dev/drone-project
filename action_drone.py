import numpy as np
import matplotlib.pyplot as plt
import heapq
import torch
import cv2
import os
import math

# --- Step 1: Basic A* Grid Implementation (Now with Optimizations) ---

class Node:
    """
    A node class for A* Pathfinding.
    'g' is the cost from the start node, 'h' is the heuristic (estimated cost) to the end node.
    'f' is the total cost (g + h).
    """
    def __init__(self, parent=None, position=None):
        self.parent = parent
        self.position = position

        self.g = 0
        self.h = 0
        self.f = 0

    def __eq__(self, other):
        return self.position == other.position

    def __lt__(self, other):
        return self.f < other.f

    def __gt__(self, other):
        return self.f > other.f

def astar(grid, start, end):
    """
    Returns a list of tuples as a path from the given start to the given end in the given grid.
    Includes cost for diagonal movement.
    """
    start_node = Node(None, start)
    end_node = Node(None, end)
    open_list = []
    closed_list = set()
    heapq.heappush(open_list, (start_node.f, start_node))

    while len(open_list) > 0:
        current_node = heapq.heappop(open_list)[1]
        closed_list.add(current_node.position)

        if current_node == end_node:
            path = []
            current = current_node
            while current is not None:
                path.append(current.position)
                current = current.parent
            return path[::-1]

        children = []
        # Adjacent squares (now with diagonal vs. straight distinction)
        for move in [(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            node_position = (current_node.position[0] + move[0], current_node.position[1] + move[1])

            if not (0 <= node_position[0] < grid.shape[0] and 0 <= node_position[1] < grid.shape[1]):
                continue
            if grid[node_position[0]][node_position[1]] != 0:
                continue
            if node_position in closed_list:
                continue

            new_node = Node(current_node, node_position)

            # --- OPTIMIZATION: Add cost for movement ---
            # Cost is 1 for straight moves, sqrt(2) for diagonal moves
            move_cost = 1 if move[0] == 0 or move[1] == 0 else math.sqrt(2)
            new_node.g = current_node.g + move_cost
            new_node.h = math.sqrt((node_position[0] - end_node.position[0])**2 + (node_position[1] - end_node.position[1])**2)
            new_node.f = new_node.g + new_node.h
            
            # Check if child is already in open list with a lower 'g' value
            if any(open_node[1].position == new_node.position and new_node.g >= open_node[1].g for open_node in open_list):
                continue

            heapq.heappush(open_list, (new_node.f, new_node))

    return None # Path not found

# --- Step 2: YOLOv5 Object Detection ---

def detect_obstacles(image_path):
    """
    Loads the YOLOv5 model, runs it on an image, and returns the detections.
    """
    print("Loading YOLOv5 model... (This may take a moment on first run)")
    try:
        model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)
    except Exception as e:
        print(f"Error loading YOLOv5 model: {e}")
        return None, None

    if not os.path.exists(image_path):
        print(f"Error: Image not found at '{image_path}'")
        return None, None

    img = cv2.imread(image_path)
    print("Running object detection...")
    results = model(img)
    return img, results.pandas().xyxy[0]

# --- Step 3: Create Occupancy Grid (New Implementation) ---

def create_occupancy_grid(image, detections, scale_factor, buffer_pixels=15):
    """
    Creates a down-scaled grid map from detections, adding a safety buffer.
    :param image: The original image to get dimensions from.
    :param detections: The pandas DataFrame of detected objects from YOLO.
    :param scale_factor: How much to down-scale the grid (e.g., 10 means 1/10th size).
    :param buffer_pixels: The number of pixels to inflate each obstacle by.
    :return: A 2D numpy array (down-scaled occupancy grid).
    """
    height, width, _ = image.shape
    
    # --- CHANGE: Calculate scaled dimensions ---
    scaled_height = height // scale_factor
    scaled_width = width // scale_factor
    
    # Create the smaller grid
    grid = np.zeros((scaled_height, scaled_width))

    print(f"Creating a {scaled_width}x{scaled_height} occupancy grid with a {buffer_pixels}px safety buffer...")
    if detections is not None:
        for _, row in detections.iterrows():
            # Get original coordinates and apply the buffer
            x1 = max(0, int(row['xmin']) - buffer_pixels)
            y1 = max(0, int(row['ymin']) - buffer_pixels)
            x2 = min(width, int(row['xmax']) + buffer_pixels)
            y2 = min(height, int(row['ymax']) + buffer_pixels)

            # --- CHANGE: Convert to scaled coordinates ---
            scaled_x1 = x1 // scale_factor
            scaled_y1 = y1 // scale_factor
            scaled_x2 = x2 // scale_factor
            scaled_y2 = y2 // scale_factor

            # Mark the buffered area on the scaled-down grid
            grid[scaled_y1:scaled_y2, scaled_x1:scaled_x2] = 1
            
    return grid

if __name__ == '__main__':
    image_file = 'test_people.png'
    
    # --- NEW: Control parameter for grid resolution ---
    # Higher value = lower resolution grid = MUCH faster pathfinding.
    # Try values between 10 and 20.
    GRID_SCALE_FACTOR = 10

    # 1. PERCEIVE: Detect objects in the image
    image, detections = detect_obstacles(image_file)

    if image is not None and detections is not None:
        # 2. MAP: Create the SCALED-DOWN occupancy grid
        occupancy_grid = create_occupancy_grid(image, detections, GRID_SCALE_FACTOR, buffer_pixels=20)
        
        # --- CHANGE: Define start/end points and scale them down ---
        start_point_full = (50, 50) # Start point on original image
        end_point_full = (image.shape[0] - 50, image.shape[1] - 50) # End point on original image

        start_point_scaled = (start_point_full[0] // GRID_SCALE_FACTOR, start_point_full[1] // GRID_SCALE_FACTOR)
        end_point_scaled = (end_point_full[0] // GRID_SCALE_FACTOR, end_point_full[1] // GRID_SCALE_FACTOR)
        
        # Ensure start and end points are not inside an obstacle
        if occupancy_grid[start_point_scaled[0], start_point_scaled[1]] == 1:
            print(f"Warning: Start point {start_point_scaled} is inside an obstacle! Pathfinding may fail.")
        if occupancy_grid[end_point_scaled[0], end_point_scaled[1]] == 1:
            print(f"Warning: End point {end_point_scaled} is inside an obstacle! Pathfinding may fail.")

        # 3. PLAN: Find the optimal path on the scaled-down grid
        print("Finding optimal path on scaled grid...")
        path = astar(occupancy_grid, start_point_scaled, end_point_scaled)

        # 4. VISUALIZE: Draw everything on the original image
        if path:
            print(f"Path found with {len(path)} points.")
            # --- CHANGE: Scale path points back up for drawing ---
            for point in path:
                # Convert scaled grid point back to full image coordinates
                center_x = point[1] * GRID_SCALE_FACTOR + GRID_SCALE_FACTOR // 2
                center_y = point[0] * GRID_SCALE_FACTOR + GRID_SCALE_FACTOR // 2
                cv2.circle(image, (center_x, center_y), 4, (0, 255, 0), -1) # Green path
        else:
            print("No path found.")

        # Draw start and end points (using the original full-res points)
        cv2.circle(image, (start_point_full[1], start_point_full[0]), 10, (0, 255, 0), -1) # Green start
        cv2.putText(image, 'START', (start_point_full[1] + 15, start_point_full[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.circle(image, (end_point_full[1], end_point_full[0]), 10, (0, 0, 255), -1) # Red end
        cv2.putText(image, 'END', (end_point_full[1] + 15, end_point_full[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Draw original detection boxes for reference
        for _, row in detections.iterrows():
            x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 0), 1) # Cyan box (thin)

        # Show final result
        cv2.imshow('Optimized Drone Path', image)
        print("\nShowing final image with optimized path. Press any key to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


