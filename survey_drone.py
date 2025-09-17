import numpy as np
import cv2
import os
import pandas as pd
from ultralytics import YOLO
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) of two bounding boxes."""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Calculate intersection area
    x_min = max(x1_min, x2_min)
    y_min = max(y1_min, y2_min)
    x_max = min(x1_max, x2_max)
    y_max = min(y1_max, y2_max)
    
    if x_max <= x_min or y_max <= y_min:
        return 0.0
    
    intersection = (x_max - x_min) * (y_max - y_min)
    
    # Calculate union area
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0

def apply_custom_nms(detections_df, iou_threshold=0.3, crowd_mode=False):
    """Apply Non-Maximum Suppression to remove duplicate detections."""
    if len(detections_df) == 0:
        return []
    
    # For crowds, use a lower IoU threshold to allow more overlapping detections
    if crowd_mode:
        iou_threshold = 0.2
    
    # Sort by confidence score in descending order
    sorted_detections = detections_df.sort_values('confidence', ascending=False).reset_index(drop=True)
    
    keep = []
    for i in range(len(sorted_detections)):
        current_box = [
            sorted_detections.iloc[i]['xmin'], sorted_detections.iloc[i]['ymin'],
            sorted_detections.iloc[i]['xmax'], sorted_detections.iloc[i]['ymax']
        ]
        
        should_keep = True
        for kept_idx in keep:
            kept_box = [
                sorted_detections.iloc[kept_idx]['xmin'], sorted_detections.iloc[kept_idx]['ymin'],
                sorted_detections.iloc[kept_idx]['xmax'], sorted_detections.iloc[kept_idx]['ymax']
            ]
            
            if calculate_iou(current_box, kept_box) > iou_threshold:
                should_keep = False
                break
        
        if should_keep:
            keep.append(i)
    
    return sorted_detections.iloc[keep].to_dict('records')

def detect_crowd_density(image_shape, num_detections):
    """Determine if this is a dense crowd scenario."""
    image_area = image_shape[0] * image_shape[1]
    density = num_detections / (image_area / 1000000)  # people per megapixel
    return density > 5  # If more than 5 people per megapixel, consider it crowded

def enhance_crowd_detection(image_path, model):
    """Special detection strategy for dense crowds."""
    print("Applying crowd-specific detection...")
    
    crowd_configs = [
        # Very sensitive detection for crowds
        {'imgsz': 1280, 'conf': 0.05, 'iou': 0.3, 'max_det': 500},
        {'imgsz': 960, 'conf': 0.08, 'iou': 0.35, 'max_det': 300},
        {'imgsz': 640, 'conf': 0.12, 'iou': 0.4, 'max_det': 200},
    ]
    
    all_detections = []
    
    for i, config in enumerate(crowd_configs):
        print(f"Crowd detection pass {i+1}/3 (size: {config['imgsz']}, conf: {config['conf']})")
        try:
            results = model.predict(
                image_path,
                imgsz=config['imgsz'],
                conf=config['conf'],
                iou=config['iou'],
                max_det=config['max_det'],
                verbose=False,
                augment=True,
                agnostic_nms=True  # Class-agnostic NMS
            )
            
            if results and len(results) > 0:
                result = results[0]
                if result.boxes is not None:
                    for j in range(len(result.boxes)):
                        box = result.boxes.xyxy[j].cpu().numpy()
                        conf = result.boxes.conf[j].cpu().numpy()
                        cls = int(result.boxes.cls[j].cpu().numpy())
                        
                        if cls == 0:  # person class
                            all_detections.append({
                                'xmin': box[0], 'ymin': box[1], 'xmax': box[2], 'ymax': box[3],
                                'confidence': conf, 'class': cls, 'name': 'person',
                                'detection_pass': f'crowd_{i+1}'
                            })
        except Exception as e:
            print(f"Crowd detection pass {i+1} failed: {e}")
            continue
    
    return all_detections

def find_and_cluster_people(image_path, model_path='yolov8n.pt', use_enhanced_detection=True):
    """
    Enhanced YOLO detection with multiple improvements for better accuracy:
    - Uses larger model (YOLOv8m) for better accuracy
    - Multiple inference scales and augmentations
    - Lower confidence threshold with NMS filtering
    - Image preprocessing for better detection
    """
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image not found at '{image_path}'")
        return None

    print(f"Loading enhanced YOLO model...")
    try:
        # Use larger model for better accuracy - YOLOv8m instead of YOLOv8n
        if use_enhanced_detection:
            model_options = ['yolov8m.pt', 'yolov8s.pt', model_path, 'yolov8n.pt']
        else:
            model_options = [model_path, 'yolov8n.pt']
            
        model = None
        for model_opt in model_options:
            try:
                print(f"Trying model: {model_opt}")
                model = YOLO(model_opt)
                print(f"Successfully loaded: {model_opt}")
                break
            except Exception as e:
                print(f"Failed to load {model_opt}: {e}")
                continue
                
        if model is None:
            print("Could not load any model")
            return None
            
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return None

    img = cv2.imread(image_path)
    if img is None:
        print("Error reading image.")
        return None
    
    original_img = img.copy()
    
    print("Running enhanced YOLO object detection...")
    
    # Enhanced detection with multiple strategies
    all_detections = []
    
    # Check if this might be a crowd image based on filename
    is_crowd_image = any(word in image_path.lower() for word in ['crowd', 'dense', 'packed', 'mass'])
    
    if use_enhanced_detection:
        # Strategy 1: Standard multi-scale detection
        detection_configs = [
            {'imgsz': 640, 'conf': 0.15, 'iou': 0.5},   # Lower confidence, standard size
            {'imgsz': 832, 'conf': 0.2, 'iou': 0.45},   # Larger image, slightly higher conf
            {'imgsz': 1024, 'conf': 0.25, 'iou': 0.4},  # Even larger for small objects
        ]
        
        for i, config in enumerate(detection_configs):
            print(f"Running detection pass {i+1}/3 (size: {config['imgsz']}, conf: {config['conf']})")
            try:
                results = model.predict(
                    image_path, 
                    imgsz=config['imgsz'],
                    conf=config['conf'],
                    iou=config['iou'],
                    verbose=False,
                    augment=True,  # Test Time Augmentation
                    save=False
                )
                
                if results and len(results) > 0:
                    result = results[0]
                    if result.boxes is not None:
                        for j in range(len(result.boxes)):
                            box = result.boxes.xyxy[j].cpu().numpy()
                            conf = result.boxes.conf[j].cpu().numpy()
                            cls = int(result.boxes.cls[j].cpu().numpy())
                            
                            # Class 0 is 'person' in COCO dataset
                            if cls == 0:
                                all_detections.append({
                                    'xmin': box[0], 'ymin': box[1], 'xmax': box[2], 'ymax': box[3],
                                    'confidence': conf, 'class': cls, 'name': 'person',
                                    'detection_pass': i+1
                                })
            except Exception as e:
                print(f"Detection pass {i+1} failed: {e}")
                continue
        
        # Strategy 2: Special crowd detection if needed
        if is_crowd_image or len(all_detections) > 20:
            print("Detected potential crowd scenario - applying crowd-specific detection...")
            crowd_detections = enhance_crowd_detection(image_path, model)
            all_detections.extend(crowd_detections)
            
    else:
        # Standard single detection
        results = model.predict(image_path, conf=0.3, verbose=False)
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                for i in range(len(result.boxes)):
                    box = result.boxes.xyxy[i].cpu().numpy()
                    conf = result.boxes.conf[i].cpu().numpy()
                    cls = int(result.boxes.cls[i].cpu().numpy())
                    
                    if cls == 0:
                        all_detections.append({
                            'xmin': box[0], 'ymin': box[1], 'xmax': box[2], 'ymax': box[3],
                            'confidence': conf, 'class': cls, 'name': 'person',
                            'detection_pass': 1
                        })
    
    if not all_detections:
        print("No people detected in the image.")
        return img
    
    # Convert to DataFrame for easier processing
    detections_df = pd.DataFrame(all_detections)
    
    # Apply crowd-aware NMS
    is_crowd_scenario = len(detections_df) > 30 or is_crowd_image
    filtered_detections = apply_custom_nms(detections_df, iou_threshold=0.3, crowd_mode=is_crowd_scenario)
    
    # Apply confidence filtering after NMS
    min_confidence = 0.1 if is_crowd_scenario else (0.15 if use_enhanced_detection else 0.3)
    high_conf_detections = [d for d in filtered_detections if d['confidence'] >= min_confidence]
    
    people_df = pd.DataFrame(high_conf_detections)
    person_count = len(people_df)
    print(f"After crowd-aware NMS and confidence filtering (>={min_confidence}): {person_count} person(s) detected.")
    
    if person_count == 0:
        print("Trying with even lower confidence threshold...")
        # Try with even lower confidence as backup
        backup_detections = [d for d in filtered_detections if d['confidence'] >= 0.05]
        if backup_detections:
            people_df = pd.DataFrame(backup_detections)
            person_count = len(people_df)
            print(f"With ultra-low threshold (>=0.05): {person_count} person(s) detected.")
        else:
            return original_img

    # Show confidence statistics
    if person_count > 0:
        confidences = people_df['confidence']
        conf_mean = confidences.mean()
        conf_min = confidences.min()
        conf_max = confidences.max()
        print(f"Detection confidence stats - Mean: {conf_mean:.3f}, Min: {conf_min:.3f}, Max: {conf_max:.3f}")

    # Prepare data for clustering with crowd-aware parameters
    person_centers = []
    for _, row in people_df.iterrows():
        x_center = (row['xmin'] + row['xmax']) / 2
        y_center = (row['ymin'] + row['ymax']) / 2
        person_centers.append([x_center, y_center])
    
    person_centers = np.array(person_centers)

    # Perform clustering if we have multiple people with crowd-aware parameters
    if len(person_centers) >= 2:
        print("Clustering detected people into groups...")
        
        # Adjust clustering parameters based on crowd density
        if is_crowd_scenario:
            # For crowds: smaller eps (tighter clusters), allow single-person clusters
            eps_value = min(80, max(30, 100 - person_count))  # Adaptive eps
            min_samples = 1 if person_count > 50 else 2
            print(f"Using crowd-optimized clustering: eps={eps_value}, min_samples={min_samples}")
        else:
            eps_value = 100
            min_samples = 2
            
        clustering = DBSCAN(eps=eps_value, min_samples=min_samples).fit(person_centers)
        labels = clustering.labels_
        people_df['cluster'] = labels
        
        # Analyze clusters
        unique_clusters = set(labels)
        cluster_info = []

        for cluster_id in unique_clusters:
            if cluster_id == -1:  # Handle outliers differently for crowds
                if is_crowd_scenario:
                    # In crowds, treat outliers as individual priority points
                    outlier_points = people_df[people_df['cluster'] == cluster_id]
                    for idx, (_, outlier) in enumerate(outlier_points.iterrows()):
                        center_x = int((outlier['xmin'] + outlier['xmax']) / 2)
                        center_y = int((outlier['ymin'] + outlier['ymax']) / 2)
                        cluster_info.append({
                            'id': f'outlier_{idx}',
                            'count': 1,
                            'center': (center_x, center_y),
                            'is_outlier': True
                        })
                continue
            
            cluster_points = people_df[people_df['cluster'] == cluster_id]
            num_people_in_cluster = len(cluster_points)
            
            # Calculate cluster center
            center_x = int((cluster_points['xmin'].mean() + cluster_points['xmax'].mean()) / 2)
            center_y = int((cluster_points['ymin'].mean() + cluster_points['ymax'].mean()) / 2)

            cluster_info.append({
                'id': cluster_id,
                'count': num_people_in_cluster,
                'center': (center_x, center_y),
                'is_outlier': False
            })

        # Sort by priority (cluster size)
        sorted_clusters = sorted(cluster_info, key=lambda x: x['count'], reverse=True)
        
        # Visualize clusters with enhanced display for crowds
        if sorted_clusters:
            # Use more distinct colors for crowds
            if is_crowd_scenario:
                colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), 
                         (0, 255, 255), (128, 0, 255), (255, 128, 0), (128, 255, 0), (255, 0, 128)]
            else:
                colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            
            print("\n--- Priority Report ---")
            for i, cluster in enumerate(sorted_clusters):
                priority = i + 1
                center = cluster['center']
                count = cluster['count']
                is_outlier = cluster.get('is_outlier', False)
                color = colors[i % len(colors)]
                
                if is_outlier:
                    print(f"Priority {priority}: Individual person at {center}")
                    # Smaller markers for individuals
                    cv2.circle(img, center, 8, color, -1)
                    cv2.circle(img, center, 12, (255, 255, 255), 1)
                else:
                    print(f"Priority {priority}: Cluster of {count} people at {center}")
                    # Larger markers for clusters
                    radius = min(30, max(15, count * 3))  # Scale marker size with cluster size
                    cv2.circle(img, center, radius, color, -1)
                    cv2.circle(img, center, radius + 5, (255, 255, 255), 2)
                
                # Write priority text with better positioning for crowds
                if is_crowd_scenario and person_count > 30:
                    text = f"P{priority}"  # Shorter text for dense crowds
                    font_scale = 0.5
                else:
                    text = f"P{priority} ({count})" if not is_outlier else f"P{priority}"
                    font_scale = 0.7
                    
                (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
                text_y = center[1] - radius - 10 if not is_outlier else center[1] - 20
                cv2.rectangle(img, (center[0] - w//2 - 3, text_y - h - 5), 
                            (center[0] + w//2 + 3, text_y + 3), (0, 0, 0), -1)
                cv2.putText(img, text, (center[0] - w//2, text_y - 2), 
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
    else:
        print("Not enough people for clustering (need at least 2).")

    # Draw all detected people with enhanced visualization optimized for crowds
    box_thickness = 1 if is_crowd_scenario and person_count > 50 else 2  # Thinner boxes for dense crowds
    
    for i, (_, row) in enumerate(people_df.iterrows()):
        x1, y1, x2, y2 = int(row['xmin']), int(row['ymin']), int(row['xmax']), int(row['ymax'])
        conf = row['confidence']
        
        # Color code by confidence with better contrast for crowds
        if conf >= 0.6:
            box_color = (0, 255, 0)  # Bright green for high confidence
        elif conf >= 0.3:
            box_color = (0, 255, 255)  # Yellow for medium confidence
        elif conf >= 0.15:
            box_color = (0, 165, 255)  # Orange for low-medium confidence
        else:
            box_color = (0, 0, 255)  # Red for very low confidence
            
        thickness = 2 if conf >= 0.4 else box_thickness
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, thickness)
        
        # Simplified labels for crowds to reduce clutter
        if is_crowd_scenario and person_count > 30:
            # For dense crowds: only show confidence, no person numbers
            label = f"{conf:.2f}"
            font_scale = 0.3
            label_thickness = 1
        else:
            # For normal images: full labels
            if 'detection_pass' in row:
                if isinstance(row['detection_pass'], str) and 'crowd' in row['detection_pass']:
                    label = f"P{i+1}: {conf:.2f} (C{row['detection_pass'][-1]})"
                else:
                    label = f"P{i+1}: {conf:.2f} (D{row['detection_pass']})"
            else:
                label = f"P{i+1}: {conf:.2f}"
            font_scale = 0.4 if person_count > 20 else 0.5
            label_thickness = 1 if person_count > 20 else 2
            
        # Draw label background with size optimization
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, label_thickness)
        
        # Position label to avoid overlap in crowds
        label_y = y1 - 5 if y1 > label_h + 10 else y2 + label_h + 5
        
        cv2.rectangle(img, (x1, label_y - label_h - 3), (x1 + label_w + 4, label_y + 2), (0, 0, 0), -1)
        cv2.putText(img, label, (x1 + 2, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), label_thickness)

    # Add summary text for crowds
    if is_crowd_scenario:
        summary = f"CROWD DETECTED: {person_count} people total"
        cv2.rectangle(img, (10, 10), (10 + len(summary) * 12, 40), (0, 0, 0), -1)
        cv2.putText(img, summary, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    return img

if __name__ == '__main__':
    # Configuration - prioritize crowd images
    image_files = ['crowd 3.jpg', 'test_people.png']
    
    print("=== Enhanced People Detection and Clustering ===")
    print("Features:")
    print("- Multiple detection scales (640, 832, 1024px)")
    print("- Test Time Augmentation")
    print("- Lower confidence thresholds (0.15)")
    print("- Custom Non-Maximum Suppression")
    print("- Confidence-based visualization")
    print("=" * 50)
    
    for image_file in image_files:
        if os.path.exists(image_file):
            print(f"\n=== Processing {image_file} with Enhanced Detection ===")
            
            # First try with enhanced detection
            result_image = find_and_cluster_people(image_file, use_enhanced_detection=True)

            if result_image is not None:
                # Show the result
                window_name = f'Enhanced Analysis: {image_file}'
                cv2.imshow(window_name, result_image)
                print(f"Showing enhanced analysis for {image_file}.")
                print("Press 'n' for next image, 's' to compare with standard detection, any other key to exit...")
                
                key = cv2.waitKey(0) & 0xFF
                cv2.destroyAllWindows()
                
                # Save the enhanced result
                output_path = f'enhanced_analysis_{os.path.splitext(image_file)[0]}.jpg'
                cv2.imwrite(output_path, result_image)
                print(f"Enhanced result saved to {output_path}")
                
                # Option to compare with standard detection
                if key == ord('s'):
                    print(f"\n--- Comparing with Standard Detection ---")
                    standard_result = find_and_cluster_people(image_file, use_enhanced_detection=False)
                    if standard_result is not None:
                        cv2.imshow(f'Standard vs Enhanced: {image_file}', 
                                 np.hstack([standard_result, result_image]))
                        print("Left: Standard Detection | Right: Enhanced Detection")
                        print("Press any key to continue...")
                        cv2.waitKey(0)
                        cv2.destroyAllWindows()
                
                if key == 27:  # ESC key
                    break
                    
            else:
                print(f"Could not complete enhanced analysis for {image_file}")
        else:
            print(f"Image {image_file} not found")
    
    print("\nEnhanced analysis complete!")