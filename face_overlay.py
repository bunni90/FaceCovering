#!/usr/bin/env python3
"""
Face Overlay Script
===================
This script detects faces in a video using face-alignment and overlays
a smiley sprite over the detected face.

Usage:
    python face_overlay.py --input input.mp4 --output output.mp4
    python face_overlay.py --input video.mp4 --output result.mp4 --smiley smiley.png --scale 1.5

Requirements:
    pip install opencv-python face-alignment numpy torch
"""

import argparse
import cv2
import face_alignment
import numpy as np
from typing import Optional, Tuple, List
import os
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import multiprocessing


def process_single_file(
    input_path: str,
    output_path: str,
    smiley_path: str,
    scale_multiplier: float,
    smooth_factor: float,
    device: str,
    confidence_threshold: float,
    process_all_faces: bool,
    show_progress: bool = False
) -> Tuple[bool, str]:
    """
    Process a single file (standalone function for parallel processing).
    
    Returns:
        Tuple of (success, filename)
    """
    try:
        processor = FaceOverlayProcessor(
            smiley_path=smiley_path,
            scale_multiplier=scale_multiplier,
            smooth_factor=smooth_factor,
            device=device,
            confidence_threshold=confidence_threshold,
            process_all_faces=process_all_faces
        )
        
        if is_video_file(input_path):
            success = processor.process_video(
                input_path=input_path,
                output_path=output_path,
                show_progress=show_progress
            )
        else:
            success = processor.process_image(
                input_path=input_path,
                output_path=output_path,
                show_progress=show_progress
            )
        
        return success, os.path.basename(input_path)
    except Exception as e:
        if show_progress:
            print(f"[ERROR] Error processing {input_path}: {e}")
        return False, os.path.basename(input_path)


class FaceOverlayProcessor:
    """Process video to overlay smiley on detected faces."""
    
    def __init__(
        self,
        smiley_path: str = "smiley.png",
        scale_multiplier: float = 1.3,
        smooth_factor: float = 0.3,
        device: str = 'cpu',
        confidence_threshold: float = 0.0,
        process_all_faces: bool = False
    ):
        """
        Initialize the face overlay processor.
        
        Args:
            smiley_path: Path to the smiley PNG image
            scale_multiplier: Multiplier for smiley size relative to face bounding box
            smooth_factor: Smoothing factor for face tracking (0-1, lower = smoother)
            device: Device to use for face detection ('cpu' or 'cuda')
            confidence_threshold: Minimum confidence for face detection (0-1, default: 0.0)
            process_all_faces: Whether to process all detected faces (default: False)
        """
        self.smiley_path = smiley_path
        self.scale_multiplier = scale_multiplier
        self.smooth_factor = smooth_factor
        self.confidence_threshold = confidence_threshold
        self.process_all_faces = process_all_faces
        
        # Load smiley image
        self.smiley = self._load_smiley(smiley_path)
        
        # Initialize face alignment
        self.fa = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D,
            face_detector='sfd',
            #network_size=face_alignment.NetworkSize.LARGE,
            device=device,
            flip_input=False
        )
        
        # Store last known face position for smooth tracking
        self.last_face_box: Optional[dict] = None
        
    def _load_smiley(self, path: str) -> Optional[np.ndarray]:
        """Load smiley image (PNG or JPEG) with alpha channel."""
        if not os.path.exists(path):
            print(f"Warning: Smiley image not found at {path}")
            print("Creating a default smiley...")
            return self._create_default_smiley()
        
        # Try loading with alpha channel first (for PNG)
        smiley = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        
        if smiley is None:
            print(f"Warning: Could not load smiley from {path}")
            return self._create_default_smiley()
        
        # Check if image has alpha channel
        if len(smiley.shape) == 2 or smiley.shape[2] != 4:
            # Image is grayscale or has no alpha channel (JPEG)
            print("Warning: Smiley image doesn't have alpha channel, converting...")
            # Load as BGR
            if len(smiley.shape) == 2:
                # Grayscale - convert to BGR
                smiley = cv2.cvtColor(smiley, cv2.COLOR_GRAY2BGR)
            # Add alpha channel
            b, g, r = cv2.split(smiley)
            alpha = np.ones((smiley.shape[0], smiley.shape[1]), dtype=np.uint8) * 255
            smiley = cv2.merge([b, g, r, alpha])
        
        return smiley
    
    def _create_default_smiley(self, size: int = 200) -> np.ndarray:
        """Create a simple smiley face as fallback."""
        # Create a circular smiley with alpha channel
        canvas = np.zeros((size, size, 4), dtype=np.uint8)
        center = (size // 2, size // 2)
        radius = size // 2 - 5
        
        # Yellow circle
        cv2.circle(canvas, center, radius, (0, 255, 255, 255), -1)
        
        # Black outline
        cv2.circle(canvas, center, radius, (0, 0, 0, 255), 3)
        
        # Eyes (black circles)
        eye_radius = size // 10
        eye_offset = size // 4
        left_eye = (center[0] - eye_offset, center[1] - eye_offset // 2)
        right_eye = (center[0] + eye_offset, center[1] - eye_offset // 2)
        cv2.circle(canvas, left_eye, eye_radius, (0, 0, 0, 255), -1)
        cv2.circle(canvas, right_eye, eye_radius, (0, 0, 0, 255), -1)
        
        # Smile (arc)
        cv2.ellipse(canvas, (center[0], center[1] + size // 10), 
                   (radius // 2, radius // 3), 0, 0, 180, (0, 0, 0, 255), 3)
        
        return canvas
    
    def _get_face_box_from_landmarks(
        self,
        landmarks: np.ndarray,
        frame_width: int,
        frame_height: int
    ) -> dict:
        """
        Calculate face bounding box from face-alignment landmarks.
        
        Uses the face contour points to determine the bounding box.
        
        Args:
            landmarks: Face landmarks array (68 points, 2D)
            frame_width: Frame width in pixels
            frame_height: Frame height in pixels
            
        Returns:
            Dictionary with 'x', 'y', 'width', 'height' of face bounding box
        """
        # Get all landmark coordinates
        x_coords = landmarks[:, 0]
        y_coords = landmarks[:, 1]
        
        min_x = int(np.min(x_coords))
        max_x = int(np.max(x_coords))
        min_y = int(np.min(y_coords))
        max_y = int(np.max(y_coords))
        
        # Calculate center and dimensions
        center_x = (min_x + max_x) // 2
        center_y = (min_y + max_y) // 2
        width = max_x - min_x
        height = max_y - min_y
        
        # Use the larger dimension to make smiley cover the entire face
        size = max(width, height)
        
        return {
            'x': center_x,
            'y': center_y,
            'width': width,
            'height': height,
            'size': size,
            'min_x': min_x,
            'max_x': max_x,
            'min_y': min_y,
            'max_y': max_y
        }
    
    def _smooth_face_box(self, current_box: dict) -> dict:
        """Apply smoothing to face bounding box for smoother tracking."""
        if self.last_face_box is None:
            self.last_face_box = current_box
            return current_box
        
        # Smooth each value
        smoothed = {}
        for key in ['x', 'y', 'size']:
            if key in current_box and key in self.last_face_box:
                smoothed[key] = int(
                    self.last_face_box[key] * (1 - self.smooth_factor) +
                    current_box[key] * self.smooth_factor
                )
            else:
                smoothed[key] = current_box.get(key, 0)
        
        # Keep width/height proportional
        if self.last_face_box.get('size', 1) > 0:
            ratio = self.last_face_box.get('width', 1) / self.last_face_box.get('size', 1)
            smoothed['width'] = int(smoothed['size'] * ratio)
            smoothed['height'] = int(smoothed['size'] * (1 - ratio))
        else:
            smoothed['width'] = current_box.get('width', 0)
            smoothed['height'] = current_box.get('height', 0)
        
        # Update last known position
        self.last_face_box = smoothed
        return smoothed
    
    def _overlay_smiley(
        self,
        frame: np.ndarray,
        face_box: dict
    ) -> np.ndarray:
        """
        Overlay smiley on the face in the frame.
        
        Args:
            frame: Input video frame (BGR)
            face_box: Face bounding box dictionary
            
        Returns:
            Frame with smiley overlay
        """
        if self.smiley is None:
            return frame
        
        # Calculate smiley size
        face_size = face_box.get('size', 100)
        smiley_size = int(face_size * self.scale_multiplier)
        
        # Ensure minimum size
        smiley_size = max(smiley_size, 20)
        
        # Resize smiley
        smiley_resized = cv2.resize(
            self.smiley,
            (smiley_size, smiley_size),
            interpolation=cv2.INTER_LINEAR
        )
        
        # Calculate position (center on face)
        x = face_box.get('x', 0)
        y = face_box.get('y', 0)
        
        # Calculate top-left corner
        x1 = x - smiley_size // 2
        y1 = y - smiley_size // 2
        
        # Calculate region of interest
        x1_roi = max(0, -x1)
        y1_roi = max(0, -y1)
        x2_roi = min(smiley_size, frame.shape[1] - x1)
        y2_roi = min(smiley_size, frame.shape[0] - y1)
        
        # Calculate ROI for smiley
        x1_roi_smiley = 0
        y1_roi_smiley = 0
        x2_roi_smiley = x2_roi - x1_roi
        y2_roi_smiley = y2_roi - y1_roi
        
        # Check if ROI is valid
        if x2_roi <= x1_roi or y2_roi <= y1_roi:
            return frame
        
        # Get valid region in frame
        frame_x1 = max(0, x1)
        frame_y1 = max(0, y1)
        frame_x2 = min(frame.shape[1], x1 + smiley_size)
        frame_y2 = min(frame.shape[0], y1 + smiley_size)
        
        # Extract ROI from frame
        roi = frame[frame_y1:frame_y2, frame_x1:frame_x2]
        
        # Extract smiley ROI
        smiley_roi = smiley_resized[y1_roi_smiley:y2_roi_smiley, x1_roi_smiley:x2_roi_smiley]
        
        # Separate alpha channel
        if smiley_roi.shape[2] == 4:
            smiley_bgr = smiley_roi[:, :, :3]
            alpha = smiley_roi[:, :, 3] / 255.0
            alpha = np.expand_dims(alpha, axis=2)
            
            # Alpha blending
            roi_with_alpha = cv2.convertScaleAbs(
                roi * (1 - alpha) + smiley_bgr * alpha
            )
            
            # Copy result back to frame
            frame[frame_y1:frame_y2, frame_x1:frame_x2] = roi_with_alpha
        else:
            # No alpha channel, just copy
            frame[frame_y1:frame_y2, frame_x1:frame_x2] = smiley_roi[:, :, :3]
        
        return frame
    
    def process_video(
        self,
        input_path: str,
        output_path: str,
        show_progress: bool = True
    ) -> bool:
        """
        Process video file to overlay smiley on detected faces.
        
        Args:
            input_path: Path to input video file
            output_path: Path to output video file
            show_progress: Whether to show progress in console
            
        Returns:
            True if processing was successful, False otherwise
        """
        # Open input video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Error: Could not open input video: {input_path}")
            return False
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if show_progress:
            print(f"Input video: {input_path}")
            print(f"Resolution: {width}x{height}")
            print(f"FPS: {fps}")
            print(f"Total frames: {total_frames}")
        
        # Create output video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"Error: Could not create output video: {output_path}")
            cap.release()
            return False
        
        print(f"[INFO] Starting video processing: {total_frames} frames at {fps} FPS")
        
        frame_count = 0
        faces_detected = 0
        
        # Process each frame
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"[INFO] End of video reached at frame {frame_count}")
                break
            
            frame_count += 1
            
            if show_progress and frame_count % 10 == 0:
                print(f"[INFO] Processing frame {frame_count}/{total_frames} ({100*frame_count//total_frames}%)")
            
            # Detect faces and landmarks
            try:
                if show_progress and frame_count % 30 == 0:
                    print(f"[DEBUG] Running face detection on frame {frame_count}...")
                
                landmarks = self.fa.get_landmarks_from_image(frame)
                
                if landmarks is not None and len(landmarks) > 0:
                    # Use the first detected face
                    face_landmarks = landmarks[0]
                    
                    if show_progress and frame_count % 30 == 0:
                        print(f"[DEBUG] Face detected in frame {frame_count}, calculating bounding box...")
                    
                    # Calculate face bounding box
                    face_box = self._get_face_box_from_landmarks(face_landmarks, width, height)
                    
                    if show_progress and frame_count % 30 == 0:
                        print(f"[DEBUG] Face box: center=({face_box['x']}, {face_box['y']}), size={face_box['size']}")
                    
                    # Apply smoothing
                    face_box = self._smooth_face_box(face_box)
                    
                    # Overlay smiley
                    frame = self._overlay_smiley(frame, face_box)
                    
                    faces_detected += 1
                else:
                    if show_progress and frame_count % 30 == 0:
                        print(f"[WARNING] No face detected in frame {frame_count}")
                        
                    # Use last known position if available
                    if self.last_face_box is not None:
                        if show_progress and frame_count % 30 == 0:
                            print(f"[DEBUG] Using last known face position for frame {frame_count}")
                        frame = self._overlay_smiley(frame, self.last_face_box)
            except Exception as e:
                print(f"[ERROR] Error processing frame {frame_count}: {e}")
                # If face detection fails, use last known position
                if self.last_face_box is not None:
                    frame = self._overlay_smiley(frame, self.last_face_box)
            
            # Write processed frame
            out.write(frame)
            
            if show_progress and frame_count % 30 == 0:
                print(f"[INFO] Wrote frame {frame_count} to output video")
        
        # Release resources
        cap.release()
        out.release()
        
        if show_progress:
            print(f"\nProcessing complete!")
            print(f"Total frames: {frame_count}")
            print(f"Faces detected: {faces_detected}")
            print(f"Output saved to: {output_path}")
        
        return True

    def process_image(
        self,
        input_path: str,
        output_path: str,
        show_progress: bool = True
    ) -> bool:
        """
        Process a single image file to overlay smiley on detected faces.
        
        Args:
            input_path: Path to input image file
            output_path: Path to output image file
            show_progress: Whether to show progress in console
            
        Returns:
            True if processing was successful, False otherwise
        """
        # Load image
        frame = cv2.imread(input_path)
        if frame is None:
            print(f"Error: Could not load image: {input_path}")
            return False
        
        height, width = frame.shape[:2]
        
        if show_progress:
            print(f"Input image: {input_path}")
            print(f"Resolution: {width}x{height}")
        
        # Detect faces and landmarks
        faces_overlaid = 0
        try:
            if show_progress:
                print(f"[INFO] Running face detection...")
            
            landmarks = self.fa.get_landmarks_from_image(frame)
            
            if landmarks is not None and len(landmarks) > 0:
                # Determine which faces to process
                if self.process_all_faces:
                    faces_to_process = landmarks
                    if show_progress:
                        print(f"[INFO] Processing all {len(faces_to_process)} detected faces")
                else:
                    faces_to_process = [landmarks[0]]
                    if show_progress:
                        print(f"[INFO] Processing first detected face")
                
                for idx, face_landmarks in enumerate(faces_to_process):
                    # Calculate face bounding box
                    face_box = self._get_face_box_from_landmarks(face_landmarks, width, height)
                    
                    if show_progress:
                        print(f"[DEBUG] Face {idx+1}: center=({face_box['x']}, {face_box['y']}), size={face_box['size']}")
                    
                    # Apply smoothing
                    face_box = self._smooth_face_box(face_box)
                    
                    # Overlay smiley
                    frame = self._overlay_smiley(frame, face_box)
                    faces_overlaid += 1
                
                if show_progress:
                    print(f"[INFO] Smiley overlaid on {faces_overlaid} face(s)")
            else:
                if show_progress:
                    print(f"[WARNING] No face detected in image")
                    
                # Use last known position if available
                if self.last_face_box is not None:
                    if show_progress:
                        print(f"[DEBUG] Using last known face position")
                    frame = self._overlay_smiley(frame, self.last_face_box)
                    faces_overlaid = 1
        except Exception as e:
            print(f"[ERROR] Error processing image: {e}")
            # If face detection fails, use last known position
            if self.last_face_box is not None:
                frame = self._overlay_smiley(frame, self.last_face_box)
                faces_overlaid = 1
        
        # Save output image
        # Determine output format from extension
        ext = os.path.splitext(output_path)[1].lower()
        
        if ext in ['.jpg', '.jpeg']:
            # Save as JPEG
            success = cv2.imwrite(output_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        elif ext == '.png':
            # Save as PNG
            success = cv2.imwrite(output_path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            # Default to PNG
            success = cv2.imwrite(output_path, frame)
        
        if show_progress:
            if success:
                print(f"\nProcessing complete!")
                print(f"Output saved to: {output_path}")
            else:
                print(f"\nError: Failed to save output image")
        
        return success

    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        output_pattern: str = "{name}_result{ext}",
        skip_existing: bool = False,
        recursive: bool = False,
        parallel: bool = False,
        max_workers: int = 4,
        show_progress: bool = True
    ) -> bool:
        """
        Process all images and videos in a directory.
        
        Args:
            input_dir: Path to input directory
            output_dir: Path to output directory
            output_pattern: Output filename pattern (default: "{name}_result{ext}")
            skip_existing: Skip files that already have output (default: False)
            recursive: Process subdirectories recursively (default: False)
            parallel: Use parallel processing (default: False)
            max_workers: Number of parallel workers (default: 4)
            show_progress: Whether to show progress in console
            
        Returns:
            True if all files were processed successfully, False otherwise
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all files in input directory (recursively if requested)
        if recursive:
            # Recursive glob for all files
            valid_files = []
            for ext in ['*' + ext for ext in VIDEO_EXTENSIONS + IMAGE_EXTENSIONS]:
                valid_files.extend(glob.glob(os.path.join(input_dir, '**', ext), recursive=True))
            # Get relative paths
            valid_files = [os.path.relpath(f, input_dir) for f in valid_files]
        else:
            files = os.listdir(input_dir)
            valid_files = [f for f in files if is_video_file(f) or is_image_file(f)]
        
        if not valid_files:
            print(f"No valid video or image files found in {input_dir}")
            return False
        
        # Remove duplicates and sort
        valid_files = sorted(set(valid_files))
        
        total_files = len(valid_files)
        
        if show_progress:
            print(f"[INFO] Found {total_files} files to process in {input_dir}")
            print(f"[INFO] Output directory: {output_dir}")
            if recursive:
                print(f"[INFO] Recursive mode: enabled")
            if parallel:
                print(f"[INFO] Parallel mode: enabled ({max_workers} workers)")
            if skip_existing:
                print(f"[INFO] Skip existing: enabled")
        
        # Filter out existing files if skip_existing is True
        if skip_existing:
            files_to_process = []
            skipped_count = 0
            for filename in valid_files:
                name, ext = os.path.splitext(filename)
                output_path = os.path.join(output_dir, output_pattern.format(name=name, ext=ext))
                if os.path.exists(output_path):
                    skipped_count += 1
                    if show_progress:
                        print(f"[SKIP] Already exists: {filename}")
                else:
                    files_to_process.append(filename)
            if show_progress and skipped_count > 0:
                print(f"[INFO] Skipped {skipped_count} existing files")
            valid_files = files_to_process
        
        if not valid_files:
            if show_progress:
                print("[INFO] All files already processed")
            return True
        
        success_count = 0
        failed_files = []
        
        if parallel and len(valid_files) > 1:
            # Parallel processing
            if show_progress:
                print(f"\n[INFO] Starting parallel processing with {max_workers} workers...")
            
            # Prepare partial function
            process_func = partial(
                process_single_file,
                smiley_path=self.smiley_path,
                scale_multiplier=self.scale_multiplier,
                smooth_factor=self.smooth_factor,
                device='cpu',  # Use CPU for parallel to avoid CUDA issues
                confidence_threshold=self.confidence_threshold,
                process_all_faces=self.process_all_faces,
                show_progress=False
            )
            
            # Create work items
            work_items = []
            for filename in valid_files:
                input_path = os.path.join(input_dir, filename)
                name, ext = os.path.splitext(filename)
                output_path = os.path.join(output_dir, output_pattern.format(name=name, ext=ext))
                work_items.append((input_path, output_path))
            
            # Process in parallel
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(process_func, inp, out): (idx, filename)
                          for idx, (inp, out), filename in enumerate(work_items, valid_files)}
                
                for future in as_completed(futures):
                    idx, filename = futures[future]
                    try:
                        success, name = future.result()
                        if success:
                            success_count += 1
                            if show_progress:
                                print(f"[{idx+1}/{total_files}] SUCCESS: {filename}")
                        else:
                            failed_files.append(filename)
                            if show_progress:
                                print(f"[{idx+1}/{total_files}] FAILED: {filename}")
                    except Exception as e:
                        failed_files.append(filename)
                        if show_progress:
                            print(f"[{idx+1}/{total_files}] ERROR: {filename} - {e}")
        else:
            # Sequential processing
            for idx, filename in enumerate(valid_files, 1):
                input_path = os.path.join(input_dir, filename)
                
                # Determine output filename using pattern
                name, ext = os.path.splitext(filename)
                output_path = os.path.join(output_dir, output_pattern.format(name=name, ext=ext))
                
                if show_progress:
                    print(f"\n[{idx}/{len(valid_files)}] Processing: {filename}")
                
                try:
                    if is_video_file(filename):
                        success = self.process_video(
                            input_path=input_path,
                            output_path=output_path,
                            show_progress=show_progress
                        )
                    else:
                        success = self.process_image(
                            input_path=input_path,
                            output_path=output_path,
                            show_progress=show_progress
                        )
                    
                    if success:
                        success_count += 1
                        if show_progress:
                            print(f"[SUCCESS] Saved to: {output_path}")
                    else:
                        failed_files.append(filename)
                        if show_progress:
                            print(f"[FAILED] Could not process: {filename}")
                except Exception as e:
                    failed_files.append(filename)
                    if show_progress:
                        print(f"[ERROR] Error processing {filename}: {e}")
        
        # Print summary
        if show_progress:
            print(f"\n{'='*50}")
            print(f"Processing complete!")
            print(f"Total files: {total_files}")
            print(f"Successful: {success_count}")
            print(f"Failed: {len(failed_files)}")
            if failed_files:
                print(f"Failed files: {', '.join(failed_files)}")
            print(f"Output directory: {output_dir}")
        
        return len(failed_files) == 0


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Overlay smiley on faces in video, image, or directory using face-alignment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process video
    python face_overlay.py --input video.mp4 --output result.mp4
    python face_overlay.py -i video.mp4 -o result.mp4 --scale 1.5
    
    # Process image (JPEG or PNG)
    python face_overlay.py --input photo.jpg --output result.jpg
    python face_overlay.py --input photo.png --output result.png
    
    # Process all files in a directory
    python face_overlay.py --input /path/to/images --output /path/to/output
    
    # Use custom smiley image (PNG or JPEG)
    python face_overlay.py -i video.mp4 -o result.mp4 --smiley custom.png --scale 1.2 --smooth 0.5
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Path to input video, image, or directory'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Path to output video, image, or directory'
    )
    
    parser.add_argument(
        '-s', '--smiley',
        type=str,
        default='smiley.png',
        help='Path to smiley image (PNG or JPEG, default: smiley.png)'
    )
    
    parser.add_argument(
        '--scale',
        type=float,
        default=1.3,
        help='Smiley size multiplier relative to face (default: 1.3)'
    )
    
    parser.add_argument(
        '--smooth',
        type=float,
        default=0.3,
        help='Smoothing factor for face tracking 0-1 (default: 0.3)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use for face detection (default: cpu)'
    )
    
    parser.add_argument(
        '--no-progress',
        action='store_true',
        help='Disable progress output'
    )
    
    # New arguments for enhanced features
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.0,
        help='Minimum confidence threshold for face detection (0-1, default: 0.0)'
    )
    
    parser.add_argument(
        '--all-faces',
        action='store_true',
        help='Process all detected faces instead of just the first one'
    )
    
    parser.add_argument(
        '--output-pattern',
        type=str,
        default='{name}_result{ext}',
        help='Output filename pattern for directory processing (default: {name}_result{ext})'
    )
    
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        help='Skip files that already have output versions'
    )
    
    parser.add_argument(
        '--recursive', '-r',
        action='store_true',
        help='Process subdirectories recursively'
    )
    
    parser.add_argument(
        '--parallel', '-p',
        action='store_true',
        help='Use parallel processing for directory batch processing'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=4,
        help='Number of parallel workers (default: 4)'
    )
    
    return parser.parse_args()


# Supported file extensions
VIDEO_EXTENSIONS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm']
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp']


def is_video_file(path: str) -> bool:
    """Check if the file is a video based on extension."""
    ext = os.path.splitext(path)[1].lower()
    return ext in VIDEO_EXTENSIONS


def is_image_file(path: str) -> bool:
    """Check if the file is an image based on extension."""
    ext = os.path.splitext(path)[1].lower()
    return ext in IMAGE_EXTENSIONS


def main():
    """Main entry point."""
    args = parse_arguments()
    
    # Check if input exists
    if not os.path.exists(args.input):
        print(f"Error: Input not found: {args.input}")
        return 1
    
    # Create processor with new options
    processor = FaceOverlayProcessor(
        smiley_path=args.smiley,
        scale_multiplier=args.scale,
        smooth_factor=args.smooth,
        device=args.device,
        confidence_threshold=args.confidence,
        process_all_faces=args.all_faces
    )
    
    # Determine if input is directory, video, or image
    if os.path.isdir(args.input):
        # Process directory with new options
        success = processor.process_directory(
            input_dir=args.input,
            output_dir=args.output,
            output_pattern=args.output_pattern,
            skip_existing=args.skip_existing,
            recursive=args.recursive,
            parallel=args.parallel,
            max_workers=args.workers,
            show_progress=not args.no_progress
        )
    elif is_video_file(args.input):
        # Process video
        success = processor.process_video(
            input_path=args.input,
            output_path=args.output,
            show_progress=not args.no_progress
        )
    elif is_image_file(args.input):
        # Process image
        success = processor.process_image(
            input_path=args.input,
            output_path=args.output,
            show_progress=not args.no_progress
        )
    else:
        print(f"Error: Unsupported file format. Please use a video, image, or directory.")
        print(f"Supported video formats: {', '.join(VIDEO_EXTENSIONS)}")
        print(f"Supported image formats: {', '.join(IMAGE_EXTENSIONS)}")
        return 1
    
    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
