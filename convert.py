import cv2
import os

def convert_avi_to_mp4(avi_path, mp4_path, scale=1.0):
    print(f"Starting conversion from {avi_path} to {mp4_path} with scale={scale}...")
    cap = cv2.VideoCapture(avi_path)
    if not cap.isOpened():
        print("Error: Could not open the AVI video file.")
        return
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
        
    new_width = int(width * scale)
    new_height = int(height * scale)
    
    # We use 'mp4v' for MP4 container writing
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(mp4_path, fourcc, fps, (new_width, new_height))
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
        out.write(frame)
        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processed {frame_count}/{total_frames} frames...")
            
    cap.release()
    out.release()
    
    if os.path.exists(mp4_path) and os.path.getsize(mp4_path) > 0:
        print(f"Successfully converted {avi_path} to {mp4_path}")
        print(f"Original size: {os.path.getsize(avi_path) / (1024*1024):.2f} MB")
        print(f"Compressed/scaled size: {os.path.getsize(mp4_path) / (1024*1024):.2f} MB")
    else:
        print("Error: Conversion failed.")

if __name__ == '__main__':
    # Scale down the large video2 to 0.75x resolution so it fits under GitHub's 100MB limit
    convert_avi_to_mp4("runs/detect/predict-17/video2.avi", "video2_detected.mp4", scale=0.75)
    # Keep the smaller video at full size
    convert_avi_to_mp4("runs/detect/predict-18/video.avi", "video_detected.mp4", scale=1.0)
