import os
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

# Set page layout to wide for better side-by-side image viewing
st.set_page_config(page_title="Sheep Pose Estimation Viewer", layout="wide")

st.title("🐑 Dynamic Sheep Pose Estimation App")
st.markdown("Upload an image of a sheep to detect its posture (Grazing, Running, Sitting) and map its 25-point anatomical skeleton.")

# --- 1. CACHE & LOAD MODEL ---
# @st.cache_resource ensures the heavy PyTorch model only loads once into memory
@st.cache_resource
def load_pose_model(weights_path):
    return YOLO(weights_path)

# Default local path for your weights file
DEFAULT_WEIGHTS = "best.pt"

# Allow user to specify a custom path if running locally or inside Colab
weights_input = st.sidebar.text_input("Path to best.pt weights:", DEFAULT_WEIGHTS)
conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.1, max_value=1.0, value=0.4, step=0.05)

if not os.path.exists(weights_input):
    st.error(f"❌ Could not find model weights at `{weights_input}`. Please place your trained `best.pt` file in the app directory.")
    st.stop()

model = load_pose_model(weights_input)
st.sidebar.success("✅ Model loaded successfully!")

# --- 2. SKELETON TOPOLOGY MAPPING ---
# Dynamic mapping of skeletons per class (0-indexed Python format)
skeletons_by_class = {
    0: [  # Grazing
        (3, 7), (2, 3), (2, 5), (1, 2), (3, 6), (0, 1), (3, 4), (7, 8), 
        (6, 9), (8, 10), (9, 11), (11, 12), (12, 13), (10, 14), (14, 15), 
        (2, 16), (5, 17), (16, 18), (18, 19), (19, 20), (20, 21), (17, 22), 
        (22, 23), (23, 24)
    ],
    1: [  # Running
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (12, 14), (7, 8), 
        (2, 9), (10, 11), (11, 12), (3, 13), (6, 7), (2, 15), 
        (15, 16), (16, 17), (17, 18), (18, 19), (19, 20), (3, 20), (20, 21), (21, 22), 
        (22, 23), (23, 24)
    ],
    2: [  # Sitting
        (12, 22), (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (0, 6), (21, 24), 
        (7, 8), (8, 9), (9, 10), (10, 11), (7, 6), (0, 12), (12, 13), (13, 14), 
        (14, 15), (15, 16), (16, 17), (12, 18), (18, 19), (19, 20), (20, 21), 
        (22, 23), (11, 4)
    ]
}

# --- 3. FILE UPLOADER & PROCESSING ---
uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert uploaded file to an OpenCV image array
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    
    # Handle PNG transparent channels by converting to RGB
    if len(img_array.shape) == 3 and img_array.shape[-1] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    elif len(img_array.shape) == 2:
        # Handle grayscale images just in case
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    
    # Make a processing copy (OpenCV uses BGR, so we convert RGB -> BGR for drawing)
    proc_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Run Inference
    with st.spinner("Analyzing sheep posture and keypoints..."):
        results = model(proc_img, conf=conf_threshold)[0]
    
    detected_count = 0
    if results.boxes is not None and len(results.boxes) > 0:
        detected_count = len(results.boxes)
        keypoints_batch = results.keypoints.data.cpu().numpy()
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        confidences = results.boxes.conf.cpu().numpy()
        
        # Draw dynamic skeletons for each detected sheep
        for sheep_kpts, cls_id, box_conf in zip(keypoints_batch, class_ids, confidences):
            pose_name = results.names[cls_id]
            skeleton_bones = skeletons_by_class.get(cls_id, skeletons_by_class[0])
            
            # 1. DRAW BONES (Neon Green Lines)
            for bone in skeleton_bones:
                pt1_idx, pt2_idx = bone
                if pt1_idx < len(sheep_kpts) and pt2_idx < len(sheep_kpts):
                    x1, y1, conf1 = sheep_kpts[pt1_idx]
                    x2, y2, conf2 = sheep_kpts[pt2_idx]
                    
                    if conf1 > conf_threshold and conf2 > conf_threshold:
                        cv2.line(proc_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                        
            # 2. DRAW JOINTS (Red Dots)
            for pt in sheep_kpts:
                x, y, conf = pt
                if conf > conf_threshold:
                    cv2.circle(proc_img, (int(x), int(y)), 5, (0, 0, 255), -1)
            
            # Optional: Add posture label at the top-left of the detection
            if len(sheep_kpts) > 0:
                first_pt = sheep_kpts[0]
                cv2.putText(proc_img, f"{pose_name} ({box_conf:.2f})", 
                            (int(first_pt[0])-20, int(first_pt[1])-20), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Convert finished BGR image back to RGB for Streamlit rendering
    render_img = cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB)
    
    # --- 4. RENDER UI ---
    st.subheader(f"Detections Found: `{detected_count}`")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Original Image")
        st.image(image, use_container_width=True)
    
    with col2:
        st.markdown("#### Pose & Skeleton Prediction")
        st.image(render_img, use_container_width=True)

    # Display raw tensor data in an expandable tab for verification
    with st.expander("🔬 View Raw Keypoint Coordinates"):
        if detected_count > 0:
            for idx, (cls_id, kpts) in enumerate(zip(class_ids, keypoints_batch)):
                st.markdown(f"**Sheep #{idx+1} (`{results.names[cls_id]}`)**")
                st.dataframe(kpts, column_config={"0": "X", "1": "Y", "2": "Confidence"})
