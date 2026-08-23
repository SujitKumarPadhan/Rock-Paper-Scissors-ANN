import streamlit as st
import numpy as np
import cv2
import joblib
import tensorflow as tf

from PIL import Image
from skimage.feature import hog

from mediapipe import Image as MPImage
from mediapipe import ImageFormat
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Rock Paper Scissors - ANN",
    page_icon="✊",
    layout="wide"
)

# ============================================================
# PATHS
# ============================================================
MODEL_PATH = "models/rock_paper_scissors_ann.keras"
SCALER_PATH = "models/scaler.pkl"
LABEL_ENCODER_PATH = "models/label_encoder.pkl"
HAND_MODEL_PATH = "models/hand_landmarker.task"
# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model_and_objects():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    return model, scaler, label_encoder

model, scaler, label_encoder = load_model_and_objects()

# ============================================================
# HOG FEATURE EXTRACTION
# ============================================================
def extract_hog_features(image):
    # Resize to match training data
    image = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    
    # RGB -> GRAYSCALE
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # HOG
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )
    return features

# ============================================================
# PREDICTION FUNCTION
# ============================================================
def predict_image(image):
    features = extract_hog_features(image)
    features = features.reshape(1, -1)
    scaled_features = scaler.transform(features)
    
    probabilities = model.predict(scaled_features, verbose=0)[0]
    prediction_index = int(np.argmax(probabilities))
    
    predicted_class = label_encoder.inverse_transform([prediction_index])[0]
    confidence = float(probabilities[prediction_index]) * 100
    
    return predicted_class, confidence, probabilities

# ============================================================
# MEDIAPIPE HAND DETECTOR
# ============================================================
@st.cache_resource
def create_hand_detector():
    base_options = python.BaseOptions(model_asset_path=HAND_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    return detector

# ============================================================
# CREATE MASKED HAND CROP (WITH NATURAL WRIST & WHITE MARGIN)
# ============================================================
def create_masked_hand_crop(frame_rgb, hand_landmarks):
    frame_height, frame_width, _ = frame_rgb.shape

    points = []
    for landmark in hand_landmarks:
        x = min(int(landmark.x * frame_width), frame_width - 1)
        y = min(int(landmark.y * frame_height), frame_height - 1)
        points.append((x, y))

    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    x, y = min(x_coords), min(y_coords)
    w, h = max(x_coords) - x, max(y_coords) - y

    padding = 20
    x_min = max(0, x - padding)
    y_min = max(0, y - padding)
    x_max = min(frame_width, x + w + padding)
    
    # Increase y_max slightly, but not too much to avoid excessive background
    y_max = min(frame_height, y + h + int(h * 0.3)) 

    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),        
        (0, 5), (5, 6), (6, 7), (7, 8),        
        (5, 9), (9, 10), (10, 11), (11, 12),   
        (9, 13), (13, 14), (14, 15), (15, 16), 
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17)                                
    ]

    mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
    finger_thickness = max(12, int(w * 0.16))

    for connection in CONNECTIONS:
        p1 = points[connection[0]]
        p2 = points[connection[1]]
        cv2.line(mask, p1, p2, 255, thickness=finger_thickness)

    for point in points:
        cv2.circle(mask, point, radius=finger_thickness // 2, color=255, thickness=-1)

    palm_points = np.array([points[0], points[1], points[5], points[9], points[13], points[17]], dtype=np.int32)
    cv2.fillConvexPoly(mask, palm_points, 255)

    # 🚀 NEW FIX: Smooth, tapered wrist extension instead of a block
    wrist_x, wrist_y = points[0]
    left_palm_base = points[17]
    right_palm_base = points[1]
    
    # Extend points downwards
    extend_len = int(h * 0.4)
    wrist_left_extend = (max(0, left_palm_base[0] - 10), min(frame_height - 1, wrist_y + extend_len))
    wrist_right_extend = (min(frame_width - 1, right_palm_base[0] + 10), min(frame_height - 1, wrist_y + extend_len))
    
    # Create a polygon connecting the base of the palm down to the extended points
    wrist_poly = np.array([left_palm_base, right_palm_base, wrist_right_extend, wrist_left_extend], dtype=np.int32)
    cv2.fillConvexPoly(mask, wrist_poly, 255)

    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    white_bg = np.ones_like(frame_rgb) * 255
    mask_3d = mask[:, :, None] / 255.0
    masked_frame = (frame_rgb * mask_3d + white_bg * (1 - mask_3d)).astype(np.uint8)

    hand_crop_rect = masked_frame[y_min:y_max, x_min:x_max]

    if hand_crop_rect.size > 0:
        crop_h, crop_w, _ = hand_crop_rect.shape
        max_dim = max(crop_w, crop_h)
        margin = int(max_dim * 0.4)
        side_length = max_dim + (2 * margin)
        
        square_crop = np.ones((side_length, side_length, 3), dtype=np.uint8) * 255
        off_y = margin + (max_dim - crop_h) // 2
        off_x = margin + (max_dim - crop_w) // 2
        
        square_crop[off_y:off_y+crop_h, off_x:off_x+crop_w] = hand_crop_rect
        hand_crop = square_crop
    else:
        hand_crop = hand_crop_rect

    return hand_crop, x_min, y_min, x_max, y_max

# ============================================================
# TABS
# ============================================================
tab1, tab2 = st.tabs(["📤 Upload Image", "📷 Live Camera"])

# ============================================================
# TAB 1 - UPLOAD IMAGE
# ============================================================
with tab1:
    st.header("📤 Upload Image")
    uploaded_file = st.file_uploader("Upload a Rock, Paper or Scissors image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        image_array = np.array(image)
        
        st.image(image, caption="Uploaded Image", width=400)
        
        if st.button("🔮 Predict Image", key="predict_upload"):
            prediction, confidence, probabilities = predict_image(image_array)
            prediction_lower = prediction.lower()
            
            if prediction_lower == "paper":
                st.success("🖐️ Prediction: PAPER")
            elif prediction_lower == "rock":
                st.success("✊ Prediction: ROCK")
            elif prediction_lower == "scissors":
                st.success("✌️ Prediction: SCISSORS")
            else:
                st.success(f"Prediction: {prediction.upper()}")
                
            st.metric("Confidence", f"{confidence:.2f}%")
            
            st.subheader("Class Probabilities")
            for i, class_name in enumerate(label_encoder.classes_):
                probability = probabilities[i] * 100
                st.write(f"{class_name.capitalize()}: {probability:.2f}%")

# ============================================================
# TAB 2 - LIVE CAMERA
# ============================================================
with tab2:
    st.header("📷 Live Camera")
    st.info("Show your complete hand clearly inside the camera frame.")
    
    camera_image = st.camera_input("Take a picture using your camera", key="live_camera")
    
    if camera_image is not None:
        camera_pil = Image.open(camera_image).convert("RGB")
        frame_rgb = np.array(camera_pil)
        
        try:
            detector = create_hand_detector()
            mp_image = MPImage(image_format=ImageFormat.SRGB, data=frame_rgb)
            detection_result = detector.detect(mp_image)
            
            if detection_result.hand_landmarks:
                hand_landmarks = detection_result.hand_landmarks[0]
                
                hand_crop, x_min, y_min, x_max, y_max = create_masked_hand_crop(frame_rgb, hand_landmarks)

                if hand_crop is not None and hand_crop.size > 0:
                    prediction, confidence, probabilities = predict_image(hand_crop)
                    
                    display_frame = frame_rgb.copy()
                    
                    cv2.rectangle(display_frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 4)
                    
                    text = f"{prediction.upper()} {confidence:.1f}%"
                    cv2.putText(
                        display_frame, text, 
                        (x_min, max(y_min - 15, 35)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3
                    )
                    
                    st.image(display_frame, caption="Detected Hand + Prediction", width=700)
                    
                    prediction_lower = prediction.lower()
                    if prediction_lower == "paper":
                        st.success("🖐️ Prediction: PAPER")
                    elif prediction_lower == "rock":
                        st.success("✊ Prediction: ROCK")
                    elif prediction_lower == "scissors":
                        st.success("✌️ Prediction: SCISSORS")
                    else:
                        st.success(f"Prediction: {prediction.upper()}")
                        
                    st.metric("Confidence", f"{confidence:.2f}%")
                    
                    st.subheader("Class Probabilities")
                    for i, class_name in enumerate(label_encoder.classes_):
                        probability = probabilities[i] * 100
                        st.write(f"{class_name.capitalize()}: {probability:.2f}%")
                        
                    st.subheader("🔍 Image Actually Sent to Model")
                    st.image(hand_crop, caption="Square Canvas + Tapered Wrist + White Margin", width=350)
                else:
                    st.warning("Hand crop failed. Please position your hand clearly.")

            else:
                st.warning("❌ No hand detected. Please show your complete hand clearly.")
                
        except Exception as e:
            st.error(f"Camera processing error: {e}")

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("🤖 Model Information")
    st.write("**Model:** ANN")
    st.write("**Classes:**")
    for class_name in label_encoder.classes_:
        st.write(f"• {class_name.capitalize()}")
    st.write("**Input Features:** 1764")
    st.write("**Test Accuracy:** 76.88%")
    st.write("**Image Size:** 64 × 64")
    st.write("**Feature Extraction:** HOG")
    st.write("**Hand Detection:** MediaPipe")
    st.write("**Live Preprocessing:** Tapered Wrist -> Centered Margin -> Skeleton Mask -> HOG")