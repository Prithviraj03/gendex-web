import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load the model once (cached to prevent reloading on every frame)
@st.cache_resource
def load_gendex_model():
    # Make sure your model file is named 'gendex.model'
    model = load_model('gendex.h5')
    return model

# Load the face detector xml
try:
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_alt.xml')
    model = load_gendex_model()
    classes = ['man', 'woman']
except Exception as e:
    st.error(f"Error loading files: {e}")

class VideoProcessor(VideoTransformerBase):
    def transform(self, frame):
        # Convert the frame to a numpy array (OpenCV format)
        img = frame.to_ndarray(format="bgr24")
        
        # 1. Face Detection
        # We use grayscale for detection because it's faster
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        # 2. Loop through every face found
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Crop the face
            face_crop = img[y:y+h, x:x+w]
            
            # Safety check: if crop is too small, skip it
            if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                continue
                
            # 3. Preprocessing (MUST MATCH TRAIN.PY EXACTLY)
            # Resize to 96x96
            face_crop = cv2.resize(face_crop, (96, 96))
            # Normalize to 0-1 range
            face_crop = face_crop.astype("float") / 255.0
            # Convert to array and add batch dimension
            face_crop = np.expand_dims(face_crop, axis=0)
            
            # 4. Predict
            conf = model.predict(face_crop)[0]
            idx = np.argmax(conf)
            label = classes[idx]
            
            # format the label with confidence: "woman: 98.5%"
            label_text = "{}: {:.2f}%".format(label, conf[idx] * 100)

            # Write label above the face
            Y = y - 10 if y - 10 > 10 else y + 10
            cv2.putText(img, label_text, (x, Y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return img

st.title("User's Gender Detection Web App")
st.write("Turn on the webcam!")

webrtc_streamer(key="gendex", video_processor_factory=VideoProcessor)