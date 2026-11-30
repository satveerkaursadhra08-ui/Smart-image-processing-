
import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Smart Image Processing Studio",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Smart Image Processing Studio")
st.markdown("### Explore Computer Vision with interactive image processing")
st.write(
    "Upload an image and experiment with different image-processing "
    "techniques using OpenCV."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    img_rgb = np.array(image)
    img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    st.sidebar.title("⚙️ Image Processing")
    
    technique = st.sidebar.selectbox(
        "Choose a technique",
        [
            "Original Image",
            "Grayscale",
            "Gaussian Blur",
            "Canny Edge Detection",
            "Thresholding",
            "Contour Detection"
        ]
    )

    result = img.copy()

    if technique == "Grayscale":
        result = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    elif technique == "Gaussian Blur":
        blur_size = st.sidebar.slider(
            "Blur intensity",
            min_value=3,
            max_value=21,
            value=7,
            step=2
        )
        result = cv2.GaussianBlur(
            img, (blur_size, blur_size), 0
        )

    elif technique == "Canny Edge Detection":
        lower = st.sidebar.slider(
            "Lower threshold", 0, 255, 80
        )
        upper = st.sidebar.slider(
            "Upper threshold", 0, 255, 160
        )

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        result = cv2.Canny(gray, lower, upper)

    elif technique == "Thresholding":
        threshold_value = st.sidebar.slider(
            "Threshold value", 0, 255, 127
        )

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        _, result = cv2.threshold(
            gray,
            threshold_value,
            255,
            cv2.THRESH_BINARY
        )

    elif technique == "Contour Detection":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = img.copy()
        cv2.drawContours(
            result,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        st.sidebar.success(
            f"Contours detected: {len(contours)}"
        )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🖼️ Original Image")
        st.image(img_rgb, use_container_width=True)

    with col2:
        st.subheader(f"✨ {technique}")

        if result.ndim == 2:
            st.image(result, clamp=True, use_container_width=True)
        else:
            result_rgb = cv2.cvtColor(
                result, cv2.COLOR_BGR2RGB
            )
            st.image(result_rgb, use_container_width=True)

    # Convert result to downloadable PNG
    if result.ndim == 2:
        output_image = Image.fromarray(result)
    else:
        output_image = Image.fromarray(
            cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        )

    import io

    buffer = io.BytesIO()
    output_image.save(buffer, format="PNG")

    st.download_button(
        label="⬇️ Download Processed Image",
        data=buffer.getvalue(),
        file_name="processed_image.png",
        mime="image/png"
    )

else:
    st.info("👆 Upload an image to start.")

    st.markdown("""
    ### Features

    - 🖤 Grayscale conversion
    - 🌫️ Gaussian Blur
    - ✨ Canny Edge Detection
    - ⚫ Binary Thresholding
    - 🟢 Contour Detection
    - 📥 Download processed images

    **Built using Python, OpenCV, NumPy and Streamlit.**
    """)
