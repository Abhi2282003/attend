import streamlit as st
import pandas as pd
import numpy as np
import pytesseract
import cv2
import re
from datetime import datetime
from PIL import Image
from io import BytesIO
import os

st.set_page_config(page_title="ID OCR — Name • PRN • Department", page_icon="🪪", layout="centered")

st.title("🪪 ID Scanner (Name • PRN • Department)")
st.caption("Click a photo or upload an ID card image. We'll OCR it, auto-fill fields, and you can correct before saving.")

DATA_FILE = "records.csv"

# Ensure CSV exists
if not os.path.exists(DATA_FILE):
    pd.DataFrame(columns=["Timestamp","Name","PRN","Department","Raw_OCR"]).to_csv(DATA_FILE, index=False)

# --- Helpers ---
def pil_to_cv2(image: Image.Image):
    arr = np.array(image.convert("RGB"))
    arr = arr[:, :, ::-1]  # RGB -> BGR for OpenCV
    return arr

def preprocess_for_ocr(cv_img):
    # Resize (if small) for better OCR
    h, w = cv_img.shape[:2]
    scale = 1.0
    if max(h, w) < 1000:
        scale = 1000.0 / max(h, w)
        cv_img = cv2.resize(cv_img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    # Light denoise + contrast
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    gray = cv2.convertScaleAbs(gray, alpha=1.35, beta=10)

    # Adaptive threshold to handle uneven lighting
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 11)

    # Morph to close small gaps
    kernel = np.ones((2,2), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)

    return th

def parse_fields(text: str):
    # Normalize
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    joined = "\n".join(lines)

    # PRN
    prn = None
    for pat in [
        r"\bPRN[:\- ]*([A-Za-z0-9\-\/]{6,})",
        r"\bRoll(?:\s*No\.?)?[:\- ]*([A-Za-z0-9\-\/]{6,})",
        r"\bID(?:\s*No\.?)?[:\- ]*([A-Za-z0-9\-\/]{6,})",
    ]:
        m = re.search(pat, joined, flags=re.IGNORECASE)
        if m:
            prn = m.group(1).strip()
            break
    if not prn:
        # fallback: long alphanumeric blob (8+)
        m = re.search(r"\b[0-9A-Z]{8,}\b", joined, flags=re.IGNORECASE)
        if m:
            prn = m.group(0).strip()

    # Department
    dept = None
    m = re.search(r"(Department|Dept|Programme|Program|Course)[:\- ]+([A-Za-z &/.\-]{2,})",
                  joined, flags=re.IGNORECASE)
    if m:
        dept = m.group(2).strip()
    else:
        # heuristic keyword match
        dept_candidates = [
            "Computer", "CSE", "IT", "AIML", "AI", "Data Science", "ENTC",
            "Mechanical", "Civil", "ECE", "EEE", "Biotech", "Chemical", "MBA", "BBA"
        ]
        for d in dept_candidates:
            if re.search(rf"\b{re.escape(d)}\b", joined, flags=re.IGNORECASE):
                dept = d
                break

    # Name
    name = None
    m = re.search(r"(?:Student\s*Name|Name)[:\- ]+([A-Z][A-Za-z .\-]{2,})", joined)
    if m:
        name = m.group(1).strip()
    else:
        # guess: early line with 2–4 words, mostly alphabetic, not containing typical labels
        bad_words = {"id","department","dept","prn","roll","program","programme","course","blood","dob","address"}
        candidates = []
        for l in lines[:8]:
            lower = l.lower()
            if any(b in lower for b in bad_words):
                continue
            words = l.split()
            if 2 <= len(words) <= 4 and sum(ch.isalpha() for ch in l) >= 6:
                candidates.append(l)
        if candidates:
            # Title case the best guess
            name = candidates[0].title()

    return (name or ""), (prn or ""), (dept or "")

# --- UI ---
with st.expander("📷 Add/Upload Image", expanded=True):
    cam_img = st.camera_input("Take a photo from your device camera (mobile works best).", label_visibility="visible")
    up_img = st.file_uploader("…or upload an image (JPG/PNG).", type=["png","jpg","jpeg"])

img = None
if cam_img:
    img = Image.open(cam_img)
elif up_img:
    img = Image.open(up_img)

extracted = {"Name": "", "PRN": "", "Department": ""}
raw_text = ""

if img is not None:
    st.image(img, caption="Input image", use_column_width=True)
    cv_img = pil_to_cv2(img)
    pre = preprocess_for_ocr(cv_img)

    # OCR
    config = "--oem 3 --psm 6"
    raw_text = pytesseract.image_to_string(pre, config=config, lang="eng")

    name, prn, dept = parse_fields(raw_text)
    extracted = {"Name": name, "PRN": prn, "Department": dept}

    with st.expander("🔎 OCR Text (for debugging)", expanded=False):
        st.text_area("Raw OCR", raw_text, height=200)

st.subheader("📝 Review & Save")
df = pd.read_csv(DATA_FILE)

# Hard limit of 3000 records (can be changed)
LIMIT = 3000
reached_limit = len(df) >= LIMIT
if reached_limit:
    st.warning(f"Record limit reached ({LIMIT}). Disable limit in code to continue adding.")

with st.form("save_form", clear_on_submit=False):
    name = st.text_input("Name", value=extracted["Name"])
    prn = st.text_input("PRN", value=extracted["PRN"])
    dept = st.text_input("Department", value=extracted["Department"])

    cols = st.columns(2)
    with cols[0]:
        submit = st.form_submit_button("✅ Save", disabled=reached_limit)
    with cols[1]:
        clear = st.form_submit_button("🧹 Clear fields")

if 'last_saved' not in st.session_state:
    st.session_state['last_saved'] = None

if submit and not reached_limit:
    if not name.strip() or not prn.strip() or not dept.strip():
        st.error("Please fill all fields before saving.")
    else:
        new_row = {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Name": name.strip(),
            "PRN": prn.strip(),
            "Department": dept.strip(),
            "Raw_OCR": raw_text,
        }
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(DATA_FILE, index=False)
        st.session_state['last_saved'] = new_row
        st.success(f"Saved: {name} • {prn} • {dept}")

if clear:
    st.experimental_rerun()

st.divider()

st.subheader("📦 Data")
st.caption("Download or review recent entries.")
st.download_button("⬇️ Download CSV", data=open(DATA_FILE, "rb").read(), file_name="records.csv", mime="text/csv")
st.dataframe(df.tail(10), use_container_width=True)

st.info("Tip: For higher accuracy, use well-lit, flat photos. If your ID layout is fixed, we can add template-based cropping for even better results.")
