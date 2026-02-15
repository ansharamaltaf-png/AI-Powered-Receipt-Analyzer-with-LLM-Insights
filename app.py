# professional_receipt_analyzer.py

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import streamlit as st
from PIL import Image
import cv2
import numpy as np
import pandas as pd
import easyocr
import matplotlib.pyplot as plt
import re
import openai

# -----------------------------
# OpenAI API Key (replace with your key)
# -----------------------------
openai.api_key = "Grok_Api_Key"

def generate_advice(prompt):
    response = openai.Completion.create(
        model="text-davinci-003",
        prompt=prompt,
        max_tokens=300,
        temperature=0.7
    )
    return response['choices'][0]['text']

# -----------------------------
# Streamlit App Config
# -----------------------------
st.set_page_config(
    page_title="🧾 Professional Receipt Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧾 Professional Receipt Analyzer & Budget Advisor")
st.markdown(
    """
    Upload your grocery receipt to get **automated OCR extraction**, **categorization**, 
    **spending analysis**, and **AI-driven budgeting advice**.
    """
)

# -----------------------------
# Upload Receipt
# -----------------------------
uploaded_file = st.file_uploader(
    "📤 Upload Receipt Image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"]
)

if uploaded_file:
    image = Image.open(uploaded_file)
    st.subheader("Original Receipt")
    st.image(image, use_column_width=True)

    # Convert to OpenCV format
    img_cv = np.array(image)

    # -----------------------------
    # Sidebar: Image Preprocessing Options
    # -----------------------------
    st.sidebar.header("Image Preprocessing Settings")
    h_value = st.sidebar.slider("Denoising Strength (h)", 0, 50, 30)
    clahe_clip = st.sidebar.slider("CLAHE Clip Limit", 1, 10, 2)
    threshold_val = st.sidebar.slider("Threshold Value", 50, 255, 150)
    blur_ksize = st.sidebar.slider("Blur Kernel Size", 1, 15, 3, step=2)

    # -----------------------------
    # Image Preprocessing
    # -----------------------------
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8,8))
    clahe_img = clahe.apply(gray)
    blur_img = cv2.GaussianBlur(clahe_img, (blur_ksize, blur_ksize), 0)
    _, thresh_img = cv2.threshold(blur_img, threshold_val, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # -----------------------------
    # Show Preprocessed Images
    # -----------------------------
    st.subheader("📸 Preprocessed Images")
    col1, col2, col3, col4 = st.columns(4)
    col1.image(gray, caption="Grayscale", use_column_width=True)
    col2.image(clahe_img, caption="CLAHE", use_column_width=True)
    col3.image(blur_img, caption="Blur / Denoise", use_column_width=True)
    col4.image(thresh_img, caption="Thresholded", use_column_width=True)

    # -----------------------------
   # -----------------------------
# OCR Extraction
# -----------------------------
st.subheader("📝 OCR Extracted Text")

import ssl
# Fix SSL certificate errors (Windows workaround)
ssl._create_default_https_context = ssl._create_unverified_context

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'], gpu=False)  # set gpu=True if you have CUDA

# Run OCR on thresholded image
ocr_result = reader.readtext(thresh_img, detail=0)
ocr_text = "\n".join(ocr_result)

# Display raw OCR text
st.text(ocr_text)

# -----------------------------
# Parse OCR Text into Structured Data
# -----------------------------
import re
data = []
# Regex: captures item name + price
pattern = r"([A-Za-z\s]+)\s+([\d.,]+)"

matches = re.findall(pattern, ocr_text)
for item_name, price in matches:
    try:
        price = float(price.replace(",", "").strip())
    except:
        price = 0.0
    data.append({"Item": item_name.strip(), "Price": price, "Quantity": 1})

df = pd.DataFrame(data)

st.subheader("📊 Structured Items Table")
st.dataframe(df)

# -----------------------------
# Categorize Expenses
# -----------------------------
categories_map = {
    "Snacks": ["chips", "cookies", "chocolate", "snack", "candy"],
    "Dairy": ["milk", "cheese", "yogurt", "butter", "eggs"],
    "Bakery": ["bread", "cake", "bun", "croissant"],
    "Meat": ["chicken", "beef", "pork", "fish"],
    "Beverages": ["juice", "soda", "tea", "coffee"],
    "Fruits & Vegetables": ["apple", "banana", "tomato", "potato"]
}

def categorize(item_name):
    item_lower = item_name.lower()
    for cat, keywords in categories_map.items():
        for kw in keywords:
            if kw in item_lower:
                return cat
    return "Others"

df['Category'] = df['Item'].apply(categorize)

# Calculate totals per category and percentages
category_totals = df.groupby('Category')['Price'].sum().reset_index()
category_totals['Percentage'] = (category_totals['Price'] / category_totals['Price'].sum()) * 100

st.subheader("💰 Spending by Category")
st.dataframe(category_totals)

# -----------------------------
# Pie Chart of Spending
# -----------------------------
st.subheader("📊 Spending Distribution Pie Chart")
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.pie(category_totals['Price'], labels=category_totals['Category'], autopct='%1.1f%%', startangle=90)
ax.axis('equal')
st.pyplot(fig)

from groq import Groq
import os
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("Grok_Api_Key"))

response = client.chat.completions.create(
    model="llama3-70b-8192",
    messages=[
        {"role": "user", "content": "Explain AI in simple words"}
    ]
)

print(response.choices[0].message.content)
