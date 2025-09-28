from PIL import Image
import pytesseract

# Point to tesseract.exe
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Try OCR on an ID card image
text = pytesseract.image_to_string(Image.open(r"id_cards\241355_V_Likitha.png"), lang="eng")

print("---- OCR Output ----")
print(text)
