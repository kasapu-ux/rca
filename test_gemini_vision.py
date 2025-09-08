import os
import google.generativeai as genai
from PIL import Image
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini API
api_key = os.getenv("GEMINI_API_KEY")
if not api_key or api_key == "your_gemini_api_key_here":
    print("No valid GEMINI_API_KEY found in environment")
    exit(1)

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-1.5-flash")

# Load the PDF page image
try:
    img = Image.open("page_1.png")
    print("Loaded PDF page image successfully")
    
    # Create prompt for material extraction
    prompt = """
    Analyze this technical drawing and extract the following information:
    
    1. Part number
    2. Material specification (look for any material information, including "black acrylic", "acrylic", "plastic", etc.)
    3. Finish specification
    4. Any other material-related information
    
    Pay special attention to:
    - The title block area (usually bottom right)
    - Any material callouts or specifications
    - Notes sections that might contain material information
    
    If you see "MATERIAL" or "FINISH" labels, look for the actual values next to them.
    
    Return the information in a structured format.
    """
    
    print("Sending image to Gemini for analysis...")
    response = model.generate_content([prompt, img])
    
    print("=== GEMINI VISION ANALYSIS ===")
    print(response.text)
    
except Exception as e:
    print(f"Error: {e}")
