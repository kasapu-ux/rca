import fitz  # PyMuPDF
from PIL import Image
import io

# Check if material info might be in images within the PDF
pdf_path = 'data/input/PLA010_8.pdf'
print('=== CHECKING FOR IMAGES IN PDF ===')

try:
    doc = fitz.open(pdf_path)
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        print(f'\nPage {page_num + 1}:')
        
        # Get page as image
        mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        
        # Save the page image for inspection
        with open(f'page_{page_num + 1}.png', 'wb') as f:
            f.write(img_data)
        print(f'Saved page image as page_{page_num + 1}.png')
        
        # Look for embedded images
        image_list = page.get_images()
        print(f'Found {len(image_list)} embedded images')
        
        for img_index, img in enumerate(image_list):
            xref = img[0]
            pix = fitz.Pixmap(doc, xref)
            if pix.n - pix.alpha < 4:  # GRAY or RGB
                img_filename = f'embedded_image_{page_num + 1}_{img_index}.png'
                pix.save(img_filename)
                print(f'Saved embedded image as {img_filename}')
            pix = None
    
    doc.close()
    print('\nImages saved. You can manually inspect them to see if material info is visible.')
    
except Exception as e:
    print(f'Error: {e}')
