import fitz  # PyMuPDF
import os

# Try to extract text directly from PDF using PyMuPDF
pdf_path = 'data/input/PLA010_8.pdf'
print('Attempting to extract text from PDF using PyMuPDF...')

try:
    doc = fitz.open(pdf_path)
    extracted_text = ''
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text()
        if page_text:
            extracted_text += page_text + '\n'
        print(f'Page {page_num + 1} text length: {len(page_text)}')
    
    doc.close()
    
    print(f'Total extracted text length: {len(extracted_text)}')
    print('First 1000 characters of extracted text:')
    print(extracted_text[:1000])
    print('...')
    print('Last 1000 characters of extracted text:')
    print(extracted_text[-1000:])
    
    # Search for material-related terms
    text_lower = extracted_text.lower()
    material_terms = ['material', 'acrylic', 'black', 'plastic', 'polymer', 'spec', 'specification']
    print('\nSearching for material-related terms:')
    for term in material_terms:
        if term in text_lower:
            print(f'Found "{term}" in text')
            # Find context around the term
            idx = text_lower.find(term)
            context = extracted_text[max(0, idx-50):idx+50]
            print(f'Context: ...{context}...')
    
except Exception as e:
    print(f'Error: {e}')
