import fitz  # PyMuPDF
import re

# Detailed analysis of PDF content
pdf_path = 'data/input/PLA010_8.pdf'
print('=== DETAILED PDF ANALYSIS ===')

try:
    doc = fitz.open(pdf_path)
    extracted_text = ''
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text()
        if page_text:
            extracted_text += page_text + '\n'
    
    doc.close()
    
    print(f'Total text length: {len(extracted_text)}')
    print('\n=== FULL EXTRACTED TEXT ===')
    print(extracted_text)
    
    print('\n=== SEARCHING FOR MATERIAL INFORMATION ===')
    
    # Look for material-related patterns
    material_patterns = [
        r'material\s*:?\s*([^\n\r]+)',
        r'finish\s*:?\s*([^\n\r]+)',
        r'acrylic',
        r'black\s+acrylic',
        r'plastic',
        r'polymer',
        r'6061',
        r'aluminum',
        r'steel',
        r'brass',
        r'copper'
    ]
    
    text_lower = extracted_text.lower()
    for pattern in material_patterns:
        matches = re.finditer(pattern, text_lower, re.IGNORECASE)
        for match in matches:
            print(f'Found pattern "{pattern}": {match.group()}')
            # Get context around the match
            start = max(0, match.start() - 100)
            end = min(len(extracted_text), match.end() + 100)
            context = extracted_text[start:end]
            print(f'Context: ...{context}...')
            print('---')
    
    print('\n=== ANALYZING DRAWING STRUCTURE ===')
    lines = extracted_text.split('\n')
    for i, line in enumerate(lines):
        line = line.strip()
        if any(keyword in line.lower() for keyword in ['material', 'finish', 'spec', 'specification']):
            print(f'Line {i+1}: "{line}"')
            # Show surrounding lines
            for j in range(max(0, i-2), min(len(lines), i+3)):
                marker = '>>> ' if j == i else '    '
                print(f'{marker}Line {j+1}: "{lines[j].strip()}"')
            print('---')
    
    print('\n=== CHECKING FOR MISSING MATERIAL INFO ===')
    # Check if material field exists but is empty
    material_section = False
    for line in lines:
        if 'material' in line.lower():
            material_section = True
            print(f'Found material section: "{line}"')
            # Check next few lines for actual material
            idx = lines.index(line)
            for j in range(idx+1, min(len(lines), idx+5)):
                next_line = lines[j].strip()
                if next_line and not any(x in next_line.lower() for x in ['finish', 'drawn', 'approved', 'date']):
                    print(f'  Next line: "{next_line}"')
    
    if not material_section:
        print('No material section found in drawing')
    
except Exception as e:
    print(f'Error: {e}')
