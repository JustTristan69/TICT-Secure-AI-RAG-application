import sys
sys.path.insert(0, '.')
from app.analysis.project_analyzer import extract_project

# Test with plain text file
content = b'print("hello world")'
try:
    files, limited = extract_project('test.py', content)
    print(f'Extracted {len(files)} files:')
    for path, text in files:
        print(f'  {path}: {text[:50]}...')
    print(f'Limited: {limited}')
except Exception as e:
    print(f'Error: {type(e).__name__}: {e}')
    import traceback
    traceback.print_exc()