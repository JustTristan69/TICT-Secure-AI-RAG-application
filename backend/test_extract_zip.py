import io
import zipfile
import sys
sys.path.insert(0, '.')
from app.analysis.project_analyzer import extract_project

# Create a simple ZIP file in memory
zip_buffer = io.BytesIO()
with zipfile.ZipFile(zip_buffer, 'w') as zf:
    zf.writestr('test.py', 'print("hello world")')
    zf.writestr('README.md', '# Test Project\n\nThis is a test.')

zip_content = zip_buffer.getvalue()
print(f'ZIP size: {len(zip_content)} bytes')

# Test extract_project
try:
    files, limited = extract_project('test.zip', zip_content)
    print(f'Extracted {len(files)} files:')
    for path, text in files:
        print(f'  {path}: {text[:50]}...')
    print(f'Limited: {limited}')
except Exception as e:
    print(f'Error: {type(e).__name__}: {e}')
    import traceback
    traceback.print_exc()