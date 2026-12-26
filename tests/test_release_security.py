"""Release gates; run with pytest in an isolated environment, never production."""
import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'app.py'

def test_upload_directory_not_public():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) and target.slice.value == 'UPLOAD_FOLDER':
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        assert not node.value.value.replace('\\', '/').startswith('static/'), 'Uploads must not be publicly served'

def test_logout_not_get():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'logout':
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == 'route':
                    methods = next((ast.literal_eval(k.value) for k in dec.keywords if k.arg == 'methods'), ['GET'])
                    assert 'GET' not in methods and 'POST' in methods
                    return
    raise AssertionError('Logout route not found')
