import json,sys,ast
from pathlib import Path
src=Path('speed/measure.py').read_text().split('for r in ')[0]
exec(src)
expected=ast.dump(ast.parse(code.replace('read_owner','read_assignee')))
for run in sys.argv[1:]:
 for row in map(json.loads,open('speed/'+run+'.jsonl')):
    if row['case']!='rename':continue
    try: ok=ast.dump(ast.parse(row['text'].strip().removeprefix('```python').removesuffix('```').strip()))==expected
    except SyntaxError:ok=False
    print(run,row['r'],ok,len(row['ids']),round(row['wall'],3))
