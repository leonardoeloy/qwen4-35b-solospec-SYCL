from q4bench import P
import json
for f in sorted(P.glob('trials/*/probe-*.jsonl')):
    print(f.parent.name,f.stem)
    for line in f.read_text().splitlines():
        row=json.loads(line)
        t=row['timings']
        print(f"{row['case']:6} {t['predicted_per_second']:5.1f} t/s, {1000*row['wall']:5.0f} ms, accepted {t.get('draft_n_accepted',0)}/{t.get('draft_n',0)}, generated {t['predicted_n']}")
