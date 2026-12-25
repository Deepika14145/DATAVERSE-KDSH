import json

print('=== Stories with Label 1 (Inconsistent) ===')
with open('data/raw/novel_backstories_corrected.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line.strip())
        if data['label'] == 1:
            print(f'Story {data["story_id"]}: {data["short_description"]}')
            print(f'  Novel preview: {data["novel"][:100]}...')
            print(f'  Backstory preview: {data["backstory"][:100]}...')
            print()