import json

print("=== Dataset Label Analysis ===")
labels = []
with open('data/raw/novel_backstories_corrected.jsonl', 'r') as f:
    for i, line in enumerate(f):
        data = json.loads(line.strip())
        labels.append(data['label'])
        if i < 3 or i > 16:  # Show first 3 and last 3
            desc = data['short_description'][:50] + '...' if len(data['short_description']) > 50 else data['short_description']
            print(f'Story {data["story_id"]:>3}: label={data["label"]}, desc="{desc}"')

print(f"\n=== Summary ===")
print(f'Total stories: {len(labels)}')
print(f'Label 0 (consistent): {labels.count(0)}')
print(f'Label 1 (inconsistent): {labels.count(1)}')
print(f'Distribution: {labels.count(0)/len(labels)*100:.1f}% consistent, {labels.count(1)/len(labels)*100:.1f}% inconsistent')

# Check if the issue is with the model's predictions
print(f"\n=== Checking recent results ===")
try:
    import csv
    with open('results/pathway_test.csv', 'r') as f:
        reader = csv.DictReader(f)
        results = list(reader)
        predicted_labels = [int(row['predicted_label']) for row in results]
        actual_labels = [int(row['actual_label']) for row in results]

    print(f'Results file has {len(results)} entries')
    print(f'Predicted labels: {predicted_labels[:5]}...')  # First 5
    print(f'Actual labels: {actual_labels[:5]}...')  # First 5
    print(f'Unique predicted: {set(predicted_labels)}')
    print(f'Unique actual: {set(actual_labels)}')

except FileNotFoundError:
    print("No recent results file found")