import csv

print('=== LLM Model Results (Mock Implementation) ===')
with open('results/direct_llm_results.csv', 'r') as f:
    reader = csv.DictReader(f)
    results = list(reader)

print(f'Total stories: {len(results)}')
predicted = [int(row['predicted_label']) for row in results]
actual = [int(row['actual_label']) for row in results]

correct = sum(1 for p, a in zip(predicted, actual) if p == a)
accuracy = correct / len(results) * 100

print(f'Accuracy: {accuracy:.1f}% ({correct}/{len(results)})')
print(f'Predicted distribution: {predicted.count(0)} zeros, {predicted.count(1)} ones')
print(f'Actual distribution: {actual.count(0)} zeros, {actual.count(1)} ones')

print('\n=== Sample Results ===')
for i, row in enumerate(results):
    if i < 5:  # Show first 5
        status = '✓' if int(row['predicted_label']) == int(row['actual_label']) else '✗'
        print(f'{status} Story {row["story_id"]:>3}: predicted={row["predicted_label"]}, actual={row["actual_label"]}')

print('\n=== Inconsistent Stories (Label 0) ===')
inconsistent_results = [row for row in results if int(row['actual_label']) == 0]
for row in inconsistent_results[:5]:  # Show first 5 inconsistent
    status = '✓' if int(row['predicted_label']) == int(row['actual_label']) else '✗'
    print(f'{status} Story {row["story_id"]:>3}: predicted={row["predicted_label"]}, actual={row["actual_label"]}')

print(f'\nInconsistent detection: {sum(1 for row in inconsistent_results if int(row["predicted_label"]) == 1)}/{len(inconsistent_results)} correctly identified')

print('\n=== Consistent Stories (Label 1) ===')
consistent_results = [row for row in results if int(row['actual_label']) == 1]
for row in consistent_results[:5]:  # Show first 5 consistent
    status = '✓' if int(row['predicted_label']) == int(row['actual_label']) else '✗'
    print(f'{status} Story {row["story_id"]:>3}: predicted={row["predicted_label"]}, actual={row["actual_label"]}')

print(f'\nConsistent detection: {sum(1 for row in consistent_results if int(row["predicted_label"]) == 0)}/{len(consistent_results)} correctly identified')