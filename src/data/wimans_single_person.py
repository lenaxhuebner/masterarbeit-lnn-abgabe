"""Single-person activity labels, retaining the original random-split policy."""
import csv
from collections import Counter

ACTIVITIES = ['nothing', 'walk', 'rotation', 'jump', 'wave', 'lie_down', 'pick_up', 'sit_down', 'stand_up']


def prepare_single_person(annotation):
    from sklearn.model_selection import train_test_split
    with open(annotation, encoding='utf-8-sig') as handle:
        rows = [r for r in csv.DictReader(handle) if r['environment'] == 'classroom'
                and r['wifi_band'] == '5' and r['number_of_users'] == '1']
    samples = {}
    for row in rows:
        present = [(i, row[f'user_{i}_activity']) for i in range(1, 7) if row[f'user_{i}_activity']]
        if len(present) != 1:
            raise ValueError(f"Invalid single-person annotation: {row['label']}")
        person, activity = present[0]
        samples[row['label']] = {'activity': activity, 'target': ACTIVITIES.index(activity), 'person': person}
    train, test = train_test_split(list(samples), test_size=.2, shuffle=True, random_state=39)
    counts = {part: dict(Counter(samples[name]['activity'] for name in names))
              for part, names in [('train', train), ('test', test)]}
    split = {'random_state': 39, 'test_size': .2, 'stratify': None, 'train': train, 'test': test,
             'class_counts': counts, 'activities': ACTIVITIES}
    return samples, split
