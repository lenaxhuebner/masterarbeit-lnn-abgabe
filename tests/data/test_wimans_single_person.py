import csv

from src.data.wimans_single_person import prepare_single_person, ACTIVITIES


def test_single_person_split_excludes_absence_and_ignores_identity(tmp_path):
    fields = ['label', 'environment', 'wifi_band', 'number_of_users'] + [f'user_{i}_activity' for i in range(1,7)]
    path = tmp_path / 'annotation.csv'
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(45):
            person = 1 + i % 6
            writer.writerow({'label': f'single_{i}', 'environment': 'classroom', 'wifi_band': '5',
                             'number_of_users': '1', f'user_{person}_activity': ACTIVITIES[i % 9]})
        writer.writerow({'label': 'empty', 'environment': 'classroom', 'wifi_band': '5', 'number_of_users': '0'})
        writer.writerow({'label': 'multi', 'environment': 'classroom', 'wifi_band': '5', 'number_of_users': '2',
                         'user_1_activity': 'walk', 'user_2_activity': 'jump'})
    samples, split = prepare_single_person(path)
    assert len(samples) == 45
    assert len(split['train']) == 36 and len(split['test']) == 9
    assert set(split['train']).isdisjoint(split['test'])
    assert set(split['train']) | set(split['test']) == set(samples)
    assert split == prepare_single_person(path)[1]
    assert {r['target'] for r in samples.values()} == set(range(9))
    assert samples['single_0']['target'] == samples['single_9']['target'] == 0
    assert samples['single_0']['person'] != samples['single_9']['person']
