import pandas as pd
import pytest
from crowdwatch.analysis import FEATURE_NAMES
from crowdwatch.ml import compare_random_forest


def test_random_forest_prevents_video_leakage(tmp_path):
    rows = []
    for source in range(6):
        for i in range(8):
            label = 'normal' if i < 4 else 'dispersion'
            row = {name: float(i) for name in FEATURE_NAMES}
            row.update(source_video=f'original_{source}', scope='global', label=label, rule_label=label)
            rows.append(row)
    csv = tmp_path/'annotations.csv'
    pd.DataFrame(rows).to_csv(csv,index=False)
    result = compare_random_forest(csv, tmp_path/'rf')
    for split in result['levels']['global']['splits']:
        assert not set(split['train_sources']) & set(split['test_sources'])
    assert 'rules' in result['levels']['global']


def test_random_forest_refuses_insufficient_sources(tmp_path):
    row = {name: 0 for name in FEATURE_NAMES}
    row.update(source_video='single_video',scope='global',label='normal')
    csv = tmp_path/'one.csv'
    pd.DataFrame([row]).to_csv(csv,index=False)
    with pytest.raises(ValueError,match='3 vidéos'):
        compare_random_forest(csv, tmp_path/'rf')
