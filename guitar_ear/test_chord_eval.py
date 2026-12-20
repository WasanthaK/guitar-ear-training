"""Tests for guitar_ear/chord_eval.py (CHORD-01 chord score)."""
import json

import pytest

import guitar_ear.chord_eval as ce


def chord_ann(rows, source):
    return {'namespace': 'chord', 'annotation_metadata': {'data_source': source},
            'data': [{'time': t, 'duration': d, 'value': v, 'confidence': None} for t, d, v in rows]}


JAM = {'annotations': [
    {'namespace': 'note_midi', 'data': []},
    chord_ann([(0.0, 2.0, 'C:maj'), (2.0, 2.0, 'A:min7'), (4.0, 2.0, 'G:7')], 'instructed'),
    chord_ann([(0.0, 2.0, 'C:maj'), (2.0, 2.0, 'A:min'), (4.0, 2.0, 'G:maj')], 'performed'),
]}


def test_product_labels_to_harte():
    assert ce.product_label_to_harte('C#maj7') == 'C#:maj7'
    assert ce.product_label_to_harte('Bbm7') == 'Bb:min7'
    assert ce.product_label_to_harte('Am') == 'A:min'
    assert ce.product_label_to_harte('G') == 'G:maj'
    assert ce.product_label_to_harte('Ebsus4') == 'Eb:sus4'
    assert ce.product_label_to_harte('N') == 'N'
    with pytest.raises(ValueError):
        ce.product_label_to_harte('Hm')


def test_annotations_keep_both_and_their_sources():
    anns = ce.chord_annotations(JAM)
    assert [a['data_source'] for a in anns] == ['instructed', 'performed']
    assert anns[0]['labels'] == ['C:maj', 'A:min7', 'G:7']
    assert anns[1]['intervals'][2] == [4.0, 6.0]


def test_perfect_and_partial_scores():
    anns = ce.chord_annotations(JAM)
    est = [{'start': 0, 'end': 2, 'label': 'C'}, {'start': 2, 'end': 4, 'label': 'Am'}, {'start': 4, 'end': 6, 'label': 'G'}]
    rows = {r['data_source']: r for r in ce.score_clip(anns, est, 6.0)}
    assert rows['performed']['majmin'] == pytest.approx(1.0)
    assert rows['instructed']['root'] == pytest.approx(1.0)
    assert rows['instructed']['sevenths'] < 1.0  # Am vs A:min7, G vs G:7
    wrong = [{'start': 0, 'end': 6, 'label': 'F#'}]
    assert ce.score_clip(anns, wrong, 6.0)[1]['root'] == pytest.approx(0.0)


def test_excerpt_window_shifts_reference():
    anns = ce.chord_annotations(JAM)
    est = [{'start': 0, 'end': 2, 'label': 'Am'}]
    rows = ce.score_clip(anns, est, 2.0, t0=2.0)
    assert rows[1]['majmin'] == pytest.approx(1.0)


def test_refs_and_score_end_to_end(tmp_path):
    gs = tmp_path / 'gs' / 'annotation'
    gs.mkdir(parents=True)
    (gs / '00_Test-1-C_comp.jams').write_text(json.dumps(JAM), encoding='utf-8')
    sets = tmp_path / 'sets'
    (sets / 'clean' / 'refs').mkdir(parents=True)
    manifest = {'clips': [{'set': 'clean', 'clip_id': '00_Test-1-C_comp'}, {'set': 'clean', 'clip_id': 'missing'}]}
    (sets / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    (sets / 'clean' / 'refs' / '00_Test-1-C_comp.json').write_text(
        json.dumps({'duration': 6.0, 'gs_track': '00_Test-1-C_comp'}), encoding='utf-8')
    runs = tmp_path / 'runs' / 'clean' / 'pipeline'
    runs.mkdir(parents=True)
    (runs / '00_Test-1-C_comp.json').write_text(json.dumps({'chords': [
        {'start': 0, 'end': 2, 'label': 'C'}, {'start': 2, 'end': 4, 'label': 'Am7'}, {'start': 4, 'end': 6, 'label': 'G'}]}),
        encoding='utf-8')
    chords = tmp_path / 'chords'
    with pytest.raises(FileNotFoundError):
        ce.write_refs(tmp_path / 'gs', sets / 'manifest.json', chords)
    manifest['clips'].pop()
    (sets / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    assert ce.write_refs(tmp_path / 'gs', sets / 'manifest.json', chords) == 1
    result = ce.score(sets, chords, tmp_path / 'runs')
    clean = result['sets']['clean']
    assert clean['clips'] == 1 and clean['no_chords'] == 0
    assert clean['by_annotation']['0']['root'] == pytest.approx(1.0)
    assert clean['by_annotation']['1']['majmin'] == pytest.approx(1.0)
