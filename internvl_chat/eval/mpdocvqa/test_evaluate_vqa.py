import json

import pytest
from PIL import Image

from eval.mpdocvqa.evaluate_vqa import VQADataset


@pytest.mark.parametrize('dynamic, page_count, patches_per_page', [
    (False, 1, 1),
    (False, 3, 1),
    (True, 2, 2),
])
def test_mpdocvqa_patch_count_per_page(tmp_path, dynamic, page_count, patches_per_page):
    page_ids = [f'page_{index}' for index in range(page_count)]
    for page_id in page_ids:
        Image.new('RGB', (64, 32)).save(tmp_path / f'{page_id}.jpg')
    question = {'page_ids': page_ids, 'questionId': 1, 'question': 'What is the total?'}
    annotation = tmp_path / 'val.json'
    annotation.write_text(json.dumps({'data': [question]}))
    dataset = VQADataset(tmp_path, annotation, prompt='', input_size=32,
                         dynamic_image_size=dynamic, max_num=2)

    sample = dataset[0]

    assert sample['num_patches_list'] == [patches_per_page] * page_count
    assert sum(sample['num_patches_list']) == len(sample['pixel_values'])
    if page_count > 1:
        assert sample['question'].count('<image>') == page_count
