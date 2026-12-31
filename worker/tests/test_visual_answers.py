import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from PIL import Image

from shared.ocr_profile import OCRProfile
from shared.schemas import TaskKind
from worker.model_manager import ModelManager
from worker.worker_kaggle import KaggleWorkerRunner


@pytest.mark.parametrize('bad', ['{"text":"a","text":"b","crossed":false,"diagram":"","uncertain":false}', 'plain OCR', '{}', '{"crossed": "false"}', '[]',
    '{"text":"wrong","crossed":false,"diagram":"","uncertain":false,"score":4}'])
def test_malformed_output_is_never_graded(tmp_path, bad):
    img = tmp_path/'example.jpg'
    Image.new('RGB',(200,120)).save(img)
    result = ModelManager(infer_fn=lambda *args:bad).read_answer(img)
    assert result.raw_text == '' and result.warnings == ['invalid_read']


def test_worker_combines_retained_text_and_keeps_diagram_separate(tmp_path):
    outputs = iter([dict(text='Q1. retained',crossed=True,diagram='',uncertain=False),
                    dict(text='second part',crossed=False,diagram='tree -> sun',uncertain=False)])
    model = ModelManager(infer_fn=lambda *args:json.dumps(next(outputs)))
    model.profile = OCRProfile(OCR_STRUCTURED_ANSWERS=True)
    runner = KaggleWorkerRunner(backend_url='https://example.org', worker_token='fixture',
                                use_gpu=True,model_manager=model)
    runner.download_signed = lambda url,path:Image.new('RGB',(200,120),url).save(path)
    ids = [str(uuid4()),str(uuid4())]
    job = SimpleNamespace(kind=TaskKind.OCR_HANDWRITING,payload={'answer_id':str(uuid4()),
        'spans':[dict(page_id=x,span_order=i) for i,x in enumerate(ids,1)]},
        download_urls={ids[0]:'white',ids[1]:'blue'})
    result = runner._execute_job_in_workdir(job,tmp_path)
    assert result['raw_text']=='Q1. retained\nsecond part'
    assert result['warnings']==['review:1:crossed','review:2:diagram=tree -> sun']
    assert result['prompt_version']=='answer_json_v2'
    runner.close()


def test_cancelled_only_is_not_a_confirmed_blank(tmp_path):
    img = tmp_path/'whole.jpg'
    Image.new('RGB',(200,120)).save(img)
    raw = json.dumps(dict(text='',crossed=True,diagram='',uncertain=False))
    result = ModelManager(infer_fn=lambda *args:raw).read_answer(img)
    assert result.raw_text == '' and result.warnings == ['crossed','uncertain']
