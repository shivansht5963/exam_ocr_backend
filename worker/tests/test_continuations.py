from uuid import uuid4
import pytest
from worker.pdf_and_template import map_ordinary_paper_pages


def mapped(*texts):
    pages = [dict(page_id=uuid4(),page_number=n) for n in range(1,len(texts)+1)]
    return map_ordinary_paper_pages(pages[::-1],dict(enumerate(texts,1)),['Q1','Q2'])


@pytest.mark.parametrize('header',["Q1 (cont'd)",'Q1 continued from page 1','Continued','Cont’d'])
def test_two_pages_one_answer(header):
    a,b = mapped('Q1. first',header+'\nsecond\nQ2. other')
    assert a.mapping_status == b.mapping_status == 'MAPPED'
    assert [s.span_order for s in a.spans] == [1,2]
    assert a.spans[-1].page_id == b.spans[0].page_id
    assert a.spans[-1].norm_bbox.y < b.spans[0].norm_bbox.y


def test_preserve_unlabelled_prefix_for_teacher():
    a,b = mapped('Q1 first','remaining words\nQ2. next')
    assert len(a.spans)==2 and a.mapping_status=='AMBIGUOUS'
    assert b.mapping_status=='MAPPED'


def test_multiple_attempts_and_math():
    a,b = mapped('Q1. first\n2 + 3 = 5','Q1. revised')
    assert len(a.spans)==2 and a.mapping_status=='AMBIGUOUS'
    assert not b.spans
    a,b = mapped('Q1(a) first\nQ1(b) second')
    assert len(a.spans)==2 and a.mapping_status=='MAPPED'


def test_no_carry_across_missing_page_or_blank():
    a,b = mapped('Q1. first','','another answer\nQ2. next')
    assert len(a.spans)==1
    a,b = map_ordinary_paper_pages([dict(page_id=uuid4(),page_number=n) for n in (1,3)],
                                  {1:'Q1 first',3:'extra\nQ2 second'},['Q1','Q2'])
    assert len(a.spans)==1
    assert mapped('Q1 continued\nwords')[0].mapping_status=='AMBIGUOUS'


def test_explicit_footer_links_prefix_on_next_page():
    a,b = mapped('Q1 first\n(continued on next page)','remaining words\nQ2. next')
    assert len(a.spans)==2 and a.mapping_status=='MAPPED'
    assert len(b.spans)==1
