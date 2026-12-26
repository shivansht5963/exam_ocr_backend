"""Short-lived, single-use OCR segments for clearly labelled ordinary paper."""
from collections import OrderedDict
import re
import time

from worker.model_manager import OcrInferenceResult
from worker.pdf_and_template import _CONT_ONLY_RE, _LABEL_LINE_RE


class PageReads:
    def __init__(self):
        self.entries = OrderedDict()

    @staticmethod
    def _key(job, digest, label, span):
        data = job.payload
        box = span["norm_bbox"]
        return (job.school_id, data["submission_id"], data["submission_revision"],
                span["page_id"], span["page_revision"], span["span_order"],
                label, tuple(sorted(box.items())), digest)

    def remember(self, job, digest, read, mapping):
        labels = job.payload.get("expected_labels", [])
        answers = mapping["suggested_answers"]
        if (not labels or len(set(labels)) != len(labels)
                or mapping["capture_mode"] != "ORDINARY_PAPER"
                or [a["question_label"] for a in answers] != labels
                or read.warnings or read.retry_used or read.alternate_text
                or len(read.raw_text) > 16384
                or any(a.get("quality_warnings") for a in mapping["alignments"])):
            return
        chunks = {}
        current = None
        for line in read.raw_text.strip().splitlines():
            if not line.strip():
                continue
            match = re.match(r"^\s*(Q[1-9]\d*)[.:)]\s+\S", line)
            if match:
                current = match[1]
                if current in chunks or _LABEL_LINE_RE.match(line)["cont"]:
                    return
                chunks[current] = []
            elif (not current or _LABEL_LINE_RE.match(line) or _CONT_ONLY_RE.match(line)
                  or re.match(r"^\s*(?:Q(?:uestion)?|Ans(?:wer)?)\s*\.?\s*\d", line, re.I)):
                return
            if re.search(r"\sQ\d+[.:)]", line.strip(), re.I):
                return
            chunks[current].append(line)
        if list(chunks) != labels:
            return
        pending = {}
        for answer in answers:
            if answer["mapping_status"] != "MAPPED" or len(answer["spans"]) != 1:
                return
            span = answer["spans"][0]
            if span["source"] != "OCR_SUGGESTED" or not span.get("norm_bbox"):
                return
            label = answer["question_label"]
            key = self._key(job, digest, label, span)
            pending[key] = (time.monotonic(), "\n".join(chunks[label]))
        self.entries.update(pending)
        while len(self.entries) > 128:
            self.entries.popitem(last=False)

    def take(self, job, digest):
        data = job.payload
        if (data.get("question_label") and len(data.get("spans", [])) == 1
                and data.get("text_revision") == 1 and data["spans"][0].get("norm_bbox")):
            key = self._key(job, digest, data["question_label"], data["spans"][0])
            item = self.entries.pop(key, None)
            if item and time.monotonic() - item[0] < 300:
                return OcrInferenceResult(raw_text=item[1])
        return None
