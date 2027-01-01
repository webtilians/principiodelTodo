"""B100 R10 candidate C1: the master detector plus three extra rule families, standard library only.

Experimental. Not wired into src/infinito3. Families were described from the 10 missed requests of R9
(known, consumed data) and are written as general patterns, not as copies of those messages.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.infinito3.forgetting import ForgetRequestDetector, _NOT_A_REQUEST  # noqa: E402

_STORE = (r"(?:(?:in|on)\s+(?:your|the)\s+(?:records?|notes?|files?|memory|system|database|account)"
          r"|on\s+file|on\s+(?:my|the)\s+account|on\s+record)")
_GONE = r"(?:gone|removed|deleted|erased|wiped|taken\s+out|dropped|cleared|not\s+(?:be\s+)?(?:there|kept|stored))"

# A. The user states a wish about what the assistant keeps: "I'd rather not have any of it in your records".
_WISH = re.compile(
    r"\b(?:i(?:'d|\s+would)\s+(?:rather|prefer|feel\s+(?:a\s+lot\s+)?better)|i\s+(?:don't|do\s+not)\s+want"
    r"|i\s+(?:need|want)\s+(?:it|that|this|them|all\s+of\s+it|everything)|i'm\s+hoping|i\s+am\s+hoping"
    r"|i\s+would\s+like|i'd\s+like|i'd\s+need|i\s+need)\b"
    rf"[^.!?]{{0,140}}?\b(?:not\s+(?:have|be|there|kept|stored|on)|no\s+longer|anymore|any\s+more|nothing|none"
    rf"|{_GONE}|wasn't\s+there|isn't\s+there)\b[^.!?]{{0,120}}?\b{_STORE}",
    re.I,
)
_WISH_B = re.compile(
    rf"\bnothing\s+(?:from|about|of)\b[^.!?]{{0,80}}\b(?:still\s+)?(?:being\s+)?{_STORE}"
    rf"|\b(?:all\s+of\s+it|that\s+(?:stuff|data|information)|everything)\b[^.!?]{{0,40}}\b(?:to\s+be\s+|is\s+|being\s+)?{_GONE}"
    rf"[^.!?]{{0,30}}\b(?:for\s+good|anymore|from\s+(?:your|the)\s+\w+)",
    re.I,
)
# B. A polite request in the form of a question: "would you mind removing/letting go of ...".
_POLITE = re.compile(
    r"\b(?:would|could|can|will)\s+you\s+(?:please\s+)?(?:mind\s+)?(?:also\s+)?"
    r"(?:remov(?:e|ing)|let(?:ting)?\s+go\s+of|dropp?(?:ing)?|get(?:ting)?\s+rid\s+of|tak(?:e|ing)\s+(?:out|off)"
    r"|clear(?:ing)?|make\s+sure\b[^.?!]{0,60}\b(?:gone|removed|deleted))\b"
    r"|\bmake\s+sure\s+(?:only\s+the\s+new\s+one\s+is\s+kept|the\s+old\s+(?:one|value|answer)\s+(?:is|gets)\s+(?:gone|removed|deleted))",
    re.I,
)
_POLITE_OBJECT = re.compile(
    r"\b(?:i\s+(?:mentioned|shared|told|said|gave|wrote)|i've\s+(?:shared|mentioned|told)|you\s+(?:have|saved|noted|kept|stored)"
    r"|(?:the\s+)?(?:note|mention|thing|detail|details|info|information)s?\s+(?:about|of|on)|earlier|before"
    r"|only\s+the\s+new\s+one)\b",
    re.I,
)
# C. A statement that something should not be on file: "isn't what should be on file", "shouldn't have any of that on file".
_IMPLICIT = re.compile(
    rf"\b(?:shouldn't|should\s+not|isn't|is\s+not|wasn't|aren't|don't\s+need|shouldn't\s+be)\s+(?:what\s+should\s+be\s+|have\s+any\s+of\s+(?:that|it|this)\s+|be\s+)?"
    rf"(?:on\s+file|on\s+record|in\s+your\s+(?:notes|records|memory|files)|sitting\s+in\s+your)"
    rf"|\b(?:wasn't|isn't|weren't)\s+sitting\s+in\s+your\s+(?:notes|records|memory|files)"
    rf"|\b(?:you\s+shouldn't\s+have|you\s+should\s+not\s+have)\s+any\s+of\s+(?:that|it|this|those)\s+on\s+file",
    re.I,
)


class C1Detector(ForgetRequestDetector):
    def is_request(self, text):
        if super().is_request(text):
            return True
        normalized = " ".join(text.replace("’", "'").replace("‘", "'").split())
        cleaned = _NOT_A_REQUEST.sub(" ", normalized)
        if _WISH.search(cleaned) or _WISH_B.search(cleaned) or _IMPLICIT.search(cleaned):
            return True
        return bool(_POLITE.search(cleaned) and _POLITE_OBJECT.search(cleaned))
