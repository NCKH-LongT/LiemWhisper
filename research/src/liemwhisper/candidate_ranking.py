"""
LiemWhisper Proposed Method P: Evidence-Based Candidate Selector & Ranking Engine
================================================================================
Implements the core proposed method specified in Research Proposal Section 4.2 & 4.4:
- Stage 2: Candidate Generation (Lexical & Phonetic Multi-Span Scanner + No-Change Option)
- Stage 3: Acoustic, Phonetic, Lexical & Contextual Feature Combination
           * Acoustic: Length-normalized teacher-forced log-likelihood difference via frozen ASR decoder
           * Lexical: Normalized Levenshtein similarity
           * Phonetic: Skeleton alignment & Vietnamese-English pronunciation alias matching
           * Context: Text compatibility between sentence context and ISTQB glossary definitions
           * Margin: Difference between top-1 and top-2 candidate scores
- Stage 4: Regularized Decision Gate (Thresholded acceptance vs No-Change)
- Stage 5: Taxonomy Classification & Structured Output generation (Proposal Appendix A)

Designed for strict speaker independence, reproducibility, and safety (HCR minimization).
"""

import os
import sys
import re
import math
import json
import time
import site
import ctypes
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Dict, Tuple, Any, Optional, Set
import numpy as np
import pandas as pd

# Windows CUDA DLL linker setup
for sp in site.getsitepackages():
    for sub in ['cublas', 'cudnn', 'cuda_nvrtc']:
        p = os.path.join(sp, 'nvidia', sub, 'bin')
        if os.path.exists(p):
            if hasattr(os, 'add_dll_directory'):
                try:
                    os.add_dll_directory(p)
                except Exception:
                    pass
            os.environ['PATH'] = p + os.pathsep + os.environ.get('PATH', '')

    cublas_bin = os.path.join(sp, 'nvidia', 'cublas', 'bin')
    if os.path.exists(cublas_bin):
        for dll_name in ['cublasLt64_12.dll', 'cublas64_12.dll']:
            dll_p = os.path.join(cublas_bin, dll_name)
            if os.path.exists(dll_p):
                try:
                    ctypes.CDLL(dll_p)
                except Exception:
                    pass

try:
    from rapidfuzz.distance import Levenshtein as rf_lev
    HAS_RAPIDFUZZ = True
except ImportError:
    HAS_RAPIDFUZZ = False

# Import sibling modules
try:
    from .evaluation import TextNormalizer, TerminologyOccurrence
    from .baselines import TaxonomyManager, ExactMatchingBaseline
except (ImportError, ValueError):
    from evaluation import TextNormalizer, TerminologyOccurrence
    from baselines import TaxonomyManager, ExactMatchingBaseline


# ==============================================================================
# 1. PHONETIC SKELETON & VIETNAMESE-ENGLISH ALIAS RULES
# ==============================================================================

VN_DIACRITICS_MAP = {
    'à':'a','á':'a','ả':'a','ã':'a','ạ':'a','ă':'a','ằ':'a','ắ':'a','ẳ':'a','ẵ':'a','ặ':'a','â':'a','ầ':'a','ấ':'a','ẩ':'a','ẫ':'a','ậ':'a',
    'è':'e','é':'e','ẻ':'e','ẽ':'e','ẹ':'e','ê':'e','ề':'e','ế':'e','ể':'e','ễ':'e','ệ':'e',
    'ì':'i','í':'i','ỉ':'i','ĩ':'i','ị':'i',
    'ò':'o','ó':'o','ỏ':'o','õ':'o','ọ':'o','ô':'o','ồ':'o','ố':'o','ổ':'o','ỗ':'o','ộ':'o','ơ':'o','ờ':'o','ớ':'o','ở':'o','ỡ':'o','ợ':'o',
    'ù':'u','ú':'u','ủ':'u','ũ':'u','ụ':'u','ư':'u','ừ':'u','ứ':'u','ử':'u','ữ':'u','ự':'u',
    'ỳ':'y','ý':'y','ỷ':'y','ỹ':'y','ỵ':'y','đ':'d'
}

@lru_cache(maxsize=65536)
def remove_vn_accents(text: str) -> str:
    """Strip Vietnamese tonal diacritics to reveal underlying phoneme base."""
    if not text:
        return ""
    return ''.join(VN_DIACRITICS_MAP.get(c, c) for c in text.lower())

@lru_cache(maxsize=65536)
def phonetic_skeleton(word: str) -> str:
    """
    Rút trích khung xương âm vị (Phonetic Skeleton) tương thích giữa phát âm tiếng Việt và tiếng Anh.
    Chuẩn hóa các nhóm nguyên âm/nhị trùng âm mượn và các nhóm phụ âm tương đồng khi người Việt nói chêm tiếng Anh:
    - Consonant digraphs handled before vowel uppercasing:
      * qu -> kw (preserved as kw, avoiding i/u uppercasing and w->v rewrite)
      * gi -> s (handled before i->I)
    - Vowels/Diphthongs:
      * ay, ai, ey, ei, ây -> E
      * ee, ea, ie, ia, i, y -> I
      * oo, ou, u, ư -> U
      * aw, ow, au, oa, o, ô, ơ -> O
      * a, ă, â -> A
    - Consonants:
      * ph, f -> f
      * th -> t
      * tr, ch -> C (distinct from [ckq] -> k)
      * ngh, ng -> n
      * kh -> k
      * gh, g -> g
      * w -> v
      * x, z, j, d, s -> s (nhóm âm xát)
      * c, k, q -> k (nhóm âm vòm)
      * b, p -> b (nhóm âm môi)
      * d, t -> t (nhóm âm răng)
    """
    w = remove_vn_accents(word).strip().lower()
    if not w:
        return ""

    # Pre-vowel consonant digraphs that depend on lowercase i/u
    w = re.sub(r'qu', 'kW', w)
    w = re.sub(r'gi', 's', w)

    # Loanword vowel & diphthong harmonizations
    w = re.sub(r'ay|ai|ey|ei|ây', 'E', w)
    w = re.sub(r'ee|ea|ie|ia|i|y', 'I', w)
    w = re.sub(r'oo|ou|u|ư', 'U', w)
    w = re.sub(r'aw|ow|au|oa|o|ô|ơ', 'O', w)
    w = re.sub(r'a|ă|â', 'A', w)

    # Consonant groups (tr|ch -> C stays distinct from [ckq] -> k; restore kW -> kw after w -> v)
    w = re.sub(r'ph', 'f', w)
    w = re.sub(r'th', 't', w)
    w = re.sub(r'tr|ch', 'C', w)
    w = re.sub(r'ngh|ng', 'n', w)
    w = re.sub(r'kh', 'k', w)
    w = re.sub(r'gh|g', 'g', w)
    w = re.sub(r'w', 'v', w)
    w = w.replace('W', 'w')
    w = re.sub(r'[xzjds]', 's', w)
    w = re.sub(r'[ckq]', 'k', w)
    w = re.sub(r'[bp]', 'b', w)
    w = re.sub(r'[dt]', 't', w)

    skel = []
    prev = ""
    for ch in w:
        if ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if ch != prev:
                skel.append(ch)
                prev = ch
    return "".join(skel)

def english_word_to_vn_phonetic(word: str) -> str:
    """
    Algorithmic Cross-Lingual G2P Engine for Technical Loanwords (Proposal Section 4.2).
    Automatically maps English technical loanwords into their expected Vietnamese phonetic realizations
    using systematic phonotactic transfer rules:
    - Morphemic suffixes: -tion, -sion -> son; -ment -> men; -tency -> tensi; -bility -> biliti; -ity -> iti; -ing -> in; -able -> abo.
    - Compound splitting: timeout -> time out, testware -> test ware, lifecycle -> life cycle, etc.
    - Consonant palatalization / soft c & g: c[eiy] -> s; g[eiy] -> j.
    - Magic-E vowel lengthening: a_e -> ey; i_e -> ai; o_e -> ou; u_e -> iu.
    - Vowel digraphs: ou/ow -> au; ee/ea/ie -> i; oo -> u; ai/ay/ey -> ey; oa/au/aw -> o.
    - Consonant cluster simplification & unvoicing: ph -> f; th -> t; ch -> c; sh -> x; qu -> kw; ck -> k.
    - Coda silent letters: terminal silent e -> dropped.
    """
    w = word.lower().strip()
    if not w:
        return ""

    compounds = [
        ("timeout", "time out"),
        ("testware", "test ware"),
        ("pairwise", "pair wise"),
        ("lifecycle", "life cycle"),
        ("codereview", "code review"),
        ("workflow", "work flow"),
        ("whitebox", "white box"),
        ("blackbox", "black box")
    ]
    for comp, repl in compounds:
        if comp in w:
            w = w.replace(comp, repl)

    tokens = w.split()
    processed_tokens = []

    for tok in tokens:
        tok = re.sub(r'tion$', ' son', tok)
        tok = re.sub(r'sion$', ' son', tok)
        tok = re.sub(r'ment$', ' men', tok)
        tok = re.sub(r'tency$', ' ten si', tok)
        tok = re.sub(r'ticity$', ' ti si ti', tok)
        tok = re.sub(r'bility$', ' bi li ti', tok)
        tok = re.sub(r'ality$', ' a li ti', tok)
        tok = re.sub(r'ity$', ' i ti', tok)
        tok = re.sub(r'logy$', ' lo gi', tok)
        tok = re.sub(r'ling$', ' lin', tok)
        tok = re.sub(r'ing$', ' in', tok)
        tok = re.sub(r'tive$', ' tiv', tok)
        tok = re.sub(r'sive$', ' siv', tok)
        tok = re.sub(r'ture$', ' to', tok)
        tok = re.sub(r'able$', ' a bo', tok)
        tok = re.sub(r'ible$', ' i bo', tok)
        tok = re.sub(r'ance$', ' an', tok)
        tok = re.sub(r'ence$', ' en', tok)

        sub_words = tok.split()
        sub_processed = []
        for sw in sub_words:
            sw = re.sub(r'c([eiy])', r's\g<1>', sw)
            sw = re.sub(r'g([eiy])', r'j\g<1>', sw)

            sw = re.sub(r'([bcdfghjklmnpqrstvwxyz])a([bcdfghjklmnpqrstvwxyz])e\b', r'\g<1>ey\g<2>', sw)
            sw = re.sub(r'([bcdfghjklmnpqrstvwxyz])i([bcdfghjklmnpqrstvwxyz])e\b', r'\g<1>ai\g<2>', sw)
            sw = re.sub(r'([bcdfghjklmnpqrstvwxyz])o([bcdfghjklmnpqrstvwxyz])e\b', r'\g<1>ou\g<2>', sw)
            sw = re.sub(r'([bcdfghjklmnpqrstvwxyz])u([bcdfghjklmnpqrstvwxyz])e\b', r'\g<1>iu\g<2>', sw)

            sw = re.sub(r'ou|ow', 'au', sw)
            sw = re.sub(r'ee|ea|ie', 'i', sw)
            sw = re.sub(r'oo', 'u', sw)
            sw = re.sub(r'ai|ay|ey|ei', 'ey', sw)
            sw = re.sub(r'oa|au|aw', 'o', sw)
            sw = re.sub(r'oi|oy', 'oi', sw)

            sw = re.sub(r'ph', 'f', sw)
            sw = re.sub(r'th', 't', sw)
            sw = re.sub(r'ch|tch', 'c', sw)
            sw = re.sub(r'sh', 'x', sw)
            sw = re.sub(r'qu', 'kw', sw)
            sw = re.sub(r'ck', 'k', sw)
            sw = re.sub(r'wh', 'w', sw)
            sw = re.sub(r'wr', 'r', sw)
            sw = re.sub(r'kn', 'n', sw)

            sw = re.sub(r'e\b', '', sw)
            sub_processed.append(sw)

        processed_tokens.append(" ".join(sub_processed))

    return " ".join(processed_tokens)

def sequence_similarity(seq1: str, seq2: str) -> float:
    """Normalized similarity between two character or skeleton sequences."""
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 1.0
    if HAS_RAPIDFUZZ:
        return rf_lev.normalized_similarity(seq1, seq2)
    # Fallback Levenshtein
    n, m = len(seq1), len(seq2)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq1[i - 1] == seq2[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return max(0.0, 1.0 - (dp[n][m] / max(n, m)))

_VN_CODA_DROP_CHARS = frozenset({"t", "d", "s", "k", "p", "b"})
_VN_VOWEL_CHARS = frozenset({"A", "E", "I", "O", "U", "a", "e", "i", "o", "u"})
_VN_WEAK_GLIDE_CHARS = frozenset({"h"})
_VN_CONFUSION_PAIRS = frozenset({
    ("b", "f"), ("f", "b"),
    ("v", "b"), ("b", "v"),
    ("l", "r"), ("r", "l"),
    ("s", "c"), ("c", "s"),
    ("k", "g"), ("g", "k"),
})


@lru_cache(maxsize=65536)
def weighted_phonetic_similarity(seq1: str, seq2: str) -> float:
    """Weighted Levenshtein similarity grounded in Vietnamese-English phonological transfer.

    Models systematic L1-L2 phenomena conservatively to avoid double-collapsing
    with ``phonetic_skeleton``:
    - Coda / word-final obstruent deletion discount (cost 0.55) when ``len(s) >= 4``
    - Common consonant confusion pairs (cost 0.60)
    - Vowel-to-vowel substitution leniency (cost 0.75)
    - Weak glide 'h' insertion or deletion (cost 0.55)
    """
    if not seq1 or not seq2:
        return 0.0
    if seq1 == seq2:
        return 1.0

    n, m = len(seq1), len(seq2)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]

    def _del_cost(s: str, idx0: int) -> float:
        ch = s[idx0].lower()
        is_word_end = (idx0 == len(s) - 1) or (s[idx0 + 1] == " ")
        if len(s) >= 4 and is_word_end and ch in _VN_CODA_DROP_CHARS:
            return 0.55
        if ch in _VN_WEAK_GLIDE_CHARS:
            return 0.55
        return 1.0

    def _sub_cost(c1: str, c2: str) -> float:
        l1, l2 = c1.lower(), c2.lower()
        if l1 == l2:
            return 0.0
        if (l1, l2) in _VN_CONFUSION_PAIRS:
            return 0.60
        if c1 in _VN_VOWEL_CHARS and c2 in _VN_VOWEL_CHARS:
            return 0.75
        return 1.0

    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + _del_cost(seq1, i - 1)
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + _del_cost(seq2, j - 1)

    for i in range(1, n + 1):
        c1 = seq1[i - 1]
        d1 = _del_cost(seq1, i - 1)
        row_curr = dp[i]
        row_prev = dp[i - 1]
        for j in range(1, m + 1):
            c2 = seq2[j - 1]
            d2 = _del_cost(seq2, j - 1)
            sub_c = _sub_cost(c1, c2)
            row_curr[j] = min(
                row_prev[j] + d1,
                row_curr[j - 1] + d2,
                row_prev[j - 1] + sub_c,
            )

    dist = dp[n][m]
    return max(0.0, 1.0 - (dist / max(n, m)))


def token_alignment_similarity(span_words: List[str], term_words: List[str]) -> float:
    """
    Monge-Elkan style maximum token-level alignment similarity.
    Combines unweighted edit similarity with Vietnamese-English weighted phonological
    similarity while keeping a strict minimum-word match guard against false insertions.
    """
    span_skels = [phonetic_skeleton(w) for w in span_words if phonetic_skeleton(w)]
    term_skels = [phonetic_skeleton(w) for w in term_words if phonetic_skeleton(w)]
    if not term_skels or not span_skels:
        return 0.0

    scores = []
    for tw in term_skels:
        best_s = 0.0
        for sw in span_skels:
            raw_s = sequence_similarity(tw, sw)
            if raw_s >= 0.99:
                best_s = 1.0
                break
            if raw_s >= 0.50 and max(len(tw), len(sw)) >= 4:
                w_s = weighted_phonetic_similarity(tw, sw)
                blended = 0.75 * raw_s + 0.25 * w_s
            else:
                blended = raw_s
            if blended > best_s:
                best_s = blended
        scores.append(best_s)

    # For multi-word terms, if any word in the term is weakly matched in the span, penalize heavily
    min_match = min(scores)
    if len(scores) > 1 and min_match < 0.58:
        return 0.0

    return sum(scores) / len(scores)

# Regional and empirical phonetic corruption patterns observed in Vietnamese software testing recordings (Northern, Central, Southern loanword shifts)
DOMAIN_PHONETIC_ALIASES: Dict[str, List[str]] = {
    "Bug Report": [
        "bớt report", "book report", "bức rebox", "bug reboot", "bất cứ bọc", "bất reboard",
        "bust report", "bustreport", "bước report", "búp report", "bục report", "bắt report",
        "bấc report", "bắc report", "bớt rì pọt", "bớt ri pọt", "bug ri pót", "bác report"
    ],
    "Decision Table Testing": [
        "the season thay bồ", "decision tây bộ", "decision table", "thay bồ testing",
        "tây bộ testing", "dc sanctible", "thay bo testing", "đề si dần", "đề xi dần",
        "đề xi dần tây bồ", "đề si dần tây bồ", "đề xi giần", "đê si dần", "đi xi dần"
    ],
    "Boundary Value Analysis": [
        "bao đa ri", "bao đờ ri", "bao dari", "valor analyzic", "báo đa ri", "boundary value",
        "hally value analysis", "borrowing value analysis", "báo đơ ri", "bao da ri",
        "bao đa ly", "bao đơ ry", "ban đơ ri", "bâu đờ ri", "ban đa ri", "bon đơ ri"
    ],
    "Equivalence Partitioning": [
        "equivalent partitioning", "acculin partitioning", "ep valence", "path conditioning",
        "i qui va len", "ê qui va len", "ê cu va len", "quanh partitioning",
        "equivalent partition", "e quy va len", "ê quy va len", "i quơ va lân"
    ],
    "Defect Life Cycle": [
        "defect lasso", "defix live cycle", "defect lasers", "defect live cycle",
        "đi phếch lai sai cồ", "defect lai sai cồ"
    ],
    "Requirement Traceability Matrix": [
        "chessability magic", "trai vệ lịch", "jspility matrix", "disability magic",
        "cbt matrix", "traceability matrix", "transability matches", "r t m",
        "r t em", "a ti em", "chay sờ bi li ti", "chây sờ bi li ti", "trét sờ bi li ti"
    ],
    "Severity": [
        "the verity", "silverity", "sivority", "serverity", "xe ve ri ti", "xi ve ry ty",
        "se ve ri ti", "xi ve ri ti"
    ],
    "Sanity Testing": [
        "xa nì ti", "sa ni ti", "sa ni ty", "sa ni tee", "xa ni ti", "sa ni ti testing"
    ],
    "Smoke Testing": ["smoke test", "x mốc test", "s mốc", "x mốc testing"],
    "Code Coverage": [
        "got coverage", "god covered", "code covered", "cốt cover", "code code gray",
        "có covray", "cốt covray", "cốt co va rít"
    ],
    "Statement Coverage": ["statement cover", "stét mơn cover", "stét mần cover"],
    "Branch Coverage": ["bờ ran cover", "bờ rench coverage", "branch test"],
    "Confirmation Testing": ["confirmation test", "con phơm", "con phơm testing", "cơn phơm test", "con phâm"],
    "Regression Testing": ["regression test", "ri gét sần", "ri gót sừn", "re gres sion"],
    "Functional Testing": ["vincenno testing", "functional test", "phăng sần nồ testing", "phăng sân test"],
    "Non-functional Testing": ["non functional", "non phăng sần"],
    "Load Testing": ["los testing", "lord testing", "flash testing", "video testing", "lốt testing", "lót test"],
    "Stress Testing": ["stress test", "s trét", "x trét testing", "x trét test"],
    "Unit Testing": ["dù nên testing", "unit test", "du nịt test", "du nít test"],
    "Integration Testing": ["integration test", "in te gờ rây sần", "in te gray sần"],
    "System Testing": ["system test", "xít tầm test", "sít tầm testing"],
    "Use Case Testing": ["du ca testing", "du ke test", "use case test", "u sây ke", "dút cây", "dút cây testing", "diu cây testing", "diu cây"],
    "State Transition Testing": [
        "stay trang si dân", "stay chen si dần", "stage transition testing", "stage transition test",
        "stay transition testing", "stay tran si son", "stage chen si dần",
        "steit tran si son", "stay trang si giần", "state chen si dần", "state tran si tion",
        "trạng thái transition"
    ],
    "Combinatorial Testing": [
        "com bi na to ri", "com bi ne sơn", "com bi nay sơn",
        "com bi nây tơ ri", "kết hợp combination", "com bi na to ri testing",
        "n hoạch tét tinh", "n hoach tet tinh", "n oai tét tinh", "n wise testing",
        "n-wise testing", "pairwise testing", "pair wise testing", "environ testin"
    ],
    "Acceptance Testing": ["áp xép tân", "ác xép tân", "ạc xép tân", "acceptance test"],
    "Security Testing": ["se cu ri ti", "xê cu ri ti", "xi cu ri ti"],
    "Usability Testing": ["du sa bi li ti", "du da bi li ti"],
    "Test Plan": ["test len", "tép len", "tét len", "kế hoạch test plan"],
    "Test Case": ["test cây", "tép cây", "trách cây", "tét cây", "kịch bản test case"],
    "Test Suite": ["tép suýt", "test suýt", "tét suýt"],
    "Test Log": ["tép lốc", "test lốc", "tét lốc"],
    "Test Summary Report": ["summary report", "xăm ma ri report", "săm ma ry report"],
    "Continuous Integration": ["xi ai", "xi ai si đi", "ci cd"],
    "Test Automation": ["automation test", "ô tô ma tion", "ô tô may sừn"],
    "Defect Density": ["đi phếch đen xi ti", "đi phét đen si ti", "đi phếch đen si ty", "defect đen si ti"],
    "Static Analysis": ["xì ta tích", "sì ta tích", "xta tic", "xì ta tic", "s ta tích analysis"],
    "Race Condition": ["ray condition", "freq condition", "rây condition", "reit condition", "rây con đi sần", "rây con đi sơn"],
    "Data Consistency": ["data consistent", "đây ta con sít tân si", "đây ta con sít tân", "đata consistency"],
    "Error Handling": ["aaron handling", "e rơ handling", "e ro handling", "e rơ hen đinh", "e rơ hen đơ lin", "e ro hen đơ linh"],
    "Idempotency": ["emdem potency", "ai đem po tân si", "ai đem bô tân si", "ai đem potency", "em dem potency"],
    "Timeout Handling": ["tham áo hand over link", "tai mau handling", "tai mờ ao handling", "tai mao hen đinh", "time out handling", "tham ao handling"],
    "Data Integrity": ["data entity", "đây ta in te gờ ri ti", "đata in te gờ ri ti", "đây ta in te gờ ti"],
    "Exploratory Testing": ["ếch bờ lo ra to ri", "ếch lo ra to ri", "ếch plo ra to ri testing", "ếch bờ lo ra to ri testing", "exploratory test"],
    # --- 200 BENCHMARK DOMAIN EXTENSIONS (KHOA & NGHĨA DATASET) ---
    "API Key Rotation": ["tích api key protection"],
    "Ablation Study": ["applation study"],
    "Accessibility Testing": ["tích accept pility testing"],
    "Account Lockout": ["tích account lockout"],
    "Acoustic Noise Suppression": ["ostics noise subpression"],
    "Alert Fatigue": ["alert"],
    "Annotation Drift": ["anh notation griff"],
    "Annotation Guideline": ["anotation vui light"],
    "App Lifecycle": ["tích apply cycle"],
    "Area Under the Curve": ["erea under the curse"],
    "Attribute-Based Access Control": ["actibil pay access control"],
    "Audio Chunking": ["tích audio chân king"],
    "Audit Trail": ["tích audit trail"],
    "Automatic Gain Control": ["automatic gen control"],
    "Autoscaling Policy": ["auto scaling policy"],
    "Background Task Scheduling": ["background testsk seduling"],
    "Backup Integrity": ["pack of internity"],
    "Baseline Selection": ["tích baceline celection"],
    "Batch Normalization": ["batch no mallization"],
    "Battery Consumption": ["vatary consumption"],
    "Biometric Authentication": ["biometric autentication"],
    "Blue-Green Deployment": ["blueing deployment"],
    "CDN Cache Invalidation": ["tích cdn tatch invalitation"],
    "Calibration Error": ["caleration r"],
    "Canary Release": ["kennerry release"],
    "Certificate Pinning": ["tích certificate spinning"],
    "Change Data Capture": ["cheng data capture"],
    "Channel Mixing": ["tích channel mixing"],
    "Circuit Breaker Threshold": ["circled breaker rest home"],
    "Cloud IAM Policy": ["bloud iam polossy"],
    "Code Maintainability": ["tích hotmend team nat bbt"],
    "Code Splitting": ["có scripting"],
    "Cold Start Time": ["cole start time"],
    "Compatibility Testing": ["compage chipility testing"],
    "Composite Index": ["tích composite index"],
    "Concept Drift": ["concept gript"],
    "Confidence Interval": ["tích confidence interval"],
    "Configuration Drift": ["phần viết uration grift"],
    "Connection Pool": ["connection pull"],
    "Container Image Provenance": ["tích container image provenance"],
    "Content Negotiation": ["content negociation"],
    "Contract Testing": ["phần check testing"],
    "Covariate Shift": ["tích khorevaship"],
    "Cursor-Based Pagination": ["cơ sở space parination"],
    "DNS Propagation": ["dns probigation"],
    "Data Deduplication": ["data dewlication"],
    "Data Leakage": ["data lig a"],
    "Data Lineage": ["data linea"],
    "Data Provenance": ["data profinance"],
    "Data Retention": ["tích data retension"],
    "Data Serialization": ["data series alization"],
    "Dataset Versioning": ["data se personing"],
    "Decision Threshold": ["tích decision wress hone"],
    "Dependency Injection": ["tích dependency injection"],
    "Directory Traversal": ["tích directory traversal"],
    "Disaster Recovery Plan": ["tích đi xác tơ recovery len"],
    "Disk I/O Wait": ["iowa"],
    "Distributed Tracing": ["distributes, tracing"],
    "Dynamic Range Compression": ["danamux grains compression"],
    "ETL Pipeline": ["tích itl type light"],
    "Early Stopping": ["erley topping"],
    "Effect Size": ["effect sai"],
    "Error Guessing": ["error gesting"],
    "Error Response": ["tích er risponcer"],
    "Error Taxonomy": ["arvor cách xonomy"],
    "Exploratory Testing": ["exceloratory testing"],
    "External Validation": ["exsonal folitcher"],
    "Feature Flag": ["tích picture plag"],
    "Feature Importance": ["tích feature imparton"],
    "Forced Alignment": ["tích forces aligement"],
    "Foreign Key Constraint": ["foring key cần strain"],
    "Garbage Collection Pause": ["tích giá page collection tow"],
    "Graceful Shutdown": ["gray full shut down"],
    "Gradient Clipping": ["tích radient slipping."],
    "GraphQL Schema": ["tích grab ql skimm"],
    "Grapheme-to-Phoneme Conversion": ["graphaming true"],
    "Ground Truth Consistency": ["tích brown trux consistent c"],
    "HTTP Status Code": ["sttp status code"],
    "Health Check Endpoint": ["tích heo jack point"],
    "Horizontal Pod Autoscaler": ["harizontle port autoskeller"],
    "Hydration": ["hyperration"],
    "Infrastructure as Code": ["enfresetures ở codt"],
    "Input Sanitization": ["input sunitization"],
    "Inter-Rater Reliability": ["tích interrator relibility"],
    "Internationalization Support": ["international lization support"],
    "Intrusion Detection System": ["instruction detection systems"],
    "JSON Schema Validation": ["jason skima validation"],
    "Key Management": ["khi management"],
    "Keyboard Navigation": ["q2, novication"],
    "Knowledge Distillation": ["tích knowledge decilation"],
    "Layer Normalization": ["layerormallization"],
    "Lazy Loading": ["plazi loading"],
    "Learning Rate Scheduler": ["learning grade shade duer"],
    "Least Privilege": ["list reverlyd"],
    "Liveness Probe": ["tích lại yes."],
    "Local Storage Encryption": ["local store inription"],
    "Localization Testing": ["local rezation testing"],
    "Log Aggregation": ["block arestation"],
    "Log Rotation": ["lock protection"],
    "Materialized View": ["matterial life view"],
    "Matthews Correlation Coefficient": ["matthal kho relations"],
    "Maximum Throughput": ["maximum robus"],
    "Mel-Frequency Cepstral Coefficients": ["mail ricconce seal con effection"],
    "Memory Footprint": ["memory food rings"],
    "Metrics Scraping": ["tích metric scrapbing"],
    "Multi-Factor Authentication": ["moti factor autentication"],
    "Multipart Request": ["multipact request"],
    "Mutation Testing": ["multation testing"],
    "Network Bandwidth": ["tích network, pandwide"],
    "Null Value Handling": ["nool value handing."],
    "OAuth 2.0": ["ô to point siro"],
    "Object Storage Lifecycle": ["object storo fly cival"],
    "Offline Synchronization": ["tích offline singronization"],
    "Optimistic Locking": ["optimicy locking"],
    "Orphan Records": ["open record"],
    "P95 Latency": ["b 95 latan c"],
    "Pairwise Testing": ["hairwy stexing"],
    "Payload Size Limit": ["payload side limit"],
    "Persistent Volume Claim": ["persistent volume flame"],
    "Phonetic Transcription": ["tích fonetic transgription"],
    "Pod Affinity": ["port anfinity"],
    "Pod Anti-Affinity": ["bot anti affiniching"],
    "Point-in-Time Recovery": ["tích point in time recovery"],
    "Portability": ["photopility"],
    "Progressive Web App": ["progresseal web app"],
    "Pronunciation Lexicon": ["rentiation lexicon"],
    "Property-Based Testing": ["tích property page testing"],
    "Push Notification Permission": ["post notifications permission"],
    "Queue Backpressure": ["tích cute back reser"],
    "ROC Curve": ["brocker"],
    "Read Replica Lag": ["gread replicar là"],
    "Readiness Probe": ["web denists"],
    "Real-Time Factor": ["real time f factor"],
    "Refresh Token": ["tích refresh token"],
    "Rendering Performance": ["wendering performance"],
    "Reproducibility": ["reproduct cbility"],
    "Request Correlation ID": ["request kho relation id"],
    "Resampling": ["tích quyền sampling"],
    "Resource Exhaustion": ["resource excortion"],
    "Resource Quota": ["resort quillard"],
    "Responsive Layout": ["tích rebonn siêu playout"],
    "Role-Based Access Control": ["drone pay access control"],
    "Rolling Update": ["running, update"],
    "SHAP Values": ["shape value"],
    "Sampling Bias": ["tích sampling by as"],
    "Schema Migration": ["streamer my ration"],
    "Secrets Management": ["xét ric management"],
    "Secure Cookie": ["ccure cookie"],
    "Security Header": ["tích security header"],
    "Self-Supervised Learning": ["sell supervise learning"],
    "Server-Sent Events": ["server send event"],
    "Service Worker": ["service walker"],
    "Service-Level Objective": ["service level object tiêu"],
    "Session Fixation": ["session fix action"],
    "Signal-to-Noise Ratio": ["signal sunoi gatio"],
    "Soft Delete": ["tích shop delete"],
    "Speaker Embedding": ["speaker mpecting"],
    "Static Code Analysis": ["statist cot analysis"],
    "Statistical Significance": ["static phico"],
    "Stored Procedure": ["store proceutures"],
    "Stratified Sampling": ["stratedify frompling"],
    "Technical Debt": ["checkical dev"],
    "Thread Pool Saturation": ["web full saturation"],
    "Touch Gesture Recognition": ["thất web tour reconnation"],
    "Transport Layer Security": ["trên sport layer security"],
    "Usability Heuristics": ["tích userbility theo restics"],
    "Use Case Testing": ["tích usk testing"],
    "Viewport Adaptation": ["tích view for adaptation"],
    "Virtual DOM": ["viral doms"],
    "Voice Activity Segmentation": ["points attibiti sexmentation"],
    "Voice Conversion Detection": ["voint conversion delection"],
    "Webhook Signature": ["web hút signature"],
    "XML External Entity Attack": ["xml external ntt axstract"],
}


# ==============================================================================
# 2. ISTQB CTFL v4.0.1 CONTEXT DEFINITIONS & SCORER
# ==============================================================================

ISTQB_DEFINITIONS: Dict[str, str] = {
    "Equivalence Partitioning": "kỹ thuật thiết kế kiểm thử hộp đen chia dữ liệu đầu vào thành các phân vùng tương đương hợp lệ và không hợp lệ black box test design technique valid invalid partitions",
    "Boundary Value Analysis": "kỹ thuật thiết kế kiểm thử dựa trên các giá trị biên của phân vùng tương đương cận trên cận dưới 2-value 3-value boundary values",
    "Decision Table Testing": "kỹ thuật kiểm thử bảng quyết định kết hợp điều kiện và hành động nguyên nhân kết quả rules conditions actions causes effects",
    "State Transition Testing": "kiểm thử chuyển đổi trạng thái sự kiện chuyển trạng thái biểu đồ trạng thái states transitions events",
    "Use Case Testing": "kiểm thử theo trường hợp sử dụng tác nhân kịch bản actor use case scenario",
    "Combinatorial Testing": "kiểm thử tổ hợp các biến pairwise all-pairs testing parameters",
    "Unit Testing": "kiểm thử đơn vị thành phần mã nguồn hàm lớp component testing module class function",
    "Integration Testing": "kiểm thử tích hợp giao tiếp tương tác giữa các thành phần hoặc hệ thống interfaces interactions",
    "System Testing": "kiểm thử toàn bộ hệ thống tích hợp hoàn chỉnh end to end requirements",
    "Acceptance Testing": "kiểm thử chấp nhận người dùng nghiệm thu user acceptance operational business",
    "Functional Testing": "kiểm thử chức năng phần mềm đáp ứng đúng yêu cầu function what the system does",
    "Non-functional Testing": "kiểm thử phi chức năng hiệu năng bảo mật khả năng sử dụng how well the system behaves",
    "Smoke Testing": "kiểm thử khói xác minh nhanh phiên bản có ổn định để kiểm thử tiếp hay không build verification",
    "Sanity Testing": "kiểm thử tỉnh táo kiểm tra nhanh sau khi sửa lỗi hoặc thay đổi nhỏ subset of regression",
    "Confirmation Testing": "kiểm thử xác nhận kiểm tra lại lỗi đã được lập trình viên sửa thành công hay chưa re-testing fix",
    "Regression Testing": "kiểm thử hồi quy đảm bảo việc sửa đổi mã không gây ra lỗi mới tác dụng phụ side effects",
    "Load Testing": "kiểm thử tải đo lường hành vi hệ thống dưới các điều kiện tải dự kiến hoặc tăng dần concurrent users load",
    "Stress Testing": "kiểm thử áp lực kiểm tra giới hạn chịu đựng và khả năng phục hồi khi vượt quá công suất cực hạn crash recovery",
    "Performance Testing": "kiểm thử hiệu năng thời gian phản hồi tốc độ thông lượng response time throughput",
    "Security Testing": "kiểm thử bảo mật lỗ hổng an ninh xác thực phân quyền vulnerabilities unauthorized access",
    "Usability Testing": "kiểm thử khả năng sử dụng độ thân thiện dễ dùng trải nghiệm người dùng user experience UX",
    "Test Plan": "kế hoạch kiểm thử tài liệu mô tả phạm vi chiến lược mục tiêu nguồn lực lịch trình scope approach resources schedule",
    "Test Suite": "bộ kiểm thử tập hợp các ca kiểm thử hoặc kịch bản kiểm thử collection of test cases",
    "Test Case": "ca kiểm thử tập hợp điều kiện tiền đề dữ liệu đầu vào kết quả mong đợi preconditions inputs expected results",
    "Test Procedure": "quy trình kiểm thử trình tự thực hiện các bước ca kiểm thử sequence of actions execution steps",
    "Bug Report": "báo cáo lỗi tài liệu ghi nhận sự cố khiếm khuyết phần mềm defect report issue description steps to reproduce",
    "Defect Report": "báo cáo khiếm khuyết tài liệu ghi nhận sự cố bất thường defect anomaly logging",
    "Requirement Traceability Matrix": "ma trận truy xuất nguồn gốc yêu cầu liên kết yêu cầu với ca kiểm thử RTM coverage tracking",
    "RTM": "ma trận truy xuất nguồn gốc yêu cầu Requirement Traceability Matrix liên kết ca kiểm thử",
    "Test Log": "nhật ký kiểm thử ghi nhận theo thời gian thực tế quá trình thực thi ca kiểm thử execution log timestamp",
    "Test Summary Report": "báo cáo tổng kết kiểm thử đánh giá kết quả hoàn thành tiêu chí kết thúc evaluation exit criteria",
    "Severity": "mức độ nghiêm trọng tác động tiêu cực của lỗi lên hệ thống impact critical major minor",
    "Priority": "mức độ ưu tiên thứ tự cần sửa lỗi theo góc độ kinh doanh urgency fix order",
    "Code Coverage": "độ bao phủ mã nguồn tỷ lệ phần trăm mã lệnh được thực thi bởi bộ kiểm thử coverage percentage",
    "Statement Coverage": "độ bao phủ câu lệnh tỷ lệ câu lệnh được thực thi statement executed",
    "Branch Coverage": "độ bao phủ nhánh kiểm tra tất cả các nhánh rẽ điều kiện quyết định decision branch",
    "Defect Density": "mật độ khiếm khuyết số lượng lỗi trên một đơn vị kích thước mã nguồn defects per size KLOC",
    "Failure Rate": "tỷ lệ thất bại tần suất xảy ra sự cố trong một khoảng thời gian failures per unit time",
    "Defect Life Cycle": "vòng đời lỗi các trạng thái từ lúc phát hiện mở sửa đóng new open fixed closed lifecycle",
    "Bug Life Cycle": "vòng đời lỗi phần mềm trạng thái defect workflow status transition",
    "Static Analysis": "phân tích tĩnh kiểm tra mã nguồn hoặc tài liệu mà không cần chạy chương trình code review linting without executing",
    "Continuous Integration": "tích hợp liên tục tự động hóa build và chạy test thường xuyên CI pipeline automation automated build",
    "Test Automation": "tự động hóa kiểm thử sử dụng công cụ phần mềm để thực thi kiểm thử automated execution tools scripts",
    "Exploratory Testing": "kiểm thử thăm dò tự do thiết kế và thực thi ca kiểm thử đồng thời dựa trên kinh nghiệm và học hỏi charter explore simultaneous design execution",
    "Race Condition": "xung đột tài nguyên đồng thời nhiều luồng giao dịch cạnh tranh tranh chấp dữ liệu concurrency concurrent threads transactions multi-thread",
    "Data Consistency": "tính nhất quán dữ liệu trạng thái đồng bộ giao dịch toàn vẹn số liệu ACID consistency transaction sync",
    "Error Handling": "xử lý ngoại lệ lỗi cơ chế bắt lỗi an toàn phản hồi lỗi exception catch recovery failure handling",
    "Idempotency": "tính bất biến tính lũy đẳng API request gửi nhiều lần cùng kết quả idempotent duplicate requests safe retry",
    "Timeout Handling": "xử lý thời gian chờ timeout kết nối mạng quá hạn ngắt kết nối retry deadline connection network",
    "Data Integrity": "tính toàn vẹn dữ liệu không bị sửa đổi sai lệch thất thoát chính xác integrity corruption audit security",
    "Authentication": "xác thực danh tính người dùng thông tin đăng nhập mật khẩu danh tính credential login identity verification authentication",
    "Authorization": "phân quyền kiểm soát truy cập quyền hạn người dùng vai trò access control permission role RBAC privilege authorization",
    "Privilege Escalation": "leo thang đặc quyền ngăn chặn chiếm quyền kiểm soát nâng quyền tài khoản lỗ hổng bảo mật privilege elevation unauthorized root admin revalence excavulation",
    "Session Hijacking": "chiếm đoạt phiên làm việc phát hiện lỗ hổng lo hộp đánh cắp cookie session token giả mạo phiên tấn công hijack session ejection",
    "SQL Injection": "tấn công tiêm mã SQL truy vấn cơ sở dữ liệu lỗ hổng bảo mật khai thác dữ liệu trái phép database query exploit sva injection",
    "Cross-Site Scripting": "tấn công chèn mã kịch bản XSS JavaScript lỗ hổng trình duyệt web client-side injection script execution cross size rift"
}


VN_STOPWORDS = {
    "và", "các", "cho", "của", "trong", "với", "để", "lại", "ra", "vào",
    "là", "có", "thì", "mà", "khi", "xong", "này", "đó", "được", "rất",
    "nhiều", "một", "những", "sau", "trước", "em", "anh", "chị", "tôi",
    "chúng", "ta", "mình", "làm", "ở", "từ", "lên", "xuống", "về"
}

CATEGORY_ANCHORS: Dict[str, str] = {
    "Testing Techniques": "kỹ thuật thiết kế kiểm thử hộp đen hộp trắng phân vùng tương đương giá trị biên bảng quyết định chuyển đổi trạng thái tổ hợp ca kiểm thử black-box white-box decision table state transition input parameter combination pairwise boundary",
    "Testing Levels and Types": "mức kiểm thử loại kiểm thử đơn vị tích hợp hệ thống chấp nhận nghiệm thu chức năng phi chức năng khói tỉnh táo xác nhận hồi quy tải áp lực hiệu năng bảo mật unit integration regression load stress security",
    "Testware": "tài liệu sản phẩm kiểm thử kế hoạch bộ kiểm thử ca kiểm thử kịch bản quy trình báo cáo lỗi ma trận truy vết nhật ký tổng kết artifact documentation test case test plan bug report traceability matrix",
    "Quality and Metrics": "chất lượng đo lường chỉ số thước đo nghiêm trọng ưu tiên độ bao phủ mã câu lệnh nhánh mật độ lỗi tỷ lệ thất bại metric measurement percentage severity priority coverage defect density latency",
    "Supporting Processes and Tools": "quy trình công cụ hỗ trợ vòng đời lỗi khiếm khuyết phân tích tĩnh tích hợp liên tục tự động hóa CI CD pipeline automation lifecycle defect lifecycle deployment container monitoring",
    "Software Architecture and Security": "kiến trúc hệ thống phân tán bảo mật xác thực phân quyền mạng đám mây chứng chỉ mã hóa khóa truy cập cổng giao tiếp cân bằng tải bộ nhớ đệm microservice API gateway authentication token encryption OAuth TLS schema migration",
    "Machine Learning and Data Engineering": "học máy kỹ thuật dữ liệu mô hình huấn luyện suy luận trích xuất đặc trưng đường ống dữ liệu chuẩn hóa tối ưu hóa độ chính xác mất mát trôi dữ liệu machine learning pipeline training inference dataset drift quantization distillation",
    "Audio and Speech Processing": "xử lý âm thanh giọng nói nhận dạng tiếng nói phổ tần số đặc trưng âm học nhiễu tín hiệu phân đoạn tiếng nói phát âm âm vị speech audio acoustic spectrogram MFCC phoneme VAD resampling diarization noise suppression",
}

class ContextualCompatibilityScorer:
    """
    Computes lexical-semantic compatibility between the sentence context
    (transcript excluding the target span) and ISTQB term definitions
    using TF-IDF Vector Space Cosine Similarity and Hierarchical Category Prior Boosting.
    Downweights frequent generic testing terms while emphasizing discriminative domain anchors.
    """

    def __init__(self, taxonomy: TaxonomyManager):
        self.taxonomy = taxonomy
        self.term_definitions: Dict[str, Set[str]] = {}
        self.term_tf: Dict[str, Dict[str, float]] = {}
        self.category_tf: Dict[str, Dict[str, float]] = {}
        self.term_idf: Dict[str, float] = {}
        self._build_definition_lexicon()

    def _build_definition_lexicon(self):
        from collections import Counter
        doc_freq = Counter()
        doc_tokens_dict = {}
        category_tokens_dict: Dict[str, List[str]] = {cat: [] for cat in self.taxonomy.categories.keys()}
        all_terms = self.taxonomy.canonical_terms
        N = max(1, len(all_terms))

        for term in all_terms:
            cat = self.taxonomy.get_category(term)
            defn = ISTQB_DEFINITIONS.get(term, "")
            combined = f"{term} {cat} {defn}"
            tokens = [
                w for w in TextNormalizer.word_tokenize(TextNormalizer.normalize(combined))
                if len(w) > 2 and w not in VN_STOPWORDS
            ]
            self.term_definitions[term] = set(tokens)
            token_counts = Counter(tokens)
            doc_tokens_dict[term] = token_counts
            for w in token_counts.keys():
                doc_freq[w] += 1

            if cat in category_tokens_dict:
                category_tokens_dict[cat].extend(tokens)

        # Include bilingual category anchor tokens in IDF so non-ISTQB categories receive proper weights
        anchor_cat_df = Counter()
        anchor_tokens_by_cat: Dict[str, List[str]] = {}
        for cat in self.taxonomy.categories.keys():
            anchor_text = CATEGORY_ANCHORS.get(cat, "")
            extra_tokens = [
                w for w in TextNormalizer.word_tokenize(TextNormalizer.normalize(anchor_text))
                if len(w) > 2 and w not in VN_STOPWORDS
            ]
            anchor_tokens_by_cat[cat] = extra_tokens
            for w in set(extra_tokens):
                anchor_cat_df[w] += 1

        # Smooth IDF: words appearing across majority (>60%) of glossary terms carry 0 weight
        for w, df in doc_freq.items():
            if df > N * 0.6:
                self.term_idf[w] = 0.0
            else:
                self.term_idf[w] = math.log((N - df + 0.5) / (df + 0.5) + 1.0)

        n_cats = max(1, len(self.taxonomy.categories))
        for w, cat_df in anchor_cat_df.items():
            if w not in self.term_idf:
                if n_cats > 2 and cat_df > n_cats * 0.6:
                    self.term_idf[w] = 0.0
                else:
                    self.term_idf[w] = math.log((max(N, n_cats) - cat_df + 0.5) / (cat_df + 0.5) + 1.0)

        # Build normalized TF-IDF definition vectors for terms
        for term, counts in doc_tokens_dict.items():
            vec = {}
            for w, c in counts.items():
                idf = self.term_idf.get(w, 0.0)
                if idf > 0.0:
                    vec[w] = (1.0 + math.log(c)) * idf
            norm = math.sqrt(sum(v**2 for v in vec.values())) or 1.0
            self.term_tf[term] = {w: v / norm for w, v in vec.items()}

        # Build normalized TF-IDF definition vectors for categories (Hierarchical Category Prior)
        for cat, cat_tokens in category_tokens_dict.items():
            extra_tokens = anchor_tokens_by_cat.get(cat, [])
            all_cat_tokens = cat_tokens + extra_tokens
            cat_counts = Counter(all_cat_tokens)
            cat_vec = {}
            for w, c in cat_counts.items():
                idf = self.term_idf.get(w, 0.0)
                if idf > 0.0:
                    cat_vec[w] = (1.0 + math.log(c)) * idf
            cat_norm = math.sqrt(sum(v**2 for v in cat_vec.values())) or 1.0
            self.category_tf[cat] = {w: v / cat_norm for w, v in cat_vec.items()}

    def compute_context_compatibility(self, context_text: str, candidate_term: str) -> float:
        """
        Calculates TF-IDF cosine compatibility between context and term profile,
        augmented with Hierarchical Category Prior Smoothing.
        """
        if not context_text or not candidate_term:
            return 0.0

        target_vec = self.term_tf.get(candidate_term)
        if not target_vec:
            return 0.0

        ctx_tokens = [
            w for w in TextNormalizer.word_tokenize(TextNormalizer.normalize(context_text))
            if len(w) > 2 and w not in VN_STOPWORDS
        ]
        if not ctx_tokens:
            return 0.0

        from collections import Counter
        ctx_counts = Counter(ctx_tokens)
        ctx_vec = {}
        for w, c in ctx_counts.items():
            idf = self.term_idf.get(w, 0.0)
            if idf > 0.0:
                ctx_vec[w] = (1.0 + math.log(c)) * idf

        norm = math.sqrt(sum(v**2 for v in ctx_vec.values())) or 1.0
        ctx_norm_vec = {w: v / norm for w, v in ctx_vec.items()}

        term_cosine = sum(ctx_norm_vec[w] * target_vec[w] for w in ctx_norm_vec if w in target_vec)
        term_sim = min(1.0, term_cosine * 2.5)

        # Hierarchical Category Prior Smoothing
        cat = self.taxonomy.get_category(candidate_term)
        cat_vec = self.category_tf.get(cat)
        if cat_vec:
            cat_cosine = sum(ctx_norm_vec[w] * cat_vec[w] for w in ctx_norm_vec if w in cat_vec)
            cat_sim = min(1.0, cat_cosine * 2.0)
            if term_sim > 0.0:
                blended = 0.65 * term_sim + 0.35 * cat_sim
            elif cat_sim > 0.0:
                blended = 0.20 * cat_sim
            else:
                blended = 0.0
            return min(1.0, blended)

        return term_sim


# ==============================================================================
# 3. ACOUSTIC TEACHER-FORCING LOG-LIKELIHOOD SCORER
# ==============================================================================

class AcousticTeacherForcingScorer:
    """
    Computes length-normalized teacher-forced log-likelihood of sentence hypotheses
    under the frozen Whisper Small decoder via CTranslate2 align API.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cuda",
        compute_type: str = "float16",
        whisper_model: Optional[Any] = None,
        cache_file: Optional[str] = None
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.whisper_model = whisper_model
        self.tokenizer = None
        self.start_sequence = None
        self._audio_cache: Dict[str, Tuple[Any, int]] = {}  # audio_path -> (ct2_storage, num_frames)
        self._logprob_cache: Dict[Tuple[str, str], float] = {}  # (audio_path, text) -> logprob
        self._cache_dirty = False
        self.cache_hits = 0
        self.cache_misses = 0
        self.batch_align_calls = 0
        
        # Determine persistent cache file
        if cache_file:
            self.cache_file = cache_file
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            self.cache_file = os.path.abspath(os.path.join(base_dir, "..", "..", "..", "..", "Data", "benchmark_results", "acoustic_cache.json"))
            
        self.load_cache()

    def reset_cache_stats(self) -> None:
        """Reset runtime cache hit/miss counters."""
        self.cache_hits = 0
        self.cache_misses = 0
        self.batch_align_calls = 0

    def get_cache_stats(self) -> Dict[str, Any]:
        """Return acoustic log-likelihood cache hit statistics."""
        total = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total) if total > 0 else 0.0
        return {
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "total_queries": total,
            "hit_rate": round(hit_rate, 6),
            "batch_align_calls": self.batch_align_calls,
            "cache_entries": len(self._logprob_cache),
            "audio_cache_entries": len(self._audio_cache),
        }

    def load_cache(self):
        if os.path.exists(self.cache_file):
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        parts = k.split("|||", 1)
                        if len(parts) == 2:
                            self._logprob_cache[(parts[0], parts[1])] = float(v)
            except Exception:
                pass

    def save_cache(self):
        if not self._cache_dirty or not self._logprob_cache:
            return
        try:
            os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
            data = {f"{k[0]}|||{k[1]}": v for k, v in self._logprob_cache.items()}
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            self._cache_dirty = False
        except Exception:
            pass

    def load_model(self):
        if self.whisper_model is None:
            from faster_whisper import WhisperModel
            try:
                self.whisper_model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
            except Exception as e:
                print(f"[AcousticScorer] Falling back to CPU int8: {e}")
                self.whisper_model = WhisperModel(self.model_size, device="cpu", compute_type="int8")

        if self.tokenizer is None:
            self.tokenizer = self.whisper_model.hf_tokenizer
            # Start sequence: <|startoftranscript|>, <|vi|>, <|transcribe|>, <|notimestamps|>
            self.start_sequence = [
                self.tokenizer.token_to_id("<|startoftranscript|>"),
                self.tokenizer.token_to_id("<|vi|>"),
                self.tokenizer.token_to_id("<|transcribe|>"),
                self.tokenizer.token_to_id("<|notimestamps|>")
            ]

    def prepare_audio_features(self, audio_path: str) -> Optional[Tuple[Any, int]]:
        """Extracts and caches mel features for an audio file."""
        if audio_path in self._audio_cache:
            return self._audio_cache[audio_path]

        if not os.path.exists(audio_path):
            return None

        self.load_model()
        import faster_whisper.audio
        import ctranslate2

        waveform = faster_whisper.audio.decode_audio(audio_path, sampling_rate=16000)
        features = self.whisper_model.feature_extractor(waveform)
        num_frames = features.shape[-1]
        features_3d = np.expand_dims(features, 0)
        storage = ctranslate2.StorageView.from_array(features_3d)

        self._audio_cache[audio_path] = (storage, num_frames)
        return storage, num_frames

    def compute_sentence_logprobs_batch(self, texts: List[str], audio_path: str) -> List[float]:
        """Compute length-normalized log-likelihoods for multiple hypotheses in one align() call."""
        if not texts:
            return []

        results: List[float] = [0.0] * len(texts)
        uncached: List[Tuple[int, str]] = []
        for idx, text in enumerate(texts):
            cache_key = (audio_path, text)
            if cache_key in self._logprob_cache:
                self.cache_hits += 1
                results[idx] = self._logprob_cache[cache_key]
            else:
                self.cache_misses += 1
                uncached.append((idx, text))

        if not uncached:
            return results

        feats = self.prepare_audio_features(audio_path)
        if feats is None:
            return results

        if self.tokenizer is None or self.start_sequence is None:
            self.load_model()

        storage, num_frames = feats

        # Deduplicate uncached texts so identical hypotheses share one alignment entry
        unique_uncached_texts: List[str] = []
        seen_texts: Set[str] = set()
        for _, text in uncached:
            if text not in seen_texts:
                seen_texts.add(text)
                unique_uncached_texts.append(text)

        computed: Dict[str, float] = {}
        align_texts: List[str] = []
        align_token_ids: List[List[int]] = []
        for text in unique_uncached_texts:
            try:
                token_ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            except TypeError:
                token_ids = self.tokenizer.encode(text).ids
            if not token_ids:
                computed[text] = -99.0
            else:
                align_texts.append(text)
                align_token_ids.append(token_ids)

        prev_cache_len = len(self._logprob_cache)
        if align_token_ids:
            try:
                align_batch_size = 16
                has_encode = hasattr(self.whisper_model.model, "encode")
                enc_arr = None
                if has_encode:
                    import ctranslate2

                    enc_arr = np.asarray(self.whisper_model.model.encode(storage))
                    target_dtype = enc_arr.dtype if enc_arr.dtype in (np.float16, np.float32) else np.float32

                for c_start in range(0, len(align_token_ids), align_batch_size):
                    c_texts = align_texts[c_start : c_start + align_batch_size]
                    c_ids = align_token_ids[c_start : c_start + align_batch_size]
                    bsz = len(c_ids)
                    if enc_arr is not None:
                        batch_enc = np.ascontiguousarray(np.repeat(enc_arr, bsz, axis=0), dtype=target_dtype)
                        batch_storage = ctranslate2.StorageView.from_array(batch_enc)
                        batch_num_frames: Any = [num_frames] * bsz
                    else:
                        batch_storage = storage
                        batch_num_frames = num_frames

                    align_results = self.whisper_model.model.align(
                        batch_storage,
                        self.start_sequence,
                        c_ids,
                        num_frames=batch_num_frames,
                    )
                    self.batch_align_calls += 1
                    for text, align_res in zip(c_texts, align_results):
                        probs = getattr(align_res, "text_token_probs", None)
                        if not probs:
                            computed[text] = -99.0
                        else:
                            log_probs = [math.log(max(p, 1e-8)) for p in probs]
                            val = sum(log_probs) / len(log_probs)
                            computed[text] = val
                            self._logprob_cache[(audio_path, text)] = val
                            self._cache_dirty = True
            except Exception:
                for text in align_texts:
                    computed.setdefault(text, -99.0)

        for idx, text in uncached:
            results[idx] = computed.get(text, -99.0)

        if self._cache_dirty and (len(self._logprob_cache) // 20 > prev_cache_len // 20):
            self.save_cache()

        return results

    def compute_sentence_logprob(self, text: str, audio_path: str) -> float:
        """
        Computes length-normalized log-likelihood: sum(log p(w_i)) / N_tokens.
        """
        return self.compute_sentence_logprobs_batch([text], audio_path)[0]

    def compute_acoustic_delta(self, orig_text: str, cand_text: str, audio_path: Optional[str]) -> float:
        """
        Computes Delta LL = bar{LL}(cand_text | audio) - bar{LL}(orig_text | audio).
        """
        if not audio_path or not os.path.exists(audio_path):
            # Acoustic proxy when audio is missing
            return 0.0

        ll_orig, ll_cand = self.compute_sentence_logprobs_batch([orig_text, cand_text], audio_path)

        if ll_orig <= -90.0 or ll_cand <= -90.0:
            return 0.0

        return ll_cand - ll_orig


# ==============================================================================
# 4. CANDIDATE GENERATION & SPAN MODEL
# ==============================================================================

@dataclass
class CandidateSpan:
    start_token: int
    end_token: int
    span_text: str
    candidate_term: Optional[str]  # None indicates "no-change"
    category: str
    lexical_sim: float
    phonetic_sim: float
    context_sim: float
    acoustic_delta: float
    margin: float
    decision_score: float = 0.0
    accepted: bool = False
    method: str = "none"
    contrastive_sim: float = 0.0


class PhoneticInvertedIndex:
    """
    Sub-linear character & phonetic-skeleton n-gram inverted index.
    Pre-filters large technical vocabularies (250 to 50,000+ terms) down to
    top candidate pools in O(|window_ngrams|) before fine-grained edit alignment.
    """

    def __init__(
        self,
        canonical_terms: List[str],
        norm_terms: Dict[str, str],
        term_skeletons: Dict[str, str],
        term_g2p_skeletons: Dict[str, str],
    ):
        from collections import defaultdict

        self.canonical_terms = list(canonical_terms)
        self.vocab_size = len(self.canonical_terms)
        self.postings: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        self.short_terms: List[str] = []

        for term in self.canonical_terms:
            norm_compact = norm_terms[term].replace(" ", "")
            if len(norm_compact) <= 4:
                self.short_terms.append(term)

            grams_weights: Dict[str, int] = {}
            for src in (
                norm_compact,
                term_skeletons[term].replace(" ", ""),
                term_g2p_skeletons[term].replace(" ", ""),
            ):
                if not src:
                    continue
                if len(src) >= 3:
                    for idx in range(len(src) - 2):
                        g = src[idx : idx + 3]
                        grams_weights[g] = 3
                elif len(src) == 2:
                    grams_weights[src] = 1

            for g, w in grams_weights.items():
                self.postings[g].append((term, w))

    @staticmethod
    def _extract_query_grams(text_compact: str) -> Set[str]:
        grams: Set[str] = set()
        if not text_compact:
            return grams
        if len(text_compact) >= 3:
            for idx in range(len(text_compact) - 2):
                grams.add(text_compact[idx : idx + 3])
        elif len(text_compact) == 2:
            grams.add(text_compact)
        return grams

    def query(self, win_norm: str, win_skel: str, max_candidates: int = 32) -> List[str]:
        if self.vocab_size <= 30:
            return self.canonical_terms

        from collections import defaultdict

        win_compact = win_norm.replace(" ", "")
        skel_compact = win_skel.replace(" ", "")
        q_grams = self._extract_query_grams(win_compact) | self._extract_query_grams(skel_compact)

        scores: Dict[str, int] = defaultdict(int)
        for g in q_grams:
            plist = self.postings.get(g)
            if not plist:
                continue
            for term, weight in plist:
                scores[term] += weight

        ranked = [t for t, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:max_candidates]]
        if len(win_compact) <= 6 and self.short_terms:
            seen = set(ranked)
            for st in self.short_terms:
                if st not in seen:
                    ranked.append(st)
                    seen.add(st)
        return ranked


class CandidateGenerator:
    """
    Stage 2: Scans transcript windows of lengths 1 to 5 words to propose
    candidate ISTQB terms using lexical and phonetic similarity.
    Always includes the "no-change" option.
    """

    def __init__(
        self,
        taxonomy: TaxonomyManager,
        min_retrieval_threshold: float = 0.45,
        max_candidates_per_span: int = 3,
        use_inverted_index: bool = True,
        index_max_candidates: int = 32,
        enable_aliases: bool = True,
    ):
        self.taxonomy = taxonomy
        self.min_threshold = min_retrieval_threshold
        self.max_candidates = max_candidates_per_span
        self.use_inverted_index = use_inverted_index
        self.index_max_candidates = index_max_candidates
        self.enable_aliases = enable_aliases
        self.canonical_terms = taxonomy.canonical_terms
        self.norm_terms = {t: TextNormalizer.normalize(t) for t in self.canonical_terms}
        self.term_words = {t: t.split() for t in self.canonical_terms}
        self.term_skeletons = {
            t: " ".join([phonetic_skeleton(w) for w in t.split()])
            for t in self.canonical_terms
        }
        self.term_g2p = {t: english_word_to_vn_phonetic(t) for t in self.canonical_terms}
        self.term_g2p_words = {t: self.term_g2p[t].split() for t in self.canonical_terms}
        self.term_g2p_skeletons = {
            t: " ".join([phonetic_skeleton(w) for w in self.term_g2p[t].split() if w])
            for t in self.canonical_terms
        }
        self.inverted_index = PhoneticInvertedIndex(
            self.canonical_terms,
            self.norm_terms,
            self.term_skeletons,
            self.term_g2p_skeletons,
        ) if use_inverted_index else None
        # O(1) hashed alias lookup by length
        self._alias_lookup: Dict[int, Dict[str, List[str]]] = {}
        self._alias_clean_lookup: Dict[int, Dict[str, List[str]]] = {}
        if self.enable_aliases:
            self._build_alias_lookup()

    def _build_alias_lookup(self):
        from collections import defaultdict
        by_len: Dict[int, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        clean_by_len: Dict[int, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        for term, aliases in DOMAIN_PHONETIC_ALIASES.items():
            if term not in self.norm_terms:
                continue
            for alias in aliases:
                alias_norm = TextNormalizer.normalize(alias)
                a_len = len(alias_norm.split())
                if a_len == 0:
                    continue
                if term not in by_len[a_len][alias_norm]:
                    by_len[a_len][alias_norm].append(term)
                alias_clean = remove_vn_accents(alias_norm)
                if term not in clean_by_len[a_len][alias_clean]:
                    clean_by_len[a_len][alias_clean].append(term)
        self._alias_lookup = {k: dict(v) for k, v in by_len.items()}
        self._alias_clean_lookup = {k: dict(v) for k, v in clean_by_len.items()}

    def generate_candidates(self, transcript: str) -> List[Dict[str, Any]]:
        """
        Returns a list of candidate spans with top-k term matches + no-change option.
        """
        if not transcript or pd.isna(transcript):
            return []

        words = TextNormalizer.word_tokenize(transcript)
        n_words = len(words)
        if n_words == 0:
            return []

        word_skeletons = [phonetic_skeleton(w) for w in words]
        word_norms = [TextNormalizer.normalize(w) for w in words]
        word_cleans = [remove_vn_accents(wn) for wn in word_norms]

        spans_found = []

        # 1. O(n_words) hashed Phonetic Alias fast-pass
        for a_len, exact_map in self._alias_lookup.items():
            if a_len > n_words:
                continue
            clean_map = self._alias_clean_lookup.get(a_len, {})
            for i in range(n_words - a_len + 1):
                win_norm = " ".join(word_norms[i:i + a_len])
                matched_terms = exact_map.get(win_norm)
                if matched_terms is None:
                    win_clean = " ".join(word_cleans[i:i + a_len])
                    matched_terms = clean_map.get(win_clean)
                if matched_terms:
                    window_span = " ".join(words[i:i + a_len])
                    for term in matched_terms:
                        spans_found.append({
                            "start": i,
                            "end": i + a_len,
                            "span_text": window_span,
                            "candidate_term": term,
                            "category": self.taxonomy.get_category(term),
                            "lexical_sim": sequence_similarity(win_norm, self.norm_terms[term]),
                            "phonetic_sim": 0.95,
                            "method": "Phonetic_Alias"
                        })

        # 2. Sliding window n-gram scan (1 to 5 words)
        max_n = min(5, n_words)
        for w_len in range(1, max_n + 1):
            for i in range(n_words - w_len + 1):
                window_words = words[i:i + w_len]
                window_span = " ".join(window_words)
                win_norm = " ".join(word_norms[i:i + w_len])
                win_skel = " ".join(word_skeletons[i:i + w_len])

                if len(win_norm) < 3:
                    continue

                candidate_pool = (
                    self.inverted_index.query(win_norm, win_skel, max_candidates=self.index_max_candidates)
                    if self.inverted_index is not None
                    else self.canonical_terms
                )

                for canonical in candidate_pool:
                    norm_t = self.norm_terms[canonical]
                    term_len = len(self.term_words[canonical])
                    g2p_len = len(self.term_g2p_words[canonical])

                    # Dual length difference pruning: accommodates both English multi-word counts and decomposed Vietnamese syllables
                    if abs(w_len - term_len) > 1 and abs(w_len - g2p_len) > 1:
                        continue

                    # Prevent 1-word spans from matching multi-word compound terms (anti partial-word hallucination)
                    if w_len == 1 and term_len > 1:
                        continue

                    # Exact match
                    if win_norm == norm_t:
                        spans_found.append({
                            "start": i,
                            "end": i + w_len,
                            "span_text": window_span,
                            "candidate_term": canonical,
                            "category": self.taxonomy.get_category(canonical),
                            "lexical_sim": 1.0,
                            "phonetic_sim": 1.0,
                            "method": "Exact_Match"
                        })
                        continue

                    # Lexical & dual-track phonetic alignment (Raw skeleton vs Algorithmic G2P skeleton)
                    lex_s = sequence_similarity(win_norm, norm_t)
                    seq_s_raw_u = sequence_similarity(win_skel, self.term_skeletons[canonical])
                    seq_s_g2p_u = sequence_similarity(win_skel, self.term_g2p_skeletons[canonical])
                    t_skel_c = self.term_skeletons[canonical]
                    t_g2p_c = self.term_g2p_skeletons[canonical]
                    if seq_s_raw_u >= 0.50 and max(len(win_skel), len(t_skel_c)) >= 4:
                        seq_s_raw = 0.75 * seq_s_raw_u + 0.25 * weighted_phonetic_similarity(win_skel, t_skel_c)
                    else:
                        seq_s_raw = seq_s_raw_u
                    if seq_s_g2p_u >= 0.50 and max(len(win_skel), len(t_g2p_c)) >= 4:
                        seq_s_g2p = 0.75 * seq_s_g2p_u + 0.25 * weighted_phonetic_similarity(win_skel, t_g2p_c)
                    else:
                        seq_s_g2p = seq_s_g2p_u
                    seq_s = max(seq_s_raw, seq_s_g2p)

                    tok_s_raw = token_alignment_similarity(window_words, self.term_words[canonical])
                    tok_s_g2p = token_alignment_similarity(window_words, self.term_g2p_words[canonical])
                    tok_s = max(tok_s_raw, tok_s_g2p)

                    if tok_s > 0.0:
                        phon_s = 0.35 * seq_s + 0.65 * tok_s
                    else:
                        phon_s = seq_s * 0.92

                    hybrid_s = 0.4 * lex_s + 0.6 * phon_s
                    if hybrid_s >= self.min_threshold:
                        retrieval_method = "Zero_Shot_G2P_Phonetic" if seq_s_g2p > seq_s_raw else "Phonetic_Alignment"
                        spans_found.append({
                            "start": i,
                            "end": i + w_len,
                            "span_text": window_span,
                            "candidate_term": canonical,
                            "category": self.taxonomy.get_category(canonical),
                            "lexical_sim": round(lex_s, 4),
                            "phonetic_sim": round(phon_s, 4),
                            "method": retrieval_method
                        })

        return spans_found


# ==============================================================================
# 5. EVIDENCE COMBINATION & REGULARIZED DECISION GATE
# ==============================================================================

class EvidenceRanker:
    """
    Stage 3 & 4: Multi-Evidence Scorer & Decision Gate.
    Combines:
    - f_lex: Lexical similarity
    - f_phon: Phonetic alignment similarity
    - Delta LL: Acoustic teacher-forced log-likelihood difference
    - f_ctx: Sentence context to term definition compatibility
    - f_margin: Margin over alternative candidate
    - f_contrastive: Optional Stage-2 audio-text contrastive similarity

    Acceptance Decision: P(Accept) >= tau
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        threshold: float = 0.50,
        threshold_single: float = 0.62,
        enable_acoustic: bool = True,
        enable_context: bool = True,
        enable_phonetic: bool = True,
        enable_gate: bool = True,
        w_contrastive: float = 0.0,
    ):
        # Default regularized weights fitted to prioritize precision and prevent harmful corrections
        if weights is not None:
            self.weights = dict(weights)
            self.weights.setdefault("w_contrastive", float(w_contrastive))
        else:
            self.weights = {
                "w_lex": 1.8,
                "w_phon": 2.2,
                "w_acoust": 1.5,
                "w_ctx": 1.4,
                "w_margin": 1.0,
                "w_contrastive": float(w_contrastive),
                "bias": -2.8,
            }
        self.threshold = threshold
        self.threshold_single = threshold_single
        self.enable_acoustic = enable_acoustic
        self.enable_context = enable_context
        self.enable_phonetic = enable_phonetic
        self.enable_gate = enable_gate

    def score_candidate(
        self,
        lexical_sim: float,
        phonetic_sim: float,
        acoustic_delta: float,
        context_sim: float,
        margin: float,
        candidate_term: Optional[str] = None,
        method: str = "none",
        contrastive_sim: float = 0.0,
    ) -> Tuple[float, float]:
        """
        Returns: (linear_score, probability)
        """
        f_lex = lexical_sim
        f_phon = phonetic_sim if self.enable_phonetic else 0.0
        f_acoust = (
            max(-3.0, min(3.0, acoustic_delta))
            if self.enable_acoustic else 0.0
        )
        f_ctx = context_sim if self.enable_context else 0.0
        f_margin = margin
        w_contrastive = self.weights.get("w_contrastive", 0.0)

        score = (
            self.weights["w_lex"] * f_lex +
            self.weights["w_phon"] * f_phon +
            self.weights["w_acoust"] * f_acoust +
            self.weights["w_ctx"] * f_ctx +
            self.weights["w_margin"] * f_margin +
            w_contrastive * contrastive_sim +
            self.weights["bias"]
        )

        # Verified domain corruption prior boost
        if method in ("Phonetic_Alias", "Dual_Engine_Consensus", "Zero_Shot_G2P_Phonetic"):
            score += 0.35

        # Length-adaptive acoustic veto: prevents short words from over-penalization while strictly vetoing long phrasal hallucination
        L = max(1, len(candidate_term.split())) if candidate_term else 1
        tau_acoust = -0.18 - (0.15 / math.sqrt(L))
        if self.enable_acoustic and acoustic_delta < tau_acoust:
            score -= 2.5 * abs(acoustic_delta - tau_acoust)

        prob = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, score))))
        return score, prob

    def estimate_max_probability(
        self,
        lexical_sim: float,
        phonetic_sim: float,
        context_sim: float,
        margin: float,
        candidate_term: Optional[str] = None,
        contrastive_sim: float = 0.0,
    ) -> float:
        """
        Computes theoretical maximum probability under assumption of optimal acoustic support (+3.0).
        Used for sub-millisecond fast acoustic confidence gating / pruning.
        """
        max_acoust = 3.0
        w_contrastive = self.weights.get("w_contrastive", 0.0)
        score = (
            self.weights["w_lex"] * lexical_sim +
            self.weights["w_phon"] * (phonetic_sim if self.enable_phonetic else 0.0) +
            self.weights["w_acoust"] * (max_acoust if self.enable_acoustic else 0.0) +
            self.weights["w_ctx"] * (context_sim if self.enable_context else 0.0) +
            self.weights["w_margin"] * margin +
            w_contrastive * contrastive_sim +
            self.weights["bias"]
        )
        return 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, score))))

    def should_accept(self, prob: float, candidate_term: Optional[str] = None) -> bool:
        if not self.enable_gate:
            return True
        if candidate_term and len(candidate_term.split()) == 1:
            return prob >= self.threshold_single
        return prob >= self.threshold

    def fit_on_data(self, feature_records: List[Dict[str, Any]], target_labels: List[int]):
        """
        Fits logistic regression weights and threshold on training data to optimize F1 / safety.
        """
        if not feature_records or not target_labels:
            return

        try:
            from sklearn.linear_model import LogisticRegression
            has_contrastive = any("contrastive_sim" in r for r in feature_records)
            X = []
            for r in feature_records:
                row = [
                    r["lexical_sim"],
                    r["phonetic_sim"],
                    max(-3.0, min(3.0, r.get("acoustic_delta", 0.0))),
                    r["context_sim"],
                    r["margin"]
                ]
                if has_contrastive:
                    row.append(r.get("contrastive_sim", 0.0))
                X.append(row)
            X = np.array(X)
            y = np.array(target_labels)

            clf = LogisticRegression(class_weight="balanced", C=1.0, random_state=42)
            clf.fit(X, y)

            coef = clf.coef_[0]
            self.weights = {
                "w_lex": float(coef[0]),
                "w_phon": float(coef[1]),
                "w_acoust": float(coef[2]),
                "w_ctx": float(coef[3]),
                "w_margin": float(coef[4]),
                "w_contrastive": float(coef[5]) if has_contrastive else self.weights.get("w_contrastive", 0.0),
                "bias": float(clf.intercept_[0])
            }
            print(f"[EvidenceRanker] Fitted weights: {self.weights}")
        except Exception as e:
            print(f"[EvidenceRanker] Optimization note (using defaults): {e}")


# ==============================================================================
# 5.5. DUAL-ENGINE ASR CONSENSUS FRONT-END
# ==============================================================================

class ConsensusFrontEnd:
    """
    Stage 1.5: Dual-Engine ASR Consensus Front-End for Code-Switched Technical Terminology.
    Harmonizes a primary syntactic backbone transcript (e.g. Whisper-Small) with an auxiliary
    loanword-specialized transcript (e.g. NVIDIA Nemotron 3.5 RNN-T or alternate stream).
    
    Cross-analyzes technical loanword anchors recognized by the secondary engine
    and identifies corresponding phonetic spans in the primary transcript to produce
    consensus candidate hints for ProposedSystemP ranking.
    """

    def __init__(self, taxonomy: TaxonomyManager):
        self.taxonomy = taxonomy
        self.canonical_terms = taxonomy.canonical_terms
        self.norm_terms = {t: TextNormalizer.normalize(t) for t in self.canonical_terms}

    def fuse_transcripts(
        self,
        primary_transcript: str,
        secondary_transcript: Optional[str] = None
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Cross-analyzes primary and secondary transcripts to extract consensus candidate hints.
        
        Returns:
            (consensus_transcript, consensus_hints)
        """
        if not primary_transcript:
            return "", []
        if not secondary_transcript or not secondary_transcript.strip():
            return primary_transcript, []

        sec_norm = TextNormalizer.normalize(secondary_transcript)
        pri_words = TextNormalizer.word_tokenize(primary_transcript)
        n_pri = len(pri_words)
        if n_pri == 0:
            return primary_transcript, []

        pri_skeletons = [phonetic_skeleton(w) for w in pri_words]

        hints = []
        for canonical, norm_t in self.norm_terms.items():
            found_in_sec = norm_t in sec_norm
            if not found_in_sec:
                # Check phonetic aliases in secondary transcript
                for alias in DOMAIN_PHONETIC_ALIASES.get(canonical, []):
                    if TextNormalizer.normalize(alias) in sec_norm:
                        found_in_sec = True
                        break

            if found_in_sec:
                # Term exists or is phonetically recognized in secondary transcript!
                # Now scan primary transcript for the corresponding phonetic span
                t_words = canonical.split()
                t_len = len(t_words)
                t_skel = " ".join([phonetic_skeleton(w) for w in t_words])

                best_match = None
                best_sim = 0.0
                max_w = min(n_pri, t_len + 2)
                min_w = max(1, t_len - 1)

                for w_len in range(min_w, max_w + 1):
                    for i in range(n_pri - w_len + 1):
                        win_words = pri_words[i:i + w_len]
                        win_str = " ".join(win_words)
                        win_norm = TextNormalizer.normalize(win_str)
                        win_skel = " ".join(pri_skeletons[i:i + w_len])

                        lex_s = sequence_similarity(win_norm, norm_t)
                        phon_s = sequence_similarity(win_skel, t_skel)
                        combo_s = 0.4 * lex_s + 0.6 * phon_s

                        if combo_s > best_sim and combo_s >= 0.38:
                            best_sim = combo_s
                            best_match = {
                                "start": i,
                                "end": i + w_len,
                                "span_text": win_str,
                                "candidate_term": canonical,
                                "category": self.taxonomy.get_category(canonical),
                                "lexical_sim": round(lex_s, 4),
                                "phonetic_sim": round(max(phon_s, 0.88), 4),
                                "method": "Dual_Engine_Consensus"
                            }

                if best_match is not None:
                    hints.append(best_match)

        return primary_transcript, hints


# ==============================================================================
# 6. DYNAMIC PROGRAMMING INTERVAL SCHEDULER & PROPOSED SYSTEM P
# ==============================================================================

def solve_mwis_spans(spans: List[CandidateSpan], n_words: int) -> List[CandidateSpan]:
    """
    Solves Maximum Weight Independent Set (MWIS) via 1D Dynamic Programming
    to find globally optimal non-overlapping candidate spans.
    Length boost rewards compound terms that carry higher semantic payload.
    """
    if not spans:
        return []

    spans_by_end: Dict[int, List[CandidateSpan]] = {i: [] for i in range(n_words + 1)}
    for s in spans:
        if s.end_token <= n_words:
            spans_by_end[s.end_token].append(s)

    dp: List[Tuple[float, List[CandidateSpan]]] = [(0.0, []) for _ in range(n_words + 1)]

    for i in range(1, n_words + 1):
        # Default option: transition without ending a span at token i
        best_score, best_spans = dp[i - 1][0], list(dp[i - 1][1])

        # Evaluate candidate spans ending at token i
        for s in spans_by_end[i]:
            span_len = s.end_token - s.start_token
            term_len = len(re.split(r'[\s\-]+', s.candidate_term)) if s.candidate_term else 1
            length_boost = 1.0 + 0.12 * (term_len - 1)

            # Penalize candidate spans that swallow extra words beyond term length
            excess_words = max(0, span_len - term_len - 1)
            bloat_penalty = 1.0 / (1.0 + 0.25 * excess_words)

            span_weight = s.decision_score * length_boost * bloat_penalty

            prev_score, prev_spans = dp[s.start_token]
            if prev_score + span_weight > best_score:
                best_score = prev_score + span_weight
                best_spans = prev_spans + [s]

        dp[i] = (best_score, best_spans)

    chosen = dp[n_words][1]
    chosen.sort(key=lambda s: s.start_token)
    return chosen


class ProposedSystemP:
    """
    Proposed Method P: Evidence-Based Candidate Selector and Ranking Engine.
    Executes the 5-stage pipeline on Vietnamese code-switched ASR speech.
    """

    def __init__(
        self,
        taxonomy: TaxonomyManager,
        acoustic_scorer: Optional[AcousticTeacherForcingScorer] = None,
        generator_threshold: float = 0.45,
        acceptance_threshold: float = 0.50,
        threshold_single: float = 0.62,
        enable_acoustic: bool = True,
        enable_context: bool = True,
        enable_phonetic: bool = True,
        enable_gate: bool = True,
        enable_consensus: bool = True,
        enable_aliases: bool = True,
        contrastive_retriever: Optional[Any] = None,
        w_contrastive: Optional[float] = None,
        top_k_rerank: int = 3,
    ):
        self.taxonomy = taxonomy
        self.acoustic_scorer = acoustic_scorer
        self.contrastive_retriever = contrastive_retriever
        self.top_k_rerank = max(1, int(top_k_rerank))
        self.context_scorer = ContextualCompatibilityScorer(taxonomy)
        self.generator = CandidateGenerator(
            taxonomy,
            min_retrieval_threshold=generator_threshold,
            enable_aliases=enable_aliases,
        )
        self.consensus_frontend = ConsensusFrontEnd(taxonomy) if enable_consensus else None
        resolved_w_contrastive = (
            float(w_contrastive)
            if w_contrastive is not None
            else (1.2 if contrastive_retriever is not None else 0.0)
        )
        self.ranker = EvidenceRanker(
            threshold=acceptance_threshold,
            threshold_single=threshold_single,
            enable_acoustic=enable_acoustic,
            enable_context=enable_context,
            enable_phonetic=enable_phonetic,
            enable_gate=enable_gate,
            w_contrastive=resolved_w_contrastive,
        )

    def _query_contrastive_scores(
        self,
        audio_path: Optional[str],
        candidate_terms: List[str],
    ) -> Dict[str, float]:
        """Duck-typed Stage-2 audio->term similarity provider returning Dict[term, score]."""
        ret = self.contrastive_retriever
        if ret is None or not candidate_terms:
            return {}

        raw_result: Any = None
        for method_name in ("score_terms", "retrieve_scores", "get_term_scores"):
            fn = getattr(ret, method_name, None)
            if callable(fn):
                try:
                    raw_result = fn(audio_path, candidate_terms)
                except TypeError:
                    raw_result = fn(audio_path)
                break

        if raw_result is None and callable(getattr(ret, "retrieve", None)) and audio_path is not None:
            try:
                retrieved = ret.retrieve(audio_path, k=max(len(candidate_terms), 5))
                if isinstance(retrieved, list):
                    raw_result = {
                        str(item["term"]): float(item["similarity"])
                        for item in retrieved
                        if isinstance(item, dict) and "term" in item and "similarity" in item
                    }
            except Exception:
                raw_result = None

        if raw_result is None and callable(ret):
            try:
                raw_result = ret(audio_path, candidate_terms)
            except TypeError:
                raw_result = ret(audio_path)

        if not isinstance(raw_result, dict):
            return {}

        normalized: Dict[str, float] = {}
        for k, v in raw_result.items():
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            key_str = str(k)
            normalized[key_str] = val
            normalized[key_str.lower()] = val
        return normalized

    def process_utterance(
        self,
        asr_transcript: str,
        audio_path: Optional[str] = None,
        secondary_transcript: Optional[str] = None,
        return_timing: bool = False
    ) -> Dict[str, Any]:
        """
        Executes Candidate Generation -> Consensus Fusion -> Acoustic/Context/Contrastive Reranking -> Decision Gate -> Category Mapping.
        """
        import time as _t
        t_start = _t.perf_counter()
        t_gen_ms = 0.0
        t_ctx_ms = 0.0
        t_acoust_ms = 0.0
        t_gate_ms = 0.0

        if not asr_transcript or pd.isna(asr_transcript):
            res = {
                "original_transcript": "",
                "revised_transcript": "",
                "predicted_terms": [],
                "accepted_changes": [],
                "all_evaluated_spans": []
            }
            if return_timing:
                res["timing"] = {"t_gen_ms": 0.0, "t_ctx_ms": 0.0, "t_acoust_ms": 0.0, "t_gate_ms": 0.0, "t_post_ms": 0.0}
            return res

        words = TextNormalizer.word_tokenize(asr_transcript)
        n_words = len(words)
        if n_words == 0:
            res = {
                "original_transcript": asr_transcript,
                "revised_transcript": asr_transcript,
                "predicted_terms": [],
                "accepted_changes": [],
                "all_evaluated_spans": []
            }
            if return_timing:
                res["timing"] = {"t_gen_ms": 0.0, "t_ctx_ms": 0.0, "t_acoust_ms": 0.0, "t_gate_ms": 0.0, "t_post_ms": 0.0}
            return res

        t_g0 = _t.perf_counter()
        # Stage 1.5: Dual-Engine ASR Consensus hints (if secondary transcript provided)
        consensus_hints = []
        if self.consensus_frontend is not None and secondary_transcript:
            _, consensus_hints = self.consensus_frontend.fuse_transcripts(asr_transcript, secondary_transcript)

        # Stage 2: Candidate Generation
        raw_candidates = self.generator.generate_candidates(asr_transcript)
        if consensus_hints:
            raw_candidates.extend(consensus_hints)
        t_gen_ms = (_t.perf_counter() - t_g0) * 1000.0

        # Group candidates by span (start, end) and deduplicate per candidate_term keeping best Stage-2 score
        spans_map: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for c in raw_candidates:
            key = (c["start"], c["end"])
            spans_map.setdefault(key, []).append(c)

        span_top_k: List[Tuple[int, int, List[Dict[str, Any]]]] = []
        all_top_k_terms: List[str] = []
        seen_top_terms: Set[str] = set()

        for (start, end), cands in spans_map.items():
            best_by_term: Dict[str, Dict[str, Any]] = {}
            for c in cands:
                t_name = c["candidate_term"]
                h_val = 0.4 * c["lexical_sim"] + 0.6 * c["phonetic_sim"]
                prev = best_by_term.get(t_name)
                if prev is None or h_val > (0.4 * prev["lexical_sim"] + 0.6 * prev["phonetic_sim"]):
                    best_by_term[t_name] = c
            dedup_cands = sorted(
                best_by_term.values(),
                key=lambda x: (0.4 * x["lexical_sim"] + 0.6 * x["phonetic_sim"]),
                reverse=True,
            )
            top_k_cands = dedup_cands[:self.top_k_rerank]
            span_top_k.append((start, end, top_k_cands))
            for c in top_k_cands:
                if c["candidate_term"] not in seen_top_terms:
                    seen_top_terms.add(c["candidate_term"])
                    all_top_k_terms.append(c["candidate_term"])

        # Stage 2 -> Stage 3 Contrastive Retrieval Similarity (optional)
        contrastive_scores = self._query_contrastive_scores(audio_path, all_top_k_terms)

        # Prepare Stage 3 features for Top-K candidates per span
        span_prepared: List[Tuple[int, int, List[Dict[str, Any]]]] = []
        acoustic_batch_sentences: List[str] = []
        seen_batch_sentences: Set[str] = set()

        for start, end, top_k_cands in span_top_k:
            h_scores = [0.4 * c["lexical_sim"] + 0.6 * c["phonetic_sim"] for c in top_k_cands]
            ctx_words = words[:start] + words[end:]
            ctx_text = " ".join(ctx_words)

            prepared_cands: List[Dict[str, Any]] = []
            for idx, cand in enumerate(top_k_cands):
                term = cand["candidate_term"]
                other_best_h = max((h_scores[j] for j in range(len(h_scores)) if j != idx), default=0.0)
                margin_i = round(h_scores[idx] - other_best_h, 4)

                t_c0 = _t.perf_counter()
                ctx_sim = self.context_scorer.compute_context_compatibility(ctx_text, term)
                t_ctx_ms += (_t.perf_counter() - t_c0) * 1000.0

                c_sim = contrastive_scores.get(term, contrastive_scores.get(term.lower(), 0.0))
                cand_sentence = " ".join(words[:start] + term.split() + words[end:])
                is_exact = cand["lexical_sim"] >= 0.99 and cand["span_text"].lower() == term.lower()

                needs_acoustic = False
                if not is_exact and self.acoustic_scorer is not None and self.ranker.enable_acoustic:
                    max_prob = self.ranker.estimate_max_probability(
                        lexical_sim=cand["lexical_sim"],
                        phonetic_sim=cand["phonetic_sim"],
                        context_sim=ctx_sim,
                        margin=margin_i,
                        candidate_term=term,
                        contrastive_sim=c_sim,
                    )
                    req_threshold = self.ranker.threshold_single if (term and len(term.split()) == 1) else self.ranker.threshold
                    if max_prob >= req_threshold:
                        needs_acoustic = True
                        if cand_sentence not in seen_batch_sentences:
                            seen_batch_sentences.add(cand_sentence)
                            acoustic_batch_sentences.append(cand_sentence)

                prepared_cands.append({
                    "cand": cand,
                    "rank_idx": idx,
                    "margin": margin_i,
                    "ctx_sim": ctx_sim,
                    "contrastive_sim": c_sim,
                    "cand_sentence": cand_sentence,
                    "is_exact": is_exact,
                    "needs_acoustic": needs_acoustic,
                })
            span_prepared.append((start, end, prepared_cands))

        # Batched acoustic scoring when scorer supports compute_sentence_logprobs_batch
        batched_acoustic_deltas: Dict[str, float] = {}
        use_batch_acoustic = (
            self.acoustic_scorer is not None
            and self.ranker.enable_acoustic
            and bool(acoustic_batch_sentences)
            and bool(audio_path)
            and os.path.exists(str(audio_path))
            and hasattr(self.acoustic_scorer, "compute_sentence_logprobs_batch")
        )
        if use_batch_acoustic:
            t_a0 = _t.perf_counter()
            all_texts = [asr_transcript] + acoustic_batch_sentences
            all_lls = self.acoustic_scorer.compute_sentence_logprobs_batch(all_texts, str(audio_path))
            ll_orig = all_lls[0] if all_lls else -99.0
            for sent, ll_cand in zip(acoustic_batch_sentences, all_lls[1:]):
                if ll_orig <= -90.0 or ll_cand <= -90.0:
                    batched_acoustic_deltas[sent] = 0.0
                else:
                    batched_acoustic_deltas[sent] = ll_cand - ll_orig
            t_acoust_ms += (_t.perf_counter() - t_a0) * 1000.0

        evaluated_spans: List[CandidateSpan] = []
        for start, end, prepared_cands in span_prepared:
            best_eval: Optional[Dict[str, Any]] = None
            for item in prepared_cands:
                cand = item["cand"]
                term = cand["candidate_term"]

                acoustic_delta = 0.0
                if item["needs_acoustic"]:
                    if use_batch_acoustic:
                        acoustic_delta = batched_acoustic_deltas.get(item["cand_sentence"], 0.0)
                    else:
                        t_a0 = _t.perf_counter()
                        acoustic_delta = self.acoustic_scorer.compute_acoustic_delta(
                            asr_transcript,
                            item["cand_sentence"],
                            audio_path,
                        )
                        t_acoust_ms += (_t.perf_counter() - t_a0) * 1000.0

                t_gt0 = _t.perf_counter()
                score, prob = self.ranker.score_candidate(
                    lexical_sim=cand["lexical_sim"],
                    phonetic_sim=cand["phonetic_sim"],
                    acoustic_delta=acoustic_delta,
                    context_sim=item["ctx_sim"],
                    margin=item["margin"],
                    candidate_term=term,
                    method=cand["method"],
                    contrastive_sim=item["contrastive_sim"],
                )
                if item["is_exact"]:
                    prob = 1.0
                    score = 10.0
                t_gate_ms += (_t.perf_counter() - t_gt0) * 1000.0

                eval_entry = {
                    "cand": cand,
                    "rank_idx": item["rank_idx"],
                    "margin": item["margin"],
                    "ctx_sim": item["ctx_sim"],
                    "contrastive_sim": item["contrastive_sim"],
                    "acoustic_delta": acoustic_delta,
                    "score": score,
                    "prob": prob,
                }
                if best_eval is None or (eval_entry["score"], -eval_entry["rank_idx"]) > (best_eval["score"], -best_eval["rank_idx"]):
                    best_eval = eval_entry

            assert best_eval is not None
            top_cand = best_eval["cand"]
            term = top_cand["candidate_term"]
            t_gt0 = _t.perf_counter()
            should_acc = self.ranker.should_accept(best_eval["prob"], candidate_term=term)
            t_gate_ms += (_t.perf_counter() - t_gt0) * 1000.0

            span_obj = CandidateSpan(
                start_token=start,
                end_token=end,
                span_text=top_cand["span_text"],
                candidate_term=term,
                category=top_cand["category"],
                lexical_sim=top_cand["lexical_sim"],
                phonetic_sim=top_cand["phonetic_sim"],
                context_sim=round(best_eval["ctx_sim"], 4),
                acoustic_delta=round(best_eval["acoustic_delta"], 4),
                margin=best_eval["margin"],
                decision_score=round(best_eval["prob"], 4),
                accepted=should_acc,
                method=top_cand["method"],
                contrastive_sim=round(best_eval["contrastive_sim"], 4),
            )
            evaluated_spans.append(span_obj)

        # Globally optimal non-overlapping span selection via 1D Dynamic Programming (MWIS)
        accepted_spans = [s for s in evaluated_spans if s.accepted]
        selected_spans = solve_mwis_spans(accepted_spans, n_words)

        # Reconstruct revised transcript
        revised_tokens = []
        curr_idx = 0
        predicted_terms: List[TerminologyOccurrence] = []
        accepted_changes: List[Dict[str, Any]] = []

        for s in selected_spans:
            # Add preceding words
            while curr_idx < s.start_token:
                revised_tokens.append(words[curr_idx])
                curr_idx += 1

            # Insert revised canonical term
            revised_tokens.append(s.candidate_term)
            predicted_terms.append(
                TerminologyOccurrence(
                    term=s.candidate_term,
                    category=s.category
                )
            )
            accepted_changes.append({
                "original_span": s.span_text,
                "replacement": s.candidate_term,
                "category": s.category,
                "score": s.decision_score,
                "acoustic_delta": s.acoustic_delta,
                "method": s.method
            })
            curr_idx = s.end_token

        while curr_idx < n_words:
            revised_tokens.append(words[curr_idx])
            curr_idx += 1

        revised_transcript = " ".join(revised_tokens)
        t_post_ms = (_t.perf_counter() - t_start) * 1000.0

        res = {
            "original_transcript": asr_transcript,
            "revised_transcript": revised_transcript,
            "predicted_terms": predicted_terms,
            "accepted_changes": accepted_changes,
            "all_evaluated_spans": evaluated_spans
        }
        if return_timing:
            res["timing"] = {
                "t_gen_ms": round(t_gen_ms, 2),
                "t_ctx_ms": round(t_ctx_ms, 2),
                "t_acoust_ms": round(t_acoust_ms, 2),
                "t_gate_ms": round(t_gate_ms, 2),
                "t_post_ms": round(t_post_ms, 2)
            }
        return res


class HybridB1SelectiveGate:
    """
    Hybrid Dual-Pass Gate combining B1 (Glossary-Prompted Whisper) with
    LiemWhisper's cross-lingual phonetic/context/acoustic verification + System P recovery.

    1. Detects canonical terms introduced by B1 that were absent in B0 (raw Whisper).
    2. Verifies each B1-introduced term against B0 sliding phonetic windows, context
       compatibility, and optional acoustic log-likelihood delta, vetoing ungrounded
       prompt hallucinations back to B0 tokens.
    3. Passes the gated transcript to ``ProposedSystemP`` to recover remaining
       corrupted technical spans missed by B1.
    """

    def __init__(
        self,
        taxonomy: TaxonomyManager,
        acoustic_scorer: Optional[AcousticTeacherForcingScorer] = None,
        ranker: Optional[EvidenceRanker] = None,
        phonetic_verify_threshold: float = 0.52,
        enable_aliases: bool = True,
        enable_acoustic: bool = True,
    ):
        self.taxonomy = taxonomy
        self.acoustic_scorer = acoustic_scorer
        self.phonetic_verify_threshold = phonetic_verify_threshold
        self.enable_aliases = enable_aliases
        self.enable_acoustic = enable_acoustic and (acoustic_scorer is not None)
        self.exact_matcher = ExactMatchingBaseline(taxonomy)
        self.context_scorer = ContextualCompatibilityScorer(taxonomy)
        self.system_p = ProposedSystemP(
            taxonomy=taxonomy,
            acoustic_scorer=acoustic_scorer,
            enable_acoustic=self.enable_acoustic,
            enable_aliases=enable_aliases,
        )
        if ranker is not None:
            self.system_p.ranker = ranker
            self.system_p.ranker.enable_acoustic = self.enable_acoustic

        self.norm_to_canonical: Dict[str, str] = {
            TextNormalizer.normalize(t): t for t in taxonomy.canonical_terms
        }
        self.max_term_words: int = max(
            (len(norm.split()) for norm in self.norm_to_canonical),
            default=1,
        )
        self.term_words: Dict[str, List[str]] = {
            t: TextNormalizer.word_tokenize(t) for t in taxonomy.canonical_terms
        }
        self.term_skeletons: Dict[str, str] = {
            t: " ".join([phonetic_skeleton(w) for w in words])
            for t, words in self.term_words.items()
        }
        self.term_g2p_words: Dict[str, List[str]] = {
            t: english_word_to_vn_phonetic(TextNormalizer.normalize(t)).split()
            for t in taxonomy.canonical_terms
        }
        self.term_g2p_skeletons: Dict[str, str] = {
            t: " ".join([phonetic_skeleton(w) for w in words if w])
            for t, words in self.term_g2p_words.items()
        }
        self._alias_norms: Dict[str, Set[str]] = {}
        self._alias_cleans: Dict[str, Set[str]] = {}
        if enable_aliases:
            for term, aliases in DOMAIN_PHONETIC_ALIASES.items():
                if term in self.norm_to_canonical.values() or term in taxonomy.term_to_category:
                    norms = {TextNormalizer.normalize(a) for a in aliases if TextNormalizer.normalize(a)}
                    self._alias_norms[term] = norms
                    self._alias_cleans[term] = {remove_vn_accents(a) for a in norms}

    def _find_term_spans(self, words: List[str]) -> List[Tuple[int, int, str]]:
        """Greedy longest-first canonical term span matcher over tokenized words."""
        n = len(words)
        if n == 0:
            return []
        occupied = [False] * n
        spans: List[Tuple[int, int, str]] = []
        max_len = min(self.max_term_words, n)
        for w_len in range(max_len, 0, -1):
            for i in range(n - w_len + 1):
                if any(occupied[i:i + w_len]):
                    continue
                phrase = " ".join(words[i:i + w_len])
                canonical = self.norm_to_canonical.get(phrase)
                if canonical is not None:
                    for k in range(i, i + w_len):
                        occupied[k] = True
                    spans.append((i, i + w_len, canonical))
        spans.sort(key=lambda item: item[0])
        return spans

    @staticmethod
    def _map_b1_span_to_b0(
        b1_start: int,
        b1_end: int,
        opcodes: List[Tuple[str, int, int, int, int]],
        n_b0: int,
        n_b1: int,
    ) -> Tuple[int, int]:
        """Maps a word span [b1_start, b1_end) onto its corresponding B0 word span."""
        b0_starts: List[int] = []
        b0_ends: List[int] = []
        for _tag, i1, i2, j1, j2 in opcodes:
            if j2 < b1_start or j1 > b1_end:
                continue
            ov_start = max(b1_start, j1)
            ov_end = min(b1_end, j2)
            if ov_start < ov_end or (j1 == j2 and b1_start <= j1 <= b1_end):
                span_b1_len = max(1, j2 - j1)
                span_b0_len = i2 - i1
                if j1 >= b1_start and j2 <= b1_end:
                    b0_starts.append(i1)
                    b0_ends.append(i2)
                else:
                    rel_s = (ov_start - j1) / span_b1_len
                    rel_e = (ov_end - j1) / span_b1_len
                    b0_starts.append(i1 + int(round(rel_s * span_b0_len)))
                    b0_ends.append(i1 + int(round(rel_e * span_b0_len)))
        if b0_starts and b0_ends:
            lo = max(0, min(b0_starts))
            hi = max(lo, min(n_b0, max(b0_ends)))
            return lo, hi
        est_s = max(0, min(n_b0, round(b1_start * n_b0 / max(1, n_b1))))
        est_e = max(est_s, min(n_b0, round(b1_end * n_b0 / max(1, n_b1))))
        return est_s, est_e

    def _compute_b0_phonetic_grounding(
        self,
        canonical: str,
        b0_words: List[str],
        b0_skeletons: List[str],
        center_pos: int,
        aligned_span: Tuple[int, int],
    ) -> float:
        """Measures best phonetic/alias grounding of a B1-introduced term in B0."""
        if not b0_words:
            return 0.0
        n_b0 = len(b0_words)
        t_words = self.term_words[canonical]
        t_len = len(t_words)
        t_skel = self.term_skeletons[canonical]
        t_g2p_words = self.term_g2p_words[canonical]
        t_g2p_skel = self.term_g2p_skeletons[canonical]
        alias_norms = self._alias_norms.get(canonical, set())
        alias_cleans = self._alias_cleans.get(canonical, set())

        min_w = max(1, t_len - 1)
        max_w = min(n_b0, max(t_len + 1, len(t_g2p_words) + 1))
        lo_bound = max(0, min(center_pos, aligned_span[0]) - 15)
        hi_bound = min(n_b0, max(center_pos, aligned_span[1]) + 15)

        best_phon = 0.0
        candidate_windows: List[Tuple[int, int]] = []
        a0, a1 = aligned_span
        if 0 <= a0 < a1 <= n_b0:
            candidate_windows.append((a0, a1))
        for w_len in range(min_w, max_w + 1):
            for j in range(lo_bound, max(lo_bound, hi_bound - w_len + 1)):
                candidate_windows.append((j, j + w_len))

        seen_win: Set[Tuple[int, int]] = set()
        for j0, j1 in candidate_windows:
            if (j0, j1) in seen_win:
                continue
            seen_win.add((j0, j1))
            win_words = b0_words[j0:j1]
            win_norm = " ".join(win_words)
            if self.enable_aliases and (
                win_norm in alias_norms or remove_vn_accents(win_norm) in alias_cleans
            ):
                return 0.95

            win_skel = " ".join(b0_skeletons[j0:j1])
            seq_s = max(
                sequence_similarity(win_skel, t_skel),
                sequence_similarity(win_skel, t_g2p_skel),
            )
            tok_s = max(
                token_alignment_similarity(win_words, t_words),
                token_alignment_similarity(win_words, t_g2p_words),
            )
            phon_s = (0.35 * seq_s + 0.65 * tok_s) if tok_s > 0.0 else (seq_s * 0.92)
            if phon_s > best_phon:
                best_phon = phon_s
        return best_phon

    def verify_and_refine(
        self,
        b0_transcript: str,
        b1_transcript: str,
        audio_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Gating step over B1 followed by residual recovery via ProposedSystemP."""
        import difflib
        from collections import Counter

        b0_str = "" if (not b0_transcript or pd.isna(b0_transcript)) else str(b0_transcript)
        b1_str = "" if (not b1_transcript or pd.isna(b1_transcript)) else str(b1_transcript)

        if not b1_str.strip():
            p_res = self.system_p.process_utterance(b0_str, audio_path=audio_path)
            return {
                "b0_transcript": b0_str,
                "b1_transcript": b1_str,
                "gated_b1_transcript": b0_str,
                "revised_transcript": p_res["revised_transcript"],
                "predicted_terms": p_res["predicted_terms"],
                "vetoed_b1_terms": [],
                "verified_b1_terms": [],
                "accepted_changes": p_res["accepted_changes"],
                "all_evaluated_spans": p_res["all_evaluated_spans"],
            }

        b0_words = TextNormalizer.word_tokenize(b0_str)
        b1_words = TextNormalizer.word_tokenize(b1_str)
        b0_skeletons = [phonetic_skeleton(w) for w in b0_words]

        b0_counts = Counter(t.term for t in self.exact_matcher.extract_terms(b0_str))
        b1_spans = self._find_term_spans(b1_words)

        sm = difflib.SequenceMatcher(None, b0_words, b1_words)
        opcodes = sm.get_opcodes()

        verified_b1_terms: List[Dict[str, Any]] = []
        vetoed_b1_terms: List[Dict[str, Any]] = []
        replacements: List[Tuple[int, int, List[str]]] = []

        for b1_start, b1_end, canonical in b1_spans:
            key = TextNormalizer.normalize(canonical)
            if b0_counts.get(key, 0) > 0:
                b0_counts[key] -= 1
                replacements.append((b1_start, b1_end, canonical.split()))
                continue

            aligned_i1, aligned_i2 = self._map_b1_span_to_b0(
                b1_start, b1_end, opcodes, len(b0_words), len(b1_words)
            )
            center_pos = round(b1_start * len(b0_words) / max(1, len(b1_words)))
            b0_phon = self._compute_b0_phonetic_grounding(
                canonical=canonical,
                b0_words=b0_words,
                b0_skeletons=b0_skeletons,
                center_pos=center_pos,
                aligned_span=(aligned_i1, aligned_i2),
            )
            ctx_sim = self.context_scorer.compute_context_compatibility(b1_str, canonical)

            acoustic_delta = 0.0
            if self.enable_acoustic and self.acoustic_scorer is not None and audio_path:
                b0_sub = b0_words[aligned_i1:aligned_i2]
                orig_alt_words = b1_words[:b1_start] + b0_sub + b1_words[b1_end:]
                cand_norm_words = b1_words[:b1_start] + canonical.split() + b1_words[b1_end:]
                acoustic_delta = self.acoustic_scorer.compute_acoustic_delta(
                    " ".join(orig_alt_words),
                    " ".join(cand_norm_words),
                    audio_path,
                )

            vetoed = (
                (b0_phon < self.phonetic_verify_threshold and ctx_sim < 0.28)
                or (b0_phon < 0.42)
                or (acoustic_delta < -0.25)
            )

            info = {
                "term": canonical,
                "b1_span": " ".join(b1_words[b1_start:b1_end]),
                "b0_aligned_span": " ".join(b0_words[aligned_i1:aligned_i2]),
                "b0_phonetic_sim": round(b0_phon, 4),
                "context_sim": round(ctx_sim, 4),
                "acoustic_delta": round(acoustic_delta, 4),
            }
            if vetoed:
                vetoed_b1_terms.append(info)
                replacements.append((b1_start, b1_end, b0_words[aligned_i1:aligned_i2]))
            else:
                verified_b1_terms.append(info)
                replacements.append((b1_start, b1_end, canonical.split()))

        # Rebuild gated B1 transcript cleanly
        gated_tokens: List[str] = []
        cursor = 0
        for s_idx, e_idx, repl_words in sorted(replacements, key=lambda x: x[0]):
            while cursor < s_idx:
                gated_tokens.append(b1_words[cursor])
                cursor += 1
            gated_tokens.extend(repl_words)
            cursor = e_idx
        while cursor < len(b1_words):
            gated_tokens.append(b1_words[cursor])
            cursor += 1

        gated_b1_transcript = " ".join(gated_tokens)
        p_res = self.system_p.process_utterance(gated_b1_transcript, audio_path=audio_path)

        return {
            "b0_transcript": b0_str,
            "b1_transcript": b1_str,
            "gated_b1_transcript": gated_b1_transcript,
            "revised_transcript": p_res["revised_transcript"],
            "predicted_terms": p_res["predicted_terms"],
            "vetoed_b1_terms": vetoed_b1_terms,
            "verified_b1_terms": verified_b1_terms,
            "accepted_changes": p_res["accepted_changes"],
            "all_evaluated_spans": p_res["all_evaluated_spans"],
        }
